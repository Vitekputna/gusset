"""Nastran backend: neutral problem -> BDF decks (MSC / NX / MYSTRAN dialects), runner, OP2.

One deck per solution sequence: static steps -> ``<stem>.bdf`` (SOL 101, one subcase each),
modal steps -> ``<stem>_modal.bdf`` (SOL 103).
"""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

import numpy as np

from ...core.mesh import elements as et
from ...fem.problem import FEData, Problem, ProblemError
from .cards import card, card_large

DIALECTS = ("msc", "nx", "mystran")

# canonical (VTK) -> Nastran node order
_ORDER = {
    "tet4": ("CTETRA", None), "tet10": ("CTETRA", None),
    "hex8": ("CHEXA", None),
    "hex20": ("CHEXA", [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 16, 17, 18, 19, 12, 13, 14, 15]),
    "wedge6": ("CPENTA", [0, 2, 1, 3, 5, 4]),
    "pyramid5": ("CPYRAM", None),
    "tri3": ("CTRIA3", None), "tri6": ("CTRIA6", None),
    "quad4": ("CQUAD4", None), "quad8": ("CQUAD8", None),
}


def resolve_dialect(dialect: str | None, executable: str | None = None) -> str:
    d = dialect or os.environ.get("GUSSET_NASTRAN_DIALECT")
    if d is None and executable:
        d = "mystran" if "mystran" in Path(executable).name.lower() else "msc"
    d = d or "msc"
    if d not in DIALECTS:
        raise ValueError(f"unknown Nastran dialect {d!r}; use one of {DIALECTS}")
    return d


def find_executable(executable: str | None = None) -> str:
    cand = [executable, os.environ.get("GUSSET_NASTRAN"), shutil.which("mystran"),
            shutil.which("nastran"), shutil.which("nastran64"),
            str(Path.home() / "ext/MYSTRAN/Binaries/mystran")]
    for c in cand:
        if c and Path(c).exists():
            return c
        if c and shutil.which(c):
            return shutil.which(c)
    raise FileNotFoundError("no Nastran executable: pass executable= or set GUSSET_NASTRAN")


# ======================================================================================
# writing
# ======================================================================================

def _sid_base(k: int) -> int:
    return 100 * (k + 1)


def write_deck(fe: FEData, path: Path, sol: int, steps: list[dict], dialect: str, title: str) -> Path:
    L: list[str] = []
    raw = fe.raw.get("nastran", {"bulk": [], "case": [], "executive": []})
    L.append(f"$ written by gusset ({dialect}) — {title}")
    L += raw["executive"]
    L += [f"SOL {sol}", "CEND", f"TITLE = {title[:60]}", "ECHO = NONE",
          "DISPLACEMENT(PLOT) = ALL", "SPCFORCES(PLOT) = ALL"]
    if sol == 101:
        L.append("STRESS(PLOT) = ALL")
    L += raw["case"]
    combos = sorted({tuple(sorted(st["fix_names"])) for st in steps if st["fix_names"]})
    spc_sid = {c: 1001 + k for k, c in enumerate(combos)}
    if len(combos) == 1 and all(st["fix_names"] for st in steps):
        L.append(f"SPC = {spc_sid[combos[0]]}")  # one global set (MYSTRAN allows only one)
        per_subcase = False
    else:
        per_subcase = True
    for k, st in enumerate(steps):
        base = _sid_base(k)
        L.append(f"SUBCASE {k + 1}")
        L.append(f"  LABEL = {st['name'][:60]}")
        if st["fix_names"] and per_subcase:
            L.append(f"  SPC = {spc_sid[tuple(sorted(st['fix_names']))]}")
        if sol == 101:
            L.append(f"  LOAD = {base + 2}")
        else:
            L.append(f"  METHOD = {base + 3}")
    L.append("BEGIN BULK")
    L.append(card("PARAM", "POST", -1))
    if dialect != "mystran":
        L.append(card("PARAM", "AUTOSPC", "YES"))
    L += raw["bulk"]
    # grids
    for nid, x in zip(fe.node_ids, fe.xyz, strict=True):
        L.append(card_large("GRID", int(nid), None, float(x[0]), float(x[1]), float(x[2])))
    for _name, (nid, x) in fe.ref_nodes.items():
        L.append(card_large("GRID", int(nid), None, float(x[0]), float(x[1]), float(x[2])))
    # materials and properties
    for m in fe.materials:
        L.append(card_large("MAT1", m.id, m.E, None, m.nu, m.rho if m.rho is not None else None,
                            m.alpha, m.ref_temp))
    types_of = {}
    for tname, _e, _c, sid in fe.blocks:
        types_of.setdefault(sid, set()).add(tname)
    for s in fe.sections:
        if s.kind == "solid":
            # integration network: MYSTRAN requires it for hexa/penta (2x2x2 linear, 3x3x3 quadratic)
            ts = types_of.get(s.id, set())
            n_in = 3 if ts & {"hex20", "wedge15"} else (2 if ts & {"hex8", "wedge6"} else None)
            if ts & {"hex20", "wedge15"} and ts & {"hex8", "wedge6"}:
                raise ProblemError(f"section {s.name!r} mixes linear and quadratic hexa/penta elements")
            L.append(card("PSOLID", s.id, s.material.id, None, n_in))
        else:
            L.append(card_large("PSHELL", s.id, s.material.id, float(s.thickness), s.material.id, None,
                                s.material.id))
    # elements (shells with an offset: ZOFFS on the element, along its normal)
    sec_of = {s.id: s for s in fe.sections}
    for tname, eids, conn, sid in fe.blocks:
        name, perm = _ORDER[tname]
        c = conn if perm is None else conn[:, perm]
        z = float(sec_of[sid].offset or 0.0) if sec_of[sid].kind == "shell" else 0.0
        tail = [] if not z else ([None, z] if tname in ("tri3", "quad4", "tri6") else [None] * 4 + [None, z])
        for e, row in zip(eids, c, strict=True):
            L.append(card(name, int(e), int(sid), *[int(n) for n in row], *tail))
    for eid, ref, dofs, deps in fe.rigid:
        L.append(card("RBE2", int(eid), int(ref), int(dofs), *[int(n) for n in deps]))
    for eid, ref, dofs, deps, w in fe.distributing:
        vals = [None, int(ref), int(dofs)]
        wr = np.round(w / w.max(), 6) if len(w) else w
        for wv in np.unique(wr):
            vals += [float(wv), "123"] + [int(n) for n in deps[wr == wv]]
        L.append(card("RBE3", int(eid), *vals))
    for eid0, na, nb, k in fe.springs:  # one scalar spring per direction (CELAS2: K G1 C1 G2 C2)
        for d, kd in enumerate(k):
            if kd > 0:
                L.append(card_large("CELAS2", int(eid0) + d, float(kd), int(na), d + 1, int(nb), d + 1))
    for eid, nid, mass, inertia in fe.masses:
        vals = [int(eid), int(nid), 0, float(mass), 0.0, 0.0, 0.0, None]
        if inertia is not None:
            ixx, iyy, izz, ixy, iyz, izx = inertia
            vals += [float(ixx), float(-ixy), float(iyy), float(-izx), float(-iyz), float(izz)]
        L.append(card_large("CONM2", *vals))
    # constraint sets (one per unique fix combination), then loads per subcase
    for combo, sid in spc_sid.items():
        for fname in combo:
            dofs, nids = fe.fixes[fname]
            if len(nids):
                L.append(card("SPC1", sid, int(dofs), *[int(n) for n in nids]))
    for k, st in enumerate(steps):
        base = _sid_base(k)
        if sol == 101:
            use_pl4 = dialect != "mystran" and bool(st["pressure_faces"])
            nodal = st["nodal_no_pressure"] if use_pl4 else st["nodal"]
            sub = []
            if nodal:
                sub.append(base + 4)
                for nid in sorted(nodal):
                    v = nodal[nid]
                    if np.any(v[:3]):
                        L.append(card_large("FORCE", base + 4, int(nid), 0, 1.0, *map(float, v[:3])))
                    if np.any(v[3:]):
                        L.append(card_large("MOMENT", base + 4, int(nid), 0, 1.0, *map(float, v[3:])))
            if use_pl4:
                sub.append(base + 5)
                for eid, g1, g34, p in st["pressure_faces"]:
                    L.append(card_large("PLOAD4", base + 5, int(eid), float(p), None, None, None,
                                        int(g1), None if g34 < 0 else int(g34)))
            for j, g in enumerate(st["gravity"]):
                a = float(np.linalg.norm(g))
                if a > 0:
                    sub.append(base + 6 + j)
                    L.append(card_large("GRAV", base + 6 + j, 0, a, *map(float, g / a)))
            if not sub:
                raise ProblemError(f"step {st['name']!r} has no loads")
            vals = [1.0]
            for s_ in sub:
                vals += [1.0, s_]
            L.append(card("LOAD", base + 2, *vals))
        else:
            L.append(card("EIGRL", base + 3, st["f_min"], st["f_max"], int(st["n_modes"])))
    L.append("ENDDATA")
    path.write_text("\n".join(L) + "\n")
    return path


def write_model(prob: Problem, path, dialect: str | None = None) -> list[Path]:
    """Bulk data of the model only (no loads, supports or subcases)."""
    d = resolve_dialect(dialect)
    fe = prob.build()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    return [write_deck(fe, path, 101, [], d, prob.model.name)]


def export(prob: Problem, path, dialect: str | None = None) -> list[Path]:
    d = resolve_dialect(dialect)
    fe = prob.build()
    for tname, eids, _c, _s in fe.blocks:
        if tname not in _ORDER:
            raise ProblemError(f"Nastran backend cannot write {tname}")
        if d == "mystran" and tname in ("pyramid5", "tri6", "quad8"):
            raise ProblemError(f"MYSTRAN does not support {tname} ({len(eids)} elements)")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    statics = [s for s in fe.steps if s["kind"] == "static"]
    modals = [s for s in fe.steps if s["kind"] == "modal"]
    out = []
    if statics:
        out.append(write_deck(fe, path, 101, statics, d, prob.model.name))
    if modals:
        p = path if not statics else path.with_name(path.stem + "_modal" + path.suffix)
        out.append(write_deck(fe, p, 103, modals, d, prob.model.name + " modal"))
    return out


# ======================================================================================
# running and reading
# ======================================================================================

def run(prob: Problem, workdir, dialect: str | None = None, executable: str | None = None,
        stem: str | None = None, timeout: float | None = None):
    from ...fem.results import Results, stamp_results
    from .op2 import read_results

    exe = find_executable(executable)
    d = resolve_dialect(dialect, exe)
    workdir = Path(workdir)
    workdir.mkdir(parents=True, exist_ok=True)
    decks = export(prob, workdir / f"{stem or prob.model.name}.bdf", dialect=d)
    results = Results()
    statics = [s for s in prob.steps.values() if s.kind == "static"]
    modals = [s for s in prob.steps.values() if s.kind == "modal"]
    groups = ([statics] if statics else []) + ([modals] if modals else [])
    for deck, steps in zip(decks, groups, strict=True):
        cmd = [exe, deck.name] if d == "mystran" else [exe, deck.name, "scr=yes", "old=no", "bat=no"]
        proc = subprocess.run(cmd, cwd=workdir, capture_output=True, text=True, timeout=timeout)
        f06 = next((p for p in (deck.with_suffix(".F06"), deck.with_suffix(".f06")) if p.exists()), None)
        fatal = _fatal_messages(f06) + _epsilon_errors(f06)
        op2 = next((p for p in (deck.with_suffix(".OP2"), deck.with_suffix(".op2")) if p.exists()), None)
        if fatal or op2 is None or op2.stat().st_size == 0:
            why = "; ".join(fatal[:5])
            if not why:  # stopped without a message: usually killed (memory) mid-run
                tail = " ".join(f06.read_text(errors="replace").split()[-12:]) if f06 is not None else ""
                why = f"no results written (solver stopped without an error message; last output: {tail!r}" \
                      " — possibly out of memory for this model size)"
            raise RuntimeError(f"{Path(exe).name} failed on {deck.name} (rc={proc.returncode}): {why} — see {f06}")
        from ...fem.results import zero_nonstructural_rotations

        fe = prob.build()
        for name, res in read_results(op2, steps, prob.model).items():
            st = next((x for x in fe.steps if x["name"] == name), None)
            if res.spc_force is not None and st is not None:  # some solvers print every grid
                fixed = np.unique(np.concatenate([fe.fixes[f][1] for f in st["fix_names"]] or
                                                 [np.empty(0, np.int64)]))
                res.spc_force = res.spc_force.subset(np.intersect1d(res.spc_force.ids, fixed))
            zero_nonstructural_rotations(fe, res)
            if res.kind == "static" and res.displacement is not None:
                from ...post.recover import recover_stress

                try:
                    res.stress_nodal, res.stress_element_node = recover_stress(prob, res.displacement,
                                                                               f"{name}.stress_nodal")
                    res.stress_nodal.meta["source"] = "gusset recovery from displacements"
                except NotImplementedError as exc:
                    if "temperature" in str(exc):
                        import warnings

                        warnings.warn(f"step {name!r}: {exc}", stacklevel=3)
            results[name] = res
    from ...fem.checks import check_solution, deck_meta

    version = ""
    for deck in decks:
        f06 = next((p for p in (deck.with_suffix(".F06"), deck.with_suffix(".f06")) if p.exists()), None)
        if f06 is not None and not version:
            head = f06.read_text(errors="replace")[:4000]
            version = next((ln.strip().split("  ")[0] for ln in head.splitlines() if "Version" in ln), "")
    results.meta = deck_meta(f"{Path(exe).name} ({d})", version, decks, workdir, "nastran", d)
    stamp_results(prob, results)
    for res in results.values():
        for fld in res.fields():
            prob.model.add_field(fld)
    check_solution(prob, prob.build(), results, Path(exe).name)
    return results


EPSILON_LIMIT = 1e-6


def _epsilon_errors(f06: Path | None) -> list[str]:
    """Equilibrium check U'(KU-P)/U'P printed by MYSTRAN; large values mean a mechanism."""
    import re

    if f06 is None:
        return []
    out = []
    for ln in f06.read_text(errors="replace").splitlines():
        m = re.search(r"EPSILON ERROR ESTIMATE\s*=\s*([-+0-9.Ee]+)", ln)
        if m and abs(float(m.group(1))) > EPSILON_LIMIT:
            out.append(f"equilibrium error estimate {m.group(1)} > {EPSILON_LIMIT:g}: model is a mechanism "
                       "(unconstrained DOFs) — check fixes and couplings")
    return out


def _fatal_messages(f06: Path | None) -> list[str]:
    if f06 is None:
        return ["no F06 written"]
    out = []
    for ln in f06.read_text(errors="replace").splitlines():
        s = ln.strip()
        if ("FATAL" in s and "MESSAGE" in s and "0 FATAL" not in s) or s.startswith("*ERROR"):
            out.append(s[:160])
    return out


__all__ = ["DIALECTS", "export", "find_executable", "resolve_dialect", "run", "write_deck"]
_ = et  # element registry kept importable for dialect checks
