"""Capability matrix: what each backend/dialect supports, checked by ``Problem.validate``."""

from __future__ import annotations

import numpy as np

MATRIX: dict[str, dict[str, dict]] = {
    "nastran": {
        "msc": {"elements": {"tet4", "tet10", "hex8", "hex20", "wedge6", "pyramid5", "tri3", "tri6",
                             "quad4", "quad8"},
                "pload4_solid": True, "rbe2": True, "rbe3": True, "conm2": True, "grav": True,
                "static": True, "modal": True},
        "nx": {"elements": {"tet4", "tet10", "hex8", "hex20", "wedge6", "pyramid5", "tri3", "tri6",
                            "quad4", "quad8"},
               "pload4_solid": True, "rbe2": True, "rbe3": True, "conm2": True, "grav": True,
               "static": True, "modal": True},
        # MYSTRAN 17+: no PLOAD4 on solid faces (G1/G34 form) -> consistent nodal forces instead
        "mystran": {"elements": {"tet4", "tet10", "hex8", "hex20", "wedge6", "tri3", "quad4"},
                    "pload4_solid": False, "rbe2": True, "rbe3": True, "conm2": True, "grav": True,
                    "static": True, "modal": True, "single_spc_set": True,
                    # ZOFFS on CQUAD4/CTRIA3 not verified against a reference on MYSTRAN: refused
                    "shell_offsets": False},
    },
    "calculix": {
        # couplings are explicit *EQUATION MPCs (same RBE2/RBE3 formulation as Nastran)
        "default": {"elements": {"tet4", "tet10", "hex8", "hex20", "wedge6", "tri3", "tri6", "quad4", "quad8"},
                    "pload4_solid": False, "rbe2": True, "rbe3": True, "conm2": True, "grav": True,
                    "static": True, "modal": True,
                    "shell_stress_midsurface_only": True},
    },
}


def table(backend: str | None = None) -> str:
    """Printable capability matrix."""
    rows = []
    for be, dialects in MATRIX.items():
        if backend and be != backend:
            continue
        for d, caps in dialects.items():
            flags = ", ".join(k for k, v in caps.items() if v is True)
            rows.append(f"{be}/{d}: elements={sorted(caps['elements'])}; {flags}")
    return "\n".join(rows)


def check(backend: str, dialect: str | None, fe, problem) -> list[tuple[str, str]]:
    """``[(level, message)]`` with level ``error`` or ``warning``."""
    if backend not in MATRIX:
        return [("warning", f"no capability data for backend {backend!r}")]
    if backend == "nastran":
        from .nastran import resolve_dialect

        d = resolve_dialect(dialect)
    else:
        d = dialect or "default"
    caps = MATRIX[backend][d]
    out = []
    for tname, eids, _conn, _sid in fe.blocks:
        if tname not in caps["elements"]:
            out.append(("error", f"{backend}/{d} does not support {tname} ({len(eids)} elements)"))
    offs = [s for s in fe.sections if s.kind == "shell" and s.offset]
    if offs and caps.get("shell_offsets") is False:
        out.append(("error", f"{backend}/{d}: shell offsets ({', '.join(s.name for s in offs[:4])}) are not "
                             "supported/verified here - use calculix or nastran msc/nx, or steps='ignore' "
                             "midsurfaces without offsets"))
    for s in offs:
        if abs(s.offset) > 0.5 * s.thickness * (1 + 1e-9):
            out.append(("warning", f"shell section {s.name!r}: offset {s.offset:.4g} puts the nodes outside the "
                                   f"material (thickness {s.thickness:.4g})"))
    if caps.get("single_spc_set"):
        for kind in ("static", "modal"):
            combos = {tuple(sorted(st["fix_names"])) for st in fe.steps if st["kind"] == kind}
            if len(combos) > 1:
                out.append(("error", f"{backend}/{d} allows one SPC set per run but the {kind} steps use "
                                     f"{len(combos)} different fix combinations; split into separate runs"))
    if d == "mystran":
        for st in fe.steps:
            if st["kind"] == "modal" and not st["fix_names"]:
                out.append(("error", f"mystran: free-free modal step {st['name']!r} — MYSTRAN returns extra zero "
                                     "modes and spurious frequencies for unconstrained structures; use calculix"))
        for _e, ref, dofs, deps, w in fe.distributing:
            if set("456") - set(dofs) and len(deps):
                pos = {int(n): i for i, n in enumerate(fe.node_ids)}
                X = fe.xyz[[pos[int(n)] for n in deps]]
                xc = (np.asarray(w)[:, None] * X).sum(axis=0) / float(np.sum(w))
                xr = next(x for nid, x in fe.ref_nodes.values() if nid == ref)
                size = float(np.ptp(X, axis=0).max()) or 1.0
                if np.linalg.norm(np.asarray(xr) - xc) > 1e-3 * size:  # dropped moment = F x offset
                    out.append(("error", "mystran: RBE3 with reference DOFs " + dofs + " and a reference point "
                                "off the weighted centroid drops the offset moment; use dofs='all' or calculix"))
    if d == "mystran" and any(b[0] == "tet10" for b in fe.blocks):
        out.append(("warning", "mystran: its CTETRA(10) corner stresses are not nodal stresses (LE10 check: "
                               "-2.4 vs -5.38 MPa); use results[step].stress_nodal (recovered by gusset)"))
    if backend == "calculix":
        out += _calculix_shell_limits(fe, problem)
    if caps.get("shell_stress_midsurface_only") and any(b[0] in ("tri3", "tri6", "quad4", "quad8")
                                                        for b in fe.blocks):
        out.append(("warning", f"{backend}: shell results are mapped back from expanded solids (OUTPUT=2D); "
                               "displacements/reactions exact, stresses are mid-surface only (no bending)"))
    if backend == "nastran" and not caps["pload4_solid"] and any(st["pressure_faces"] for st in fe.steps):
        out.append(("warning", f"{backend}/{d}: solid-face pressure written as consistent nodal forces"))
    return out


SHELL = ("tri3", "tri6", "quad4", "quad8")


def _calculix_shell_limits(fe, problem) -> list[tuple[str, str]]:
    """CalculiX expands shells into solids; several shell set-ups then give wrong numbers without
    any error. Refuse them (each found by an independent review on generated models)."""
    out = []
    shell, solid = set(), set()
    for t, _e, conn, _s in fe.blocks:
        (shell if t in SHELL else solid).update(np.unique(conn).tolist())
    if shell and len({tuple(sorted(st["fix_names"])) for st in fe.steps}) > 1:
        out.append(("error", "calculix: shell model whose steps use different constraint sets — CalculiX keeps "
                             "remnants of earlier shell constraints (and drops rotational ones); use the same "
                             "constraints in every step or separate runs"))
    if shell & solid:
        out.append(("error", f"calculix: {len(shell & solid)} node(s) shared by shell and solid elements — the "
                             "expanded-shell connection gives wrong stresses and reactions there; use a tie/coupling "
                             "or the nastran backend"))
    pos = {int(n): i for i, n in enumerate(fe.node_ids)}
    for _e, ref, dofs, deps in fe.rigid:
        if not set(dofs) & set("456") or not shell.intersection(np.asarray(deps).tolist()):
            continue
        X = fe.xyz[[pos[int(n)] for n in deps if int(n) in pos]]
        # CalculiX ties only the translations of shell nodes, so the coupling carries a moment through
        # the spread of its nodes about each axis (sum w (|r|^2 I - r r^T)). A straight edge has none
        # about its own line; a nearly straight one only a little (the reviewer's 1 mm-sag edge gave 3x
        # the rotation). Require the weakest axis to have >= 10 % of the strongest.
        r = X - X.mean(axis=0)
        S = (r * r).sum() * np.eye(3) - r.T @ r
        ev = np.linalg.eigvalsh(S) if len(X) > 1 else np.zeros(3)
        if len(X) < 3 or ev[0] < 0.1 * max(ev[-1], 1e-300):
            name = next((c.name for c in problem.couplings.values() if fe.ref_nodes[c.ref.name][0] == ref), ref)
            out.append(("error", f"calculix: rigid coupling {name!r} on (nearly) straight shell nodes cannot carry "
                                 "the rotation about their line (CalculiX does not tie shell rotations in MPCs); "
                                 "couple a shell area or a hole edge instead, or use the nastran backend"))
    from .calculix import mass_plan, rim_fans

    out += [("error", e) for e in mass_plan(fe)["errors"]]

    info = rim_fans(fe)[0]
    names = {fe.ref_nodes[c.ref.name][0]: c.name for c in problem.couplings.values()}
    soft = [names.get(ref, ref) for e, ref, dofs, deps in fe.rigid
            if set(dofs) & set("456") and shell.intersection(np.asarray(deps).tolist())
            and (info.get(int(e), [0, 1])[1] or not info[int(e)][0])]
    if soft:
        out.append(("warning", f"calculix: rigid coupling(s) {soft[:6]} hold shell nodes that are no closed, flat hole "
                               "rim: CalculiX ties their translations only, the plate can hinge there (10-50 % more "
                               "deflection was seen at bolt holes); couple a washer ring of faces, or use Nastran"))
    from ..fem.checks import action_points

    acts = action_points(fe, "calculix")
    if acts:
        for st in fe.steps:
            slide = 0.0
            for n, v in st["nodal"].items():
                if int(n) in acts:
                    d = acts[int(n)] - fe.xyz[pos[int(n)]]
                    slide = max(slide, float(np.linalg.norm(np.cross(d, v[:3]))) / max(np.linalg.norm(d), 1e-300))
            if slide > 1e-6 * max((np.abs(v[:3]).max() for v in st["nodal"].values()), default=0.0):
                out.append(("warning", f"calculix: step {st['name']!r} has in-plane forces directly on offset shells; "
                                       "CalculiX applies them in the material mid-plane, Nastran at the nodes"))
    return out
