"""Margins of safety (ECSS-E-ST-32-10 style) and review-ready reports.

    MoS = allowable / (FOS x prod(factors) x applied) - 1

``factors`` are e.g. model (KMF), project (KP) or local design (KLD) factors; each is listed
separately in the report. Applied stresses come from ``results[step].stress_nodal``. Regions are
geometry selections (patches, solids, faces) or node/element sets; singular zones (load
introduction, clamps, re-entrant corners) are excluded with ``exclude`` + ``exclude_distance`` and
the peak inside the excluded zone is always reported, so nothing is hidden.

The allowable of a node is that of the materials of the elements attached to it (the lowest one
where materials meet), so one check can span several materials; the governing node is the one with
the lowest margin, not the highest stress.

>>> checks = [Check("bracket yield", m.geometry.solids, "von_mises", "yield_strength", fos=1.1,
...                 factors={"KMF": 1.1}, exclude=m.patches["washers"], exclude_distance="3 mm")]  # doctest: +SKIP
>>> table = margins(prob, results, checks); write_report(prob, results, table, "mos.html")       # doctest: +SKIP
"""

from __future__ import annotations

import csv
import html
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path

import numpy as np

from ..core.fields import StaleResultError, require_mesh
from ..core.sets import EntitySet
from .derived import stress_measures

QUANTITIES = {
    "von_mises": "von Mises",
    "tresca": "Tresca (s1 - s3)",
    "max_shear": "max shear (s1 - s3)/2",
    "s1": "max principal (tension)",
    "s3": "min principal, compression positive (-s3)",
    "abs_s3": "abs(min principal)",
}
PROPERTY_ALLOWABLES = {"yield_strength": "yield_strength", "yield": "yield_strength", "fty": "yield_strength",
                       "ultimate_strength": "ultimate_strength", "ultimate": "ultimate_strength",
                       "ftu": "ultimate_strength"}


@dataclass
class Check:
    name: str
    region: EntitySet  # solids/faces/edges/vertices selection, patch, or node/element set
    quantity: str = "von_mises"
    allowable: float | str = "yield_strength"  # number/quantity ("300 MPa") or a material property
    fos: float = 1.0
    factors: dict[str, float] = field(default_factory=dict)
    steps: list[str] | None = None  # None = all static steps
    exclude: EntitySet | None = None
    exclude_distance: float | str = 0.0
    material: str | None = None  # restrict the check to the elements of this material
    allowable_source: str = ""  # e.g. "MMPDS-17, A-basis" (printed in the report)

    def __post_init__(self):
        if self.quantity not in QUANTITIES:
            raise ValueError(f"check {self.name!r}: quantity must be one of {list(QUANTITIES)}")
        if not float(self.fos) > 0:
            raise ValueError(f"check {self.name!r}: fos must be > 0")
        bad = [k for k, v in self.factors.items() if not float(v) > 0]
        if bad:
            raise ValueError(f"check {self.name!r}: factors must be > 0 ({bad})")
        if isinstance(self.allowable, (int, float)) and not self.allowable > 0:
            raise ValueError(f"check {self.name!r}: allowable must be > 0")

    @property
    def fos_total(self) -> float:
        return float(self.fos) * float(np.prod([float(v) for v in self.factors.values()] or [1.0]))


@dataclass
class MarginRow:
    check: str
    step: str
    quantity: str
    applied: float
    allowable: float
    fos_total: float
    mos: float
    node: int
    xyz: tuple[float, float, float]
    n_nodes: int
    n_excluded: int
    material: str = ""
    peak_applied: float = float("nan")  # highest applied value in the checked nodes (may not govern)
    peak_excluded: float = float("nan")  # highest applied value inside the excluded zone
    n_missing: int = 0  # region nodes without a stress value (unsupported element types)
    excluded_ids: np.ndarray = field(default_factory=lambda: np.empty(0, np.int64), repr=False)

    @property
    def ok(self) -> bool:
        return self.mos >= 0.0


@dataclass
class MarginTable:
    rows: list[MarginRow]
    units: dict[str, str]
    checks: list[Check] = field(default_factory=list)
    title: str = "Margins of safety"
    notes: list[str] = field(default_factory=list)

    def governing(self) -> dict[str, MarginRow]:
        out: dict[str, MarginRow] = {}
        for r in self.rows:
            if r.check not in out or r.mos < out[r.check].mos:
                out[r.check] = r
        return out

    @property
    def min_margin(self) -> float:
        return min(r.mos for r in self.rows) if self.rows else float("nan")

    @property
    def verdict(self) -> str:
        if not self.rows:
            return "NO MARGINS COMPUTED"
        return "all margins positive" if all(r.ok for r in self.rows) else "NEGATIVE MARGINS PRESENT"

    # ---- output -------------------------------------------------------------------
    def _records(self, governing_only: bool = False):
        rows = list(self.governing().values()) if governing_only else self.rows
        s = self.units.get("stress", "")
        for r in rows:
            yield {
                "Check": r.check, "Load case": r.step, "Quantity": r.quantity, "Material": r.material,
                f"Applied [{s}]": f"{r.applied:.4g}", f"Allowable [{s}]": f"{r.allowable:.4g}",
                "FOS total": f"{r.fos_total:.4g}", "MoS": f"{r.mos:+.3f}",
                "Node": r.node, f"Location [{self.units.get('length', '')}]": _vec(r.xyz),
                "Nodes / excluded": f"{r.n_nodes} / {r.n_excluded}",
                f"Peak excluded [{s}]": "" if np.isnan(r.peak_excluded) else f"{r.peak_excluded:.4g}",
                "Status": "OK" if r.ok else "NEGATIVE",
            }

    def to_markdown(self, governing_only: bool = False) -> str:
        recs = list(self._records(governing_only))
        if not recs:
            return "_no margins computed_"
        head = list(recs[0])
        out = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
        out += ["| " + " | ".join(str(r[h]) for h in head) + " |" for r in recs]
        return "\n".join(out)

    def to_csv(self, path) -> Path:
        recs = list(self._records())
        path = Path(path)
        with path.open("w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(recs[0]) if recs else ["Check"])
            w.writeheader()
            w.writerows(recs)
        return path

    def __repr__(self) -> str:
        return f"<MarginTable {len(self.rows)} rows, min MoS {self.min_margin:+.3f}>"


# ======================================================================================
# evaluation
# ======================================================================================

def _nodes_of_region(model, region: EntitySet) -> np.ndarray:
    mesh = model.mesh
    if region.kind == "node":
        return np.asarray(region.ids, np.int64)
    if region.kind == "element":
        return mesh.nodes_of(region).ids
    if region.kind == "solid":
        return mesh.nodes_of(mesh.elements_on("solid", region, dim=3)).ids
    return mesh.nodes_on(region.kind, region).ids


def _node_materials(problem, fe) -> dict[int, list]:
    secs = {s.id: s for s in fe.sections}
    out: dict[int, list] = {}
    for _t, _e, conn, sid in fe.blocks:
        mat = secs[sid].material
        for n in np.unique(conn).tolist():
            lst = out.setdefault(int(n), [])
            if mat not in lst:
                lst.append(mat)
    return out


def _stated_allowable(check: Check, units) -> float | None:
    a = check.allowable
    if isinstance(a, str) and a.strip().lower() in PROPERTY_ALLOWABLES:
        return None
    try:
        v = float(units.to_model(a, "stress"))
    except Exception as exc:
        raise ValueError(f"check {check.name!r}: allowable {a!r} is neither a stress value nor one of "
                         f"{sorted(set(PROPERTY_ALLOWABLES))}") from exc
    if not v > 0:
        raise ValueError(f"check {check.name!r}: allowable must be > 0")
    return v


def _applied(meas, quantity: str) -> np.ndarray:
    if quantity == "abs_s3":
        return np.abs(meas["s3"])
    if quantity == "s3":
        return -meas["s3"]  # compressive principal: positive = compression
    return meas[quantity]


def _per_material_tensors(en, fe, nodes: set[int]) -> dict[tuple[int, str], np.ndarray]:
    """Average of the unaveraged element-node stress over the elements of one material:
    {(node, material name): (6,) tensor} for the given nodes."""
    secs = {s.id: s for s in fe.sections}
    mat_of = {}
    for _t, eids, _c, sid in fe.blocks:
        for e in eids.tolist():
            mat_of[e] = secs[sid].material.name
    acc: dict[tuple[int, str], list] = {}
    for (e, n), v in zip(en.ids.tolist(), en.values[:, :6], strict=True):
        if n in nodes and e in mat_of:
            acc.setdefault((n, mat_of[e]), []).append(v)
    return {k: np.mean(v, axis=0) for k, v in acc.items()}


def margins(problem, results, checks: list[Check], title: str = "Margins of safety") -> MarginTable:
    """Evaluate every check on every (selected) static step; one row per check and step.

    Each (node, material) pair is checked against that material's allowable; at a node where
    materials meet, the stress of each material's own elements is used (unaveraged element-node
    stress, when the solver result provides it — otherwise the cross-material average, noted)."""
    from scipy.spatial import cKDTree

    model = problem.model
    U = model.units
    fe = problem.build()
    node_mats = _node_materials(problem, fe)
    rows, notes = [], []
    static_steps = [n for n, r in results.items() if r.kind == "static"]
    for ch in checks:
        nodes = _nodes_of_region(model, ch.region)
        nodes = np.array([n for n in nodes.tolist() if n in node_mats], np.int64)  # structural nodes only
        if ch.material is not None:
            if not any(m.name == ch.material for ms in node_mats.values() for m in ms):
                raise ValueError(f"check {ch.name!r}: no section uses material {ch.material!r}")
            nodes = np.array([n for n in nodes.tolist() if any(m.name == ch.material for m in node_mats[n])],
                             np.int64)
        if not len(nodes):
            raise ValueError(f"check {ch.name!r}: the region contains no structural nodes")
        excl = np.empty(0, np.int64)
        dist = float(U.to_model(ch.exclude_distance, "length"))
        if ch.exclude is not None:
            ex_nodes = _nodes_of_region(model, ch.exclude)
            if dist > 0 and len(ex_nodes):
                d, _ = cKDTree(model.mesh.coords(ex_nodes)).query(model.mesh.coords(nodes))
                excl = nodes[d <= dist]
            else:
                excl = np.intersect1d(nodes, ex_nodes)
        used = np.setdiff1d(nodes, excl)
        if not len(used):
            raise ValueError(f"check {ch.name!r}: every node is excluded")
        stated = _stated_allowable(ch, U)
        prop = None if stated is not None else PROPERTY_ALLOWABLES[str(ch.allowable).strip().lower()]
        pairs = [(int(n), m) for n in used.tolist() for m in node_mats[int(n)]
                 if ch.material is None or m.name == ch.material]
        allow = np.empty(len(pairs))
        for k, (_n, m) in enumerate(pairs):
            if stated is not None:
                allow[k] = stated
            else:
                if getattr(m, prop) is None:
                    raise ValueError(f"check {ch.name!r}: material {m.name!r} has no {prop}")
                allow[k] = getattr(m, prop)
        interface = {n for n in used.tolist() if len(node_mats[int(n)]) > 1}
        if ch.steps is not None and not ch.steps:
            raise ValueError(f"check {ch.name!r}: steps=[] selects nothing (None = all static steps)")
        steps = ch.steps or static_steps
        unknown = [s for s in steps if s not in results]
        if unknown:
            raise ValueError(f"check {ch.name!r}: unknown step(s) {unknown}; available: {list(results)}")
        for sname in steps:
            res = results[sname]
            if res.kind != "static":
                raise ValueError(f"check {ch.name!r}: step {sname!r} is {res.kind}, margins need a static step")
            sn = res.stress_nodal
            for f_ in (sn, res.stress_element_node):
                require_mesh(f_, model.mesh, f"check {ch.name!r}, step {sname!r}")
            if sn is None:
                why = ""
                if res.stress is not None and "location" in res.stress.meta:
                    why = f" ({res.stress.meta['location']})"
                raise ValueError(f"check {ch.name!r}: step {sname!r} has no nodal stress{why}")
            have_node = set(np.intersect1d(used, sn.ids).tolist())
            if not have_node:
                nr = sn.meta.get("not_recovered")
                raise ValueError(f"check {ch.name!r}: no stress at the region's nodes in {sname!r}"
                                 + (f" — element types not recovered: {nr}" if nr else ""))
            per_mat = {}
            if interface:
                if res.stress_element_node is not None:
                    per_mat = _per_material_tensors(res.stress_element_node, fe, interface)
                else:
                    notes.append(f"{ch.name} / {sname}: {len(interface)} node(s) where materials meet use the "
                                 "cross-material averaged stress (no unaveraged stress from this solver)")
            keep, tensors = [], []
            nodal = dict(zip(sn.ids.tolist(), sn.values[:, :6], strict=True))
            for k, (n, m) in enumerate(pairs):
                t = per_mat.get((n, m.name)) if n in interface else None
                if t is None:
                    t = nodal.get(n)
                if t is not None:
                    keep.append(k)
                    tensors.append(t)
            keep = np.array(keep, np.int64)
            T = np.array(tensors)
            from ..core.fields import Field

            meas = stress_measures(Field("t", "node", np.arange(len(T)), np.column_stack([T, np.zeros(len(T))]),
                                         ("xx", "yy", "zz", "xy", "yz", "zx", "von_mises")))
            vals = _applied(meas, ch.quantity)
            a = allow[keep]
            with np.errstate(divide="ignore"):
                mos = np.where(vals > 0, a / (ch.fos_total * np.where(vals > 0, vals, 1.0)) - 1.0, np.inf)
            k = int(np.argmin(mos))
            nid, mat = pairs[keep[k]][0], pairs[keep[k]][1]
            peak_ex = float("nan")
            ex_have = excl[np.isin(excl, sn.ids)]
            if len(ex_have):
                peak_ex = float(_applied(stress_measures(sn.subset(ex_have)), ch.quantity).max())
            n_missing = len(used) - len(have_node)
            rows.append(MarginRow(
                ch.name, sname, ch.quantity, float(vals[k]), float(a[k]), ch.fos_total, float(mos[k]), nid,
                tuple(float(c) for c in model.mesh.coords([nid])[0]), len(have_node), len(excl),
                material=mat.name, peak_applied=float(vals.max()), peak_excluded=peak_ex, n_missing=n_missing,
                excluded_ids=excl))
            if n_missing:
                notes.append(f"{ch.name} / {sname}: {n_missing} region node(s) without stress "
                             "(unsupported element types) were not checked")
    return MarginTable(rows, {"stress": U.unit("stress"), "length": U.unit("length")}, list(checks), title,
                       notes)


# ======================================================================================
# report
# ======================================================================================

_CSS = """body{font-family:system-ui,-apple-system,Segoe UI,sans-serif;margin:2rem;color:#1b1f23;max-width:1200px}
h1{font-size:1.5rem;margin-bottom:.2rem}
h2{font-size:1.15rem;margin-top:2rem;border-bottom:1px solid #ddd;padding-bottom:.2rem}
h3{font-size:1rem;margin-top:1.2rem}.meta{color:#666;font-size:.9rem}
table{border-collapse:collapse;font-size:.85rem;margin:.6rem 0}
th,td{border:1px solid #d0d7de;padding:.3rem .5rem;text-align:right}th{background:#f3f4f6;text-align:center}
td:first-child,td:nth-child(2),td:nth-child(3){text-align:left}tr.neg td{background:#ffe3e3;font-weight:600}
.ok{color:#116329}.bad{color:#b42318;font-weight:700}img{max-width:100%;border:1px solid #eee;margin:.4rem 0}
.small{font-size:.8rem;color:#555}.sign td{height:2.2rem;min-width:12rem;text-align:left}"""


def _table_html(records: list[dict], neg_key: str = "Status") -> str:
    if not records:
        return "<p><em>none</em></p>"
    head = list(records[0])
    out = ["<table><tr>" + "".join(f"<th>{html.escape(h)}</th>" for h in head) + "</tr>"]
    for r in records:
        cls = ' class="neg"' if r.get(neg_key) in ("NEGATIVE", "FAIL") else ""
        out.append(f"<tr{cls}>" + "".join(f"<td>{html.escape(str(r[h]))}</td>" for h in head) + "</tr>")
    return "\n".join(out) + "</table>"


def _vec(v, fmt="{:.4g}") -> str:
    a = np.asarray(v, float)
    big = float(np.nanmax(np.abs(a))) if a.size and np.isfinite(a).any() else 0.0
    a = np.where(np.abs(a) < 1e-9 * big, 0.0, a)  # round-off noise such as 1.06e-15 next to 23.5
    return "(" + ", ".join(fmt.format(x) for x in a) + ")"


def _names_of(model, sel: EntitySet) -> list[str]:
    """Patch / set names whose union is exactly ``sel`` (largest first), or []."""
    if model is None or not isinstance(sel, EntitySet):
        return []
    want = set(np.asarray(sel.ids).tolist())
    cands = []
    for reg in (getattr(model, "patches", {}), getattr(model, "sets", {})):
        for name, s in reg.items():
            if isinstance(s, EntitySet) and s.kind == sel.kind and len(s):
                ids = set(np.asarray(s.ids).tolist())
                if ids == want:
                    return [name]
                if ids <= want:
                    cands.append((len(ids), name, ids))
    got, names = set(), []
    for _n, name, ids in sorted(cands, key=lambda c: (-c[0], c[1])):
        if not ids <= got:
            got |= ids
            names.append(name)
    return names if got == want else []


def _describe_target(t, model=None) -> str:
    if hasattr(t, "xyz") and hasattr(t, "name"):
        return f"point {t.name} {_vec(t.xyz)}"
    if hasattr(t, "ref"):
        return f"coupling {t.name}"
    if isinstance(t, EntitySet):
        names = _names_of(model, t)
        if names:
            return " + ".join(names) + f" ({len(t)} {t.kind}{'s' if len(t) != 1 else ''})"
        return (f"{len(t)} {t.kind}(s), unnamed selection — ids {np.asarray(t.ids)[:8].tolist()}"
                + ("…" if len(t) > 8 else "") + " (name it with model.patches.add for traceability)")
    return str(t) if t is not None else "whole model"


def write_report(problem, results, table: MarginTable, path, title: str | None = None, figures: bool = True,
                 author: str = "", extra: dict[str, str] | None = None, document: str = "") -> Path:
    """Self-contained HTML review report (print to PDF for the review package): traceability,
    model definition, mass properties, boundary conditions and loads, equilibrium and modal checks,
    margins with factor breakdown, allowable sources and exclusion zones, contour figures."""
    import base64
    import tempfile

    from ..fem.checks import equilibrium, rigid_mode_count

    model = problem.model
    U = model.units
    path = Path(path)
    title = title or f"{model.name} — structural analysis"
    su, lu, fu = U.unit("stress"), U.unit("length"), U.unit("force")
    meta_ = getattr(results, "meta", {}) or {}
    if meta_.get("mesh") is not None and meta_["mesh"] != model.mesh.digest():
        raise StaleResultError("write_report: the results were computed on another mesh than the model has now; "
                               "write the report before re-meshing, or run again")
    fe = problem.build()
    changed = meta_.get("problem") is not None and meta_["problem"] != problem.digest()
    if changed:
        import warnings

        warnings.warn("write_report: the problem (loads, supports, sections, ...) was changed after these results were "
                      "computed; the report says so", stacklevel=2)
    gov = table.governing()
    P = [f"<!DOCTYPE html><html><head><meta charset='utf-8'><title>{html.escape(title)}</title>"
         f"<style>{_CSS}</style></head><body>",
         f"<h1>{html.escape(title)}</h1><div class='meta'>{html.escape(document)}"
         f"{' · ' if document else ''}{date.today().isoformat()}"
         + (f" · {html.escape(author)}" if author else "") + f" · units {U.name}</div>"]

    # ---- 1 summary ------------------------------------------------------------------
    verdict = table.verdict
    cls = "ok" if verdict == "all margins positive" else "bad"
    if table.rows:
        w = min(table.rows, key=lambda r: r.mos)
        P.append(f"<h2>1 Summary</h2><p>Minimum margin of safety <span class='{cls}'>{w.mos:+.3f}</span> "
                 f"— {html.escape(w.check)}, load case {html.escape(w.step)} "
                 f"(<span class='{cls}'>{verdict}</span>).</p>")
    else:
        P.append(f"<h2>1 Summary</h2><p class='bad'>{verdict}.</p>")
    eq_rows, eq_bad, eq_about = [], False, None
    for st in fe.steps:
        if st["kind"] == "static" and st["name"] in results and results[st["name"]].spc_force is not None:
            e = equilibrium(problem, fe, st, results[st["name"]].spc_force, meta_.get("backend", ""))
            bad = e["force_error"] > 1e-4 or (not np.isnan(e["moment_error"]) and e["moment_error"] > 1e-4)
            eq_bad |= bad
            known = not np.isnan(e["moment_error"])
            eq_rows.append({"Load case": st["name"], f"Applied ΣF [{fu}]": _vec(e["applied_F"]),
                            f"Reaction ΣF [{fu}]": _vec(e["reaction_F"]),
                            f"Applied ΣM [{fu}·{lu}]": _vec(e["applied_M"]),
                            f"Reaction ΣM [{fu}·{lu}]": _vec(e["reaction_M"]) if known else
                            "unknown (solver gives no shell moment reactions)",
                            "Force error": f"{e['force_error']:.1e}",
                            "Moment error": f"{e['moment_error']:.1e}" if known else "not checked",
                            "Status": "FAIL" if bad else ("OK" if known else "OK (forces only)")})
            eq_about = e["about"]
    partial = any(r["Status"] == "OK (forces only)" for r in eq_rows)
    P.append(f"<p>Equilibrium checks: <span class='{'bad' if eq_bad else 'ok'}'>"
             f"{'FAILED — see section 5' if eq_bad else 'all load cases balance (≤ 1e-4)'}</span>"
             + (" <span class='bad'>— moment balance not checked for some load cases</span>" if partial else "")
             + ".</p>")
    if changed:
        P.append("<p class='bad'>The problem definition was changed after these results were computed: loads, supports "
                 "and sections listed below may not be the ones that were solved. Run again.</p>")
    for note in table.notes:
        P.append(f"<p class='bad'>{html.escape(note)}</p>")
    meta0 = getattr(results, "meta", {}) or {}
    if meta0.get("backend"):
        iss = problem.validate(meta0["backend"], meta0.get("dialect"))
        if iss.warnings:
            P.append("<p><b>Model warnings (validate):</b></p><ul>"
                     + "".join(f"<li class='small'>{html.escape(w)}</li>" for w in iss.warnings) + "</ul>")
    for k, v in (extra or {}).items():
        P.append(f"<p><b>{html.escape(k)}:</b> {html.escape(v)}</p>")

    # ---- 2 traceability ----------------------------------------------------------------
    meta = getattr(results, "meta", {}) or {}
    tr = [{"Item": "Solver", "Value": f"{meta.get('solver', '?')} {meta.get('solver_version', '')}".strip()},
          {"Item": "gusset", "Value": meta.get("gusset_version", "?")},
          {"Item": "Run directory", "Value": meta.get("workdir", "")}]
    tr += [{"Item": "Input deck", "Value": f"{Path(d['file']).name}  sha256:{d['sha256']}"}
           for d in meta.get("decks", [])]
    P.append("<h2>2 Traceability</h2>" + _table_html(tr)
             + "<table class='sign'><tr><th>Role</th><th>Name</th><th>Signature / date</th></tr>"
             + "".join(f"<tr><td>{r}</td><td></td><td></td></tr>" for r in ("Prepared", "Checked", "Approved"))
             + "</table>")

    # ---- 3 model --------------------------------------------------------------------
    from ..core.mesh.quality import jacobian_ratio

    n_el, jmin = {}, {}
    for tname, eids, _c, _s in fe.blocks:
        n_el[tname] = n_el.get(tname, 0) + len(eids)
    for b in model.mesh.blocks:
        r = jacobian_ratio(model.mesh.xyz, b)
        if r is not None and len(r) and b.dim >= 2:
            jmin[b.type.name] = float(r.min())
    repairs = [op.report.get("repairs") for op in getattr(model.history, "ops", [])
               if getattr(op, "name", "") == "mesh" and isinstance(getattr(op, "report", None), dict)
               and op.report.get("repairs")]
    mp = problem.mass_properties()
    secs = []
    for s in problem.sections.values():
        n = sum(len(b[1]) for b in fe.blocks if b[3] == s.id)
        secs.append({"Section": s.name, "Kind": s.kind, "Material": s.material.name,
                     f"Thickness [{lu}]": "" if s.thickness is None else f"{s.thickness:.4g}", "Elements": n,
                     f"Mass [{U.unit('mass')}]": f"{mp['by_section'].get(s.name, 0.0):.5g}"})
    mats = []
    for m in {s.material.name: s.material for s in problem.sections.values()}.values():
        mats.append({"Material": m.name, f"E [{su}]": f"{m.E:.4g}", "ν": f"{m.nu:.3g}",
                     f"ρ [{U.unit('density')}]": "" if m.rho is None else f"{m.rho:.4g}",
                     f"Yield [{su}]": "" if m.yield_strength is None else f"{m.yield_strength:.4g}",
                     f"Ultimate [{su}]": "" if m.ultimate_strength is None else f"{m.ultimate_strength:.4g}"})
    In = mp["inertia_cg"]
    P.append("<h2>3 Model</h2>"
             f"<p>{len(fe.node_ids)} nodes; elements: " + ", ".join(f"{n} {t}" for t, n in n_el.items())
             + ". Curved-element validity (min det J / max det J): "
             + (", ".join(f"{t} {v:.3f}" for t, v in jmin.items()) or "n/a")
             + (f"; repairs: {html.escape(str(repairs[-1]))}" if repairs else "") + ".</p>"
             + _table_html(secs) + _table_html(mats)
             + f"<p>Mass {mp['mass']:.6g} {U.unit('mass')}; CG {_vec(mp['cg'])} {lu}; inertia about CG "
               f"[{U.unit('mass')}·{lu}²]: Ixx {In[0, 0]:.5g}, Iyy {In[1, 1]:.5g}, Izz {In[2, 2]:.5g}, "
               f"Ixy {In[0, 1]:.4g}, Iyz {In[1, 2]:.4g}, Izx {In[2, 0]:.4g}.</p>")

    # ---- 4 boundary conditions and loads -------------------------------------------------
    fixes = [{"Constraint": f.name, "DOFs": f.dofs, "On": _describe_target(f.on, model),
              "Nodes": len(fe.fixes[f.name][1])} for f in problem.fixes.values()]
    coup = []
    for c in problem.couplings.values():
        nid = fe.ref_nodes[c.ref.name][0]
        deps = next(x[3] for x in fe.rigid + fe.distributing if x[1] == nid)
        coup.append({"Coupling": c.name, "Type": "RBE2 (rigid)" if c.kind == "rigid" else
                     f"RBE3 (distributing, {c.weighting})", "On": _describe_target(c.on, model),
                     f"Reference [{lu}]": _vec(c.ref.xyz), "DOFs": c.dofs, "Nodes": len(deps)})
    masses = [{"Point mass": pm.name, "At": pm.at.name, f"Mass [{U.unit('mass')}]": f"{pm.mass:.5g}",
               "Inertia (Ixx..Izx)": "" if pm.inertia is None else _vec(pm.inertia)}
              for pm in problem.masses.values()]
    loads = []
    for st in problem.steps.values():
        if st.kind != "static":
            continue
        for ld in st.loads:
            v = ld.value
            val = (f"field {v.name}" if hasattr(v, "components") else
                   _vec(v) if np.ndim(v) else f"{float(v):.4g}")
            unit = {"force": fu, "moment": f"{fu}·{lu}", "pressure": su,
                    "gravity": U.unit("acceleration")}.get(ld.kind, "")
            loads.append({"Load case": st.name, "Type": ld.kind, "On": _describe_target(ld.target, model),
                          "Value": f"{val} {unit}"})
    P.append("<h2>4 Boundary conditions and loads</h2>" + _table_html(fixes) + _table_html(coup)
             + (_table_html(masses) if masses else "") + _table_html(loads))

    # ---- 5 equilibrium / 6 modal ---------------------------------------------------------
    P.append("<h2>5 Equilibrium</h2><p class='small'>Applied loads (incl. consistent gravity loads) against "
             "the reactions; moments about the model centre "
             + (_vec(eq_about) + f" {lu}" if eq_about is not None else "") + ". Errors are relative; limit 1e-4.</p>"
             + _table_html(eq_rows))
    for n, r in results.items():
        if r.kind == "modal" and r.frequencies is not None:
            st = next(s for s in fe.steps if s["name"] == n)
            n0 = rigid_mode_count(r.frequencies)
            P.append(f"<h2>6 Modes — {html.escape(n)}</h2><p>"
                     f"{'Free-free' if not st['fix_names'] else 'Constrained'}; {n0} rigid-body mode(s)"
                     f"{' (expected 6)' if not st['fix_names'] else ''}.</p>"
                     + _table_html([{"Mode": i + 1, "Frequency [Hz]": f"{f:.5g}"}
                                    for i, f in enumerate(r.frequencies)]))

    # ---- 7 margins -------------------------------------------------------------------
    crow = []
    for ch in table.checks:
        a = ch.allowable
        prop = PROPERTY_ALLOWABLES.get(a.strip().lower()) if isinstance(a, str) else None
        crow.append({"Check": ch.name, "Quantity": QUANTITIES[ch.quantity],
                     "Allowable": f"material {prop}" if prop else str(a),
                     "Source": ch.allowable_source or ("material card" if prop else "stated"),
                     "FOS": f"{ch.fos:.4g}",
                     "Factors": ", ".join(f"{k} {v:.4g}" for k, v in ch.factors.items()) or "—",
                     "Total": f"{ch.fos_total:.4g}",
                     "Region": _describe_target(ch.region, model),
                     "Excluded zone": (f"{_describe_target(ch.exclude, model)} + {ch.exclude_distance}"
                                       if ch.exclude is not None else "none")})
    src = {r.stress_nodal.meta.get("source", "gusset recovery from displacements")
           for r in results.values() if r.kind == "static" and r.stress_nodal is not None} or {"none available"}
    P.append("<h2>7 Margins of safety</h2>"
             "<p class='small'>MoS = allowable / (FOS × Π factors × applied) − 1. Applied: nodal stress ("
             + html.escape("; ".join(sorted(src))) + "); where materials meet, each material is checked with the "
             "stress of its own elements (unaveraged element-node stress; if the solver result has none, the "
             "cross-material average is used and noted in the summary). The governing (node, material) has the "
             "lowest margin; nodes within the stated distance of the excluded zones are not checked, their peak "
             "is listed.</p>"
             + _table_html(crow) + "<h3>Governing load case per check</h3>"
             + _table_html(list(table._records(True))) + "<h3>All load cases</h3>"
             + _table_html(list(table._records())))

    # ---- figures -------------------------------------------------------------------
    if figures and gov:
        try:
            from ..viz.viewer import show

            with tempfile.TemporaryDirectory() as d:
                for r in gov.values():
                    meas = stress_measures(results[r.step].stress_nodal)
                    vals = _applied(meas, r.quantity)
                    fld = meas._replace(name=r.quantity, values=vals[:, None], components=(r.quantity,))
                    imgs = []
                    for view in ("front", "back"):
                        png = Path(d) / f"f_{view}.png"
                        p = show(model.mesh, field=fld, off_screen=True, window_size=(900, 650), show_edges=False,
                                 scalar_bar_title=f"{QUANTITIES[r.quantity]} [{su}]", mark=[r.xyz])
                        if len(r.excluded_ids):
                            p.add_points(model.mesh.coords(r.excluded_ids), color="#888888", point_size=4)
                        p.add_point_labels([r.xyz], [f"{r.check}: MoS {r.mos:+.2f}"], font_size=14, point_size=1,
                                           shape_opacity=0.7, always_visible=True)
                        p.view_isometric()
                        if view == "back":
                            p.camera.azimuth = 180
                            p.camera.elevation = -30
                        p.reset_camera()
                        p.screenshot(str(png))
                        p.close()
                        imgs.append(base64.b64encode(png.read_bytes()).decode())
                    P.append(f"<h3>{html.escape(r.check)} — {html.escape(QUANTITIES[r.quantity])}, "
                             f"{html.escape(r.step)}</h3><p class='small'>magenta: governing node {r.node}; grey "
                             "dots: excluded nodes"
                             + ("" if np.isnan(r.peak_excluded) else
                                f" (peak there {r.peak_excluded:.4g} {su}, included in the contour)") + ".</p>"
                             + "".join(f"<img style='max-width:49%' src='data:image/png;base64,{b}'/>"
                                       for b in imgs))
        except Exception as exc:  # figures are optional; never lose the report over them
            P.append(f"<p class='small'>figures skipped: {html.escape(str(exc))}</p>")
    P.append("<p class='small'>Generated by gusset.</p></body></html>")
    path.write_text("\n".join(P))
    return path
