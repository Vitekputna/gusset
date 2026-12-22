"""Rule-based mesh preparation: which features to remove for a target element size, and which small
faces / short edges to absorb with virtual topology instead.

The rules are an engineer's defaults, every one overridable:

* fillets with radius below ``size / 2`` - a mesh of ``size`` cannot resolve them anyway;
* chamfers narrower than ``size / 2``;
* holes with a diameter and slots with a width below ``size / 2`` (bolt holes are usually larger
  and stay);
* thin steps / pads below ``size / 4``;
* nothing that touches a patch (loads and supports live there) or the ``keep`` selection.

What stays small after that (slivers, short edges that belong to no feature) is merged into a
neighbour by :func:`merge_groups` at meshing time; the geometry is not touched for those.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

DEFAULTS = {"fillets": 0.5, "chamfers": 0.5, "holes": 0.5, "slots": 0.5, "steps": 0.25}  # x size


@dataclass
class Plan:
    remove: list = field(default_factory=list)  # (kind, Feature)
    kept: list = field(default_factory=list)  # (kind, Feature, reason)

    def faces(self) -> list[int]:
        return sorted({int(f) for _k, ft in self.remove for f in ft.faces.ids})


def _limit(policy_value, size: float, kind: str, to_len):
    """None/False -> keep all; "auto"/True -> default fraction of size; a length -> that length."""
    if policy_value is None or policy_value is False:
        return None
    if policy_value is True or policy_value == "auto":
        return DEFAULTS[kind] * size
    return float(to_len(policy_value))


def plan(geo, size: float, policy: dict, protect: dict[int, str], to_len) -> Plan:
    """Features to remove under ``policy`` (kind -> "auto" | length | None); ``protect`` maps face ids
    to the reason they must stay (patch name, keep selection)."""
    F = geo.features
    out = Plan()
    taken: set[int] = set()
    found = []
    lim = _limit(policy.get("holes", "auto"), size, "holes", to_len)
    if lim is not None:
        found += [("hole", h) for h in F.holes() if 2 * h.params["radius"] < lim * (1 - 1e-9)]
    lim = _limit(policy.get("slots", "auto"), size, "slots", to_len)
    if lim is not None:
        found += [("slot", s_) for s_ in F.slots() if s_.params["width"] < lim * (1 - 1e-9)]
    lim = _limit(policy.get("steps", "auto"), size, "steps", to_len)
    if lim is not None:
        found += [("step", s_) for s_ in F.steps(lim)]
        found += [("spotface", s_) for s_ in F.spotfaces(lim)]  # (of holes that stay: a removed hole takes it)
    lim = _limit(policy.get("fillets", "auto"), size, "fillets", to_len)
    if lim is not None:
        found += [("fillet", f) for f in F.fillets(max_radius=lim)]
    lim = _limit(policy.get("chamfers", "auto"), size, "chamfers", to_len)
    if lim is not None:
        # hole-entry chamfers too: removed with their hole when it goes (their faces are then taken),
        # on their own when the hole stays (a 0.5 mm edge break on a kept bolt hole still blocks a mesh)
        found += [("chamfer", c) for c in F.chamfers(max_width=lim)
                  if not c.params.get("hole") or c.params.get("edge_break")]  # a countersink is a seat: kept
    for kind, ft in found:
        ids = {int(f) for f in ft.faces.ids}
        hit = sorted({protect[f] for f in ids if f in protect})
        if hit:
            out.kept.append((kind, ft, "on " + ", ".join(hit)))
            continue
        rim = _rim_patches(geo, kind, ft, protect)
        if rim:
            out.kept.append((kind, ft, "rim on " + ", ".join(rim)))
            continue
        if ids & taken:
            continue  # e.g. a hole-entry chamfer already going with its hole
        taken |= ids
        out.remove.append((kind, ft))
    return out


def _rim_patches(geo, kind: str, ft, protect: dict[int, str]) -> list[str]:
    """Patches on a hole's *rim*: a small entry face around it (a washer imprint, a spot face).
    Filling the hole would turn the ring into a disc and change the loaded area, so the hole stays.
    Large entry faces (a whole plate side under pressure) do not protect the hole."""
    if kind != "hole":
        return []
    entry = ft.params.get("entry")
    if entry is None:
        return []
    r = max([ft.params["radius"]] + [c["radius"] for c in ft.params.get("counterbores") or []]
            + ([ft.params["countersink"]["radius"]] if ft.params.get("countersink") else []))
    opening = np.pi * r * r
    out = set()
    for f in entry.ids:
        f = int(f)
        if f in protect and geo.face_table.area[f - 1] <= 10.0 * opening:
            out.add(protect[f])
    return sorted(out)


def merge_groups(geo, size: float, protected_edges: set[int] | None = None,
                 feature_angle: float = 20.0) -> list[tuple[str, list[int]]]:
    """Virtual-topology groups that absorb what is still too small for ``size``: each sliver face
    (width < size/4) joins the neighbour it shares its longest *smooth* edge with (dihedral angle
    below ``feature_angle``); each short edge (< size/4) joins an adjacent edge that continues it
    within ``feature_angle``. Never across ``protected_edges`` (patch / attribute boundaries) and
    never across a sharp edge: a compound surface folded over a corner cannot be meshed."""
    from .features import _edge_points, _perimeters

    protected = protected_edges or set()
    a, ft, et = geo.adjacency, geo.face_table, geo.edge_table
    lim = 0.25 * size
    perim = _perimeters(geo)
    width = 2 * ft.area / np.maximum(perim, 1e-300)
    group_of: dict[int, int] = {}
    groups: list[set[int]] = []
    for f in np.argsort(width) + 1:
        f = int(f)
        if width[f - 1] >= lim:
            break
        best = None
        for k in a.pairs_of(f).tolist():
            b, e = int(a.pair_b[k]), int(a.pair_edge[k])
            if b == f or e in protected or not a.edge_angle[e - 1] < feature_angle:
                continue
            ln = float(et.length[e - 1])
            if best is None or ln > best[0]:
                best = (ln, b)
        if best is None:
            continue
        b = best[1]
        gi = group_of.get(f, group_of.get(b))
        if gi is None:
            gi = len(groups)
            groups.append(set())
        for x in (f, b):
            if x in group_of and group_of[x] != gi:  # join two groups
                old = group_of[x]
                for y in groups[old]:
                    group_of[y] = gi
                groups[gi] |= groups[old]
                groups[old] = set()
            groups[gi].add(x)
            group_of[x] = gi
    out = [("face", sorted(g)) for g in groups if len(g) > 1]
    in_face_group = {f for _k, g in out for f in g}
    # short edges that are not interior to a merged face group
    eg: list[set[int]] = []
    eg_of: dict[int, int] = {}
    for e in range(1, geo.n_edges + 1):
        if et.length[e - 1] >= lim or et.degenerated[e - 1] or a.edge_is_seam[e - 1] or e in protected:
            continue
        fs = set(a.edge_faces.row(e).tolist())
        if fs and fs <= in_face_group and len({group_of.get(x) for x in fs}) == 1:
            continue  # disappears inside a merged surface
        best = None
        for v in a.edge_vertices.row(e).tolist():
            nb = [int(x) for x in a.vertex_edges.row(int(v)) if int(x) != e]
            if len(nb) != 1:  # a corner where 3+ edges meet must stay
                continue
            n = nb[0]
            if n in protected or et.degenerated[n - 1]:
                continue
            if _kink(geo, e, n, int(v), _edge_points) > feature_angle:
                continue
            ln = float(et.length[n - 1])
            if best is None or ln > best[0]:
                best = (ln, n)
        if best is None:
            continue
        n = best[1]
        gi = eg_of.get(e, eg_of.get(n))
        if gi is None:
            gi = len(eg)
            eg.append(set())
        for x in (e, n):
            if x in eg_of and eg_of[x] != gi:
                old = eg_of[x]
                for y in eg[old]:
                    eg_of[y] = gi
                eg[gi] |= eg[old]
                eg[old] = set()
            eg[gi].add(x)
            eg_of[x] = gi
    out += [("edge", sorted(g)) for g in eg if len(g) > 1]
    return out


def _kink(geo, e1: int, e2: int, v: int, edge_points) -> float:
    """Angle (deg) between edges e1 and e2 where they meet at vertex v (0 = smooth continuation)."""
    pv = geo.vertex_xyz[v - 1]
    dirs = []
    for e in (e1, e2):
        P = edge_points(geo, e, 9)
        k = 0 if np.linalg.norm(P[0] - pv) <= np.linalg.norm(P[-1] - pv) else -1
        q = P[1] if k == 0 else P[-2]
        d = q - pv
        n = np.linalg.norm(d)
        if n == 0:
            return 180.0
        dirs.append(d / n)
    # continuing edges leave the vertex in opposite directions
    return float(np.degrees(np.arccos(np.clip(-np.dot(dirs[0], dirs[1]), -1, 1))))
