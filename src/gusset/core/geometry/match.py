"""Engine-neutral entity matching: map an external tool's entities back to gusset IDs.

Mesh engines (gmsh, Netgen, ...) re-import our B-rep and number entities their own way.
:func:`signatures` gives a (measure, centre) per entity and dimension; :func:`match`
pairs them with the engine's own signatures and returns a verification report.
Degenerated edges (sphere poles, cone apexes, closed revolves) are matched by their vertex.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class MatchReport:
    mapping: dict[int, dict[int, int]]  # dim -> {engine tag: gusset id}
    method: dict[int, str]  # dim -> "identity" | "geometric"
    unmatched_engine: dict[int, list[int]] = field(default_factory=dict)
    unmatched_ours: dict[int, list[int]] = field(default_factory=dict)

    @property
    def ok(self) -> bool:
        return not any(self.unmatched_engine.values())


def signatures(geo) -> dict[int, tuple[np.ndarray, np.ndarray]]:
    """dim -> (measure (n,), centre (n,3)) for vertices (0) .. solids (3)."""
    from OCP.BRepGProp import BRepGProp
    from OCP.GProp import GProp_GProps

    out: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    out[0] = (np.zeros(geo.n_vertices), geo.vertex_xyz.copy())
    et = geo.edge_table
    c1 = np.full((geo.n_edges, 3), np.nan)
    for i in range(1, geo.n_edges + 1):
        if et.degenerated[i - 1]:
            v = geo.sub_ids("vertex", "edge", i)
            if len(v):
                c1[i - 1] = geo.vertex_xyz[v[0] - 1]
            continue
        p = GProp_GProps()
        BRepGProp.LinearProperties_s(geo.shape_of("edge", i), p)
        q = p.CentreOfMass()
        c1[i - 1] = (q.X(), q.Y(), q.Z())
    out[1] = (np.where(et.degenerated, 0.0, et.length), c1)
    ft = geo.face_table
    out[2] = (ft.area.copy(), ft.centroid.copy())
    m3, c3 = np.empty(geo.n_solids), np.empty((geo.n_solids, 3))
    for i in range(1, geo.n_solids + 1):
        p = GProp_GProps()
        BRepGProp.VolumeProperties_s(geo.shape_of("solid", i), p)
        m3[i - 1] = p.Mass()
        q = p.CentreOfMass()
        c3[i - 1] = (q.X(), q.Y(), q.Z())
    out[3] = (m3, c3)
    return out


def match(ours: dict[int, tuple[np.ndarray, np.ndarray]],
          theirs: dict[int, tuple[list[int], np.ndarray, np.ndarray]],
          size: float) -> MatchReport:
    """Pair engine entities (tags, measure, centre) with ours per dimension.

    First tries the identity hypothesis (tag i == gusset id i, which holds when the engine
    binds OCC sub-shapes in TopExp map order) and verifies it; otherwise matches by centre
    and measure, rejecting ambiguous pairs.
    """
    tol_c = 1e-6 * max(size, 1e-12)
    rep = MatchReport({}, {})
    for dim in (0, 1, 2, 3):
        tags, g_m, g_c = theirs.get(dim, ([], np.empty(0), np.empty((0, 3))))
        m_o, c_o = ours[dim]
        n_o = len(m_o)
        scale = max(size, 1e-12) ** max(dim, 1)

        def same(k, j, g_m=g_m, g_c=g_c, m_o=m_o, c_o=c_o, scale=scale, dim=dim):
            if np.isnan(c_o[j]).any() or np.linalg.norm(g_c[k] - c_o[j]) > 1e3 * tol_c:
                return False
            return dim == 0 or abs(g_m[k] - m_o[j]) <= 1e-6 * max(abs(m_o[j]), 1e-9 * scale)

        if all(1 <= t <= n_o and same(k, t - 1) for k, t in enumerate(tags)):
            rep.mapping[dim] = {int(t): int(t) for t in tags}
            rep.method[dim] = "identity"
        else:
            mapping, used, bad = {}, set(), []
            valid = ~np.isnan(c_o).any(axis=1)
            for k, t in enumerate(tags):
                d = np.linalg.norm(np.nan_to_num(c_o, nan=np.inf) - g_c[k], axis=1)
                d[~valid] = np.inf
                if dim > 0:
                    rel = np.abs(m_o - g_m[k]) / np.maximum(np.abs(m_o), 1e-9 * scale)
                    d[(rel > 1e-5) & ~((m_o == 0) & (np.abs(g_m[k]) <= 1e-9 * scale))] = np.inf
                order = [int(j) for j in np.argsort(d) if np.isfinite(d[j]) and int(j) + 1 not in used]
                if not order or d[order[0]] > 1e3 * tol_c:
                    bad.append(int(t))
                    continue
                mapping[int(t)] = order[0] + 1
                used.add(order[0] + 1)
            rep.mapping[dim] = mapping
            rep.method[dim] = "geometric"
            if bad:
                rep.unmatched_engine[dim] = bad
        hit = set(rep.mapping[dim].values())
        miss = [j for j in range(1, n_o + 1) if j not in hit]
        if miss:
            rep.unmatched_ours[dim] = miss
    return rep
