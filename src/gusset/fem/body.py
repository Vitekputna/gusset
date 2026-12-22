"""Consistent nodal body forces (gravity / inertia relief): f_i = sum_e rho a int N_i dV.

Used where gusset needs the external load vector itself, e.g. to turn CalculiX's RF output
(internal forces at constrained nodes) into true reactions, and for load-balance reports.
"""

from __future__ import annotations

import numpy as np

from ..core.mesh.shape import element_functions, simplex_rule


def body_force_nodal(problem, accel, nodes=None) -> dict[int, np.ndarray]:
    """{node id: (3,) force} for acceleration ``accel`` (model units, (3,)).

    ``nodes`` restricts the result (and the work) to elements touching those nodes.
    Simplex elements are integrated exactly; other types get an equal split of the element
    mass (flagged in the returned dict under key ``-1`` as the approximate share, if any).
    """
    fe = problem.build()
    mesh = problem.model.mesh
    a = np.asarray(accel, float)
    secs = {s.id: s for s in fe.sections}
    want = None if nodes is None else np.unique(np.asarray(list(nodes), np.int64))
    out: dict[int, np.ndarray] = {}

    def add(nids, f):
        for n, v in zip(nids.tolist(), f, strict=True):
            if want is None or n in want_set:
                out[n] = out.get(n, np.zeros(3)) + v

    want_set = set() if want is None else set(want.tolist())
    rules = {d: simplex_rule(d) for d in (2, 3)}
    for tname, _eids, conn, sid in fe.blocks:
        sec = secs[sid]
        rho = sec.material.rho or 0.0
        if rho == 0.0:
            continue
        if want is not None:
            rows = np.isin(conn, want).any(axis=1)
            if not rows.any():
                continue
            conn = conn[rows]
        X = mesh.xyz[mesh.node_index(conn.ravel()).reshape(conn.shape)]
        funcs = element_functions(tname)
        scale = rho * (sec.thickness if sec.kind == "shell" else 1.0)
        if funcs is None:
            from ..core.mesh.mesh import ElementBlock, _block_measure

            idx = mesh.node_index(conn.ravel()).reshape(conn.shape)
            meas = _block_measure(mesh.xyz, ElementBlock(tname, np.arange(len(conn)), idx, None))
            share = (scale * meas / conn.shape[1])[:, None] * a
            for j in range(conn.shape[1]):
                add(conn[:, j], share)
            out[-1] = out.get(-1, np.zeros(3)) + share.sum(axis=0) * conn.shape[1]
            continue
        N, dN, dim = funcs
        pts, w = rules[dim]
        Nv, dNv = N(pts), dN(pts)  # (p, n), (p, n, dim)
        J = np.einsum("ena,pnb->peab", X, dNv)
        if dim == 3:
            detj = np.linalg.det(J)
        else:
            detj = np.linalg.norm(np.cross(J[..., 0], J[..., 1]), axis=-1)
        integ = np.einsum("p,pn,pe->en", w, Nv, detj) * scale  # (E, n) = rho int N_i dV
        for j in range(conn.shape[1]):
            add(conn[:, j], integ[:, j][:, None] * a)
    for pm in problem.masses.values():
        nid = pm.at.node_id if pm.at.node_id is not None else fe.ref_nodes.get(pm.at.name, (None,))[0]
        if nid is not None and (want is None or nid in want_set):
            out[int(nid)] = out.get(int(nid), np.zeros(3)) + pm.mass * a
    return out
