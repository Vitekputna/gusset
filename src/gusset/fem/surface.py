"""Consistent nodal loads on surface elements (isoparametric, handles curved tri6/quad8).

For a surface element with nodes x_j, pressure p (scalar per node, interpolated) or traction
t (vector per area), the equivalent nodal forces are

    f_i = - int N_i p n dA        (pressure: acts against the outward normal n)
    f_i =   int N_i t   dA        (traction)

``n dA = (dx/dxi x dx/deta) dxi deta`` follows the element node order; callers flip the sign
for elements whose ordering gives an inward normal.
"""

from __future__ import annotations

import numpy as np

# ---- quadrature ------------------------------------------------------------------------
_TRI_PTS = np.array([[0.445948490915965, 0.445948490915965], [0.445948490915965, 0.108103018168070],
                     [0.108103018168070, 0.445948490915965], [0.091576213509771, 0.091576213509771],
                     [0.091576213509771, 0.816847572980459], [0.816847572980459, 0.091576213509771]])
_TRI_W = np.array([0.223381589678011] * 3 + [0.109951743655322] * 3) * 0.5
_g = np.array([-np.sqrt(0.6), 0.0, np.sqrt(0.6)])
_gw = np.array([5 / 9, 8 / 9, 5 / 9])
_QUAD_PTS = np.array([[a, b] for a in _g for b in _g])
_QUAD_W = np.array([wa * wb for wa in _gw for wb in _gw])


def _tri3(xi, eta):
    N = np.column_stack([1 - xi - eta, xi, eta])
    dxi = np.tile([-1.0, 1.0, 0.0], (len(xi), 1))
    deta = np.tile([-1.0, 0.0, 1.0], (len(xi), 1))
    return N, dxi, deta


def _tri6(xi, eta):
    L1, L2, L3 = 1 - xi - eta, xi, eta
    N = np.column_stack([L1 * (2 * L1 - 1), L2 * (2 * L2 - 1), L3 * (2 * L3 - 1),
                         4 * L1 * L2, 4 * L2 * L3, 4 * L3 * L1])
    # d/dxi: dL1=-1, dL2=1, dL3=0 ; d/deta: dL1=-1, dL2=0, dL3=1
    dxi = np.column_stack([-(4 * L1 - 1), 4 * L2 - 1, 0 * L3,
                           4 * (L1 - L2), 4 * L3, -4 * L3])
    deta = np.column_stack([-(4 * L1 - 1), 0 * L2, 4 * L3 - 1,
                            -4 * L2, 4 * L2, 4 * (L1 - L3)])
    return N, dxi, deta


_Q = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]], float)


def _quad4(xi, eta):
    N = 0.25 * (1 + np.outer(xi, _Q[:, 0])) * (1 + np.outer(eta, _Q[:, 1]))
    dxi = 0.25 * _Q[:, 0] * (1 + np.outer(eta, _Q[:, 1]))
    deta = 0.25 * _Q[:, 1] * (1 + np.outer(xi, _Q[:, 0]))
    return N, dxi, deta


def _quad8(xi, eta):
    X, E = xi[:, None], eta[:, None]
    xc, ec = _Q[:, 0], _Q[:, 1]
    Nc = 0.25 * (1 + X * xc) * (1 + E * ec) * (X * xc + E * ec - 1)
    dNc_x = 0.25 * xc * (1 + E * ec) * (2 * X * xc + E * ec)
    dNc_e = 0.25 * ec * (1 + X * xc) * (X * xc + 2 * E * ec)
    # mid-side nodes 4:(0,1) eta=-1, 5:(1,2) xi=1, 6:(2,3) eta=1, 7:(3,0) xi=-1
    N4 = 0.5 * (1 - X ** 2) * (1 - E)
    N5 = 0.5 * (1 + X) * (1 - E ** 2)
    N6 = 0.5 * (1 - X ** 2) * (1 + E)
    N7 = 0.5 * (1 - X) * (1 - E ** 2)
    N = np.hstack([Nc, N4, N5, N6, N7])
    dxi = np.hstack([dNc_x, -X * (1 - E), 0.5 * (1 - E ** 2), -X * (1 + E), -0.5 * (1 - E ** 2)])
    deta = np.hstack([dNc_e, -0.5 * (1 - X ** 2), -E * (1 + X), 0.5 * (1 - X ** 2), -E * (1 - X)])
    return N, dxi, deta


RULES = {
    "tri3": (_tri3, _TRI_PTS, _TRI_W),
    "tri6": (_tri6, _TRI_PTS, _TRI_W),
    "quad4": (_quad4, _QUAD_PTS, _QUAD_W),
    "quad8": (_quad8, _QUAD_PTS, _QUAD_W),
}


def integrate(etype: str, X: np.ndarray, p: np.ndarray | None = None,
              t: np.ndarray | None = None) -> np.ndarray:
    """Nodal forces for ``E`` elements of one type.

    X: (E, k, 3) node coordinates. p: (E, k) nodal pressures, or t: (E, 3) traction per element.
    Returns (E, k, 3) forces. Pressure uses the element's own normal orientation.
    """
    if etype not in RULES:
        raise ValueError(f"no surface integration rule for {etype}")
    fn, pts, w = RULES[etype]
    N, dxi, deta = fn(pts[:, 0], pts[:, 1])  # (q, k)
    a1 = np.einsum("qk,ekc->eqc", dxi, X)
    a2 = np.einsum("qk,ekc->eqc", deta, X)
    ndA = np.cross(a1, a2)  # (E, q, 3), |.| = area jacobian
    if p is not None:
        pq = np.einsum("qk,ek->eq", N, p)  # pressure at quadrature points
        return -np.einsum("q,qk,eq,eqc->ekc", w, N, pq, ndA)
    if t is not None:
        dA = np.linalg.norm(ndA, axis=2)  # (E, q)
        return np.einsum("q,qk,eq,ec->ekc", w, N, dA, t)
    raise ValueError("give p or t")


def areas(etype: str, X: np.ndarray) -> np.ndarray:
    fn, pts, w = RULES[etype]
    _, dxi, deta = fn(pts[:, 0], pts[:, 1])
    a1 = np.einsum("qk,ekc->eqc", dxi, X)
    a2 = np.einsum("qk,ekc->eqc", deta, X)
    return np.einsum("q,eq->e", w, np.linalg.norm(np.cross(a1, a2), axis=2))


_TRI_NODES = np.array([[0, 0], [1, 0], [0, 1], [.5, 0], [.5, .5], [0, .5]], float)
_QUAD_NODES = np.vstack([_Q, [[0, -1], [1, 0], [0, 1], [-1, 0]]])


def normals_at_nodes(etype: str, X: np.ndarray) -> np.ndarray:
    """Unit normals (E, k, 3) at the element's own nodes."""
    fn, _, _ = RULES[etype]
    c = (_TRI_NODES if etype.startswith("tri") else _QUAD_NODES)[:X.shape[1]]
    _, dxi, deta = fn(c[:, 0], c[:, 1])
    n = np.cross(np.einsum("qk,ekc->eqc", dxi, X), np.einsum("qk,ekc->eqc", deta, X))
    return n / np.maximum(np.linalg.norm(n, axis=2, keepdims=True), 1e-300)


def normals_at_centre(etype: str, X: np.ndarray) -> np.ndarray:
    fn, _, _ = RULES[etype]
    c = np.array([[1 / 3, 1 / 3]]) if etype.startswith("tri") else np.array([[0.0, 0.0]])
    _, dxi, deta = fn(c[:, 0], c[:, 1])
    n = np.cross(np.einsum("qk,ekc->ec", dxi, X), np.einsum("qk,ekc->ec", deta, X))
    return n / np.linalg.norm(n, axis=1, keepdims=True)
