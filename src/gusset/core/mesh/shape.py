"""Shape functions (VTK node order) and quadrature for the element types gusset integrates itself
(stress recovery, quality checks, body-force and mass integrals)."""

from __future__ import annotations

import numpy as np

TET10_NAT = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1], [.5, 0, 0], [.5, .5, 0], [0, .5, 0],
                      [0, 0, .5], [.5, 0, .5], [0, .5, .5]], float)
TET_MIDS = ((0, 1), (1, 2), (2, 0), (0, 3), (1, 3), (2, 3))
TRI_MIDS = ((0, 1), (1, 2), (2, 0))
_DL3 = np.array([[-1, -1, -1], [1, 0, 0], [0, 1, 0], [0, 0, 1]], float)
_DL2 = np.array([[-1, -1], [1, 0], [0, 1]], float)


def tet10_dN(nat: np.ndarray) -> np.ndarray:
    """(p, 10, 3) shape-function derivatives (VTK node order) at natural points ``nat`` (p, 3)."""
    L = np.column_stack([1 - nat.sum(axis=1), nat])
    out = np.zeros((len(nat), 10, 3))
    for i in range(4):
        out[:, i] = (4 * L[:, i] - 1)[:, None] * _DL3[i]
    for k, (a, b) in enumerate(TET_MIDS):
        out[:, 4 + k] = 4 * (L[:, b][:, None] * _DL3[a] + L[:, a][:, None] * _DL3[b])
    return out


def tri6_dN(nat: np.ndarray) -> np.ndarray:
    """(p, 6, 2) shape-function derivatives (VTK node order) at natural points ``nat`` (p, 2)."""
    L = np.column_stack([1 - nat.sum(axis=1), nat])
    out = np.zeros((len(nat), 6, 2))
    for i in range(3):
        out[:, i] = (4 * L[:, i] - 1)[:, None] * _DL2[i]
    for k, (a, b) in enumerate(TRI_MIDS):
        out[:, 3 + k] = 4 * (L[:, b][:, None] * _DL2[a] + L[:, a][:, None] * _DL2[b])
    return out


def tet10_N(nat: np.ndarray) -> np.ndarray:
    """(p, 10) shape-function values at natural points ``nat`` (p, 3)."""
    L = np.column_stack([1 - nat.sum(axis=1), nat])
    out = np.empty((len(nat), 10))
    out[:, :4] = L * (2 * L - 1)
    for k, (a, b) in enumerate(TET_MIDS):
        out[:, 4 + k] = 4 * L[:, a] * L[:, b]
    return out


def tri6_N(nat: np.ndarray) -> np.ndarray:
    """(p, 6) shape-function values at natural points ``nat`` (p, 2)."""
    L = np.column_stack([1 - nat.sum(axis=1), nat])
    out = np.empty((len(nat), 6))
    out[:, :3] = L * (2 * L - 1)
    for k, (a, b) in enumerate(TRI_MIDS):
        out[:, 3 + k] = 4 * L[:, a] * L[:, b]
    return out


def linear_N(nat: np.ndarray) -> np.ndarray:
    return np.column_stack([1 - nat.sum(axis=1), nat])


def linear_dN(nat: np.ndarray, dim: int) -> np.ndarray:
    d = _DL3 if dim == 3 else _DL2
    return np.broadcast_to(d, (len(nat), dim + 1, dim)).copy()


def simplex_rule(dim: int, n: int = 4) -> tuple[np.ndarray, np.ndarray]:
    """Collapsed (Duffy) Gauss rule on the unit simplex: exact to degree 2n-1 - dim + 1.
    Weights sum to the simplex volume (1/6 tet, 1/2 triangle)."""
    x, w = np.polynomial.legendre.leggauss(n)
    x, w = 0.5 * (x + 1), 0.5 * w
    if dim == 2:
        u, v = np.meshgrid(x, x, indexing="ij")
        wu, wv = np.meshgrid(w, w, indexing="ij")
        pts = np.column_stack([u.ravel(), (v * (1 - u)).ravel()])
        return pts, (wu * wv * (1 - u)).ravel()
    u, v, t = np.meshgrid(x, x, x, indexing="ij")
    wu, wv, wt = np.meshgrid(w, w, w, indexing="ij")
    pts = np.column_stack([u.ravel(), (v * (1 - u)).ravel(), (t * (1 - u) * (1 - v)).ravel()])
    return pts, (wu * wv * wt * (1 - u) ** 2 * (1 - v)).ravel()


def element_functions(type_name: str):
    """(N(nat), dN(nat), dim) for the simplex types, or None."""
    return {
        "tet10": (tet10_N, tet10_dN, 3),
        "tet4": (linear_N, lambda p: linear_dN(p, 3), 3),
        "tri6": (tri6_N, tri6_dN, 2),
        "tri3": (linear_N, lambda p: linear_dN(p, 2), 2),
    }.get(type_name)
