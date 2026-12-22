"""Element validity of curved (quadratic) elements.

A tet10 whose mid-side nodes were moved onto a curved surface can have a Jacobian determinant
that is positive at every node yet vanishes or changes sign *inside* the element. Solvers
react differently (MYSTRAN refuses the deck, CalculiX integrates over the four Gauss points and
silently returns polluted stresses), so gusset checks this itself, solver-independently.

The determinant of a tet10 is a cubic polynomial; it is sampled on a 5-per-edge lattice
(35 points) plus the Gauss points of the 4- and 5-point rules. That is a check, not a bound
(the gmsh engine additionally uses gmsh's exact Bezier-bound ``minSJ``).
"""

from __future__ import annotations

import numpy as np

from .mesh import ElementBlock
from .shape import TET_MIDS, TRI_MIDS, tet10_dN, tri6_dN


def _lattice(dim: int, n: int = 4) -> np.ndarray:
    pts = []
    for i in range(n + 1):
        for j in range(n + 1 - i):
            if dim == 2:
                pts.append((i / n, j / n))
                continue
            for k in range(n + 1 - i - j):
                pts.append((i / n, j / n, k / n))
    return np.array(pts, float)


_a, _b = 0.5854101966249685, 0.1381966011250105
TET_SAMPLES = np.vstack([_lattice(3), [[_b, _b, _b], [_a, _b, _b], [_b, _a, _b], [_b, _b, _a]],
                         [[1 / 6, 1 / 6, 1 / 6], [.5, 1 / 6, 1 / 6], [1 / 6, .5, 1 / 6], [1 / 6, 1 / 6, .5]]])
TRI_SAMPLES = np.vstack([_lattice(2), [[1 / 6, 1 / 6], [2 / 3, 1 / 6], [1 / 6, 2 / 3]]])
_DN_TET = tet10_dN(TET_SAMPLES)
_DN_TRI = tri6_dN(TRI_SAMPLES)


def jacobian_ratio(xyz: np.ndarray, block: ElementBlock) -> np.ndarray | None:
    """Per element: min(det J) / max(|det J|) over the sample points; <= 0 means invalid.

    Straight-sided elements give 1. For shells (tri6) the "determinant" is the area rate
    projected on the straight element's normal. Returns None for types not checked.
    """
    name = block.type.name
    if not len(block):
        return np.ones(0)
    X = xyz[block.conn]
    if name == "tet10":
        J = np.einsum("ena,pnb->peab", X, _DN_TET)
        d = np.linalg.det(J)  # (p, E)
    elif name == "tri6":
        J = np.einsum("ena,pnb->peab", X, _DN_TRI)  # (p, E, 3, 2)
        n0 = np.cross(X[:, 1] - X[:, 0], X[:, 2] - X[:, 0])
        n0 /= np.maximum(np.linalg.norm(n0, axis=1, keepdims=True), 1e-300)
        d = np.einsum("pea,ea->pe", np.cross(J[..., 0], J[..., 1]), n0)
    elif name in ("tet4", "tri3"):
        return np.ones(len(block))  # constant Jacobian; sign checked by Mesh.validate via measures
    else:
        return None
    big = np.maximum(np.abs(d).max(axis=0), 1e-300)
    return d.min(axis=0) / big


def invalid_elements(mesh, threshold: float = 0.0) -> dict[str, np.ndarray]:
    """Element ids per type whose Jacobian ratio is <= ``threshold``."""
    out = {}
    for b in mesh.blocks:
        r = jacobian_ratio(mesh.xyz, b)
        if r is not None and len(r):
            bad = b.ids[r <= threshold]
            if len(bad):
                out[b.type.name] = bad
    return out


def straighten(mesh, element_ids) -> int:
    """Move the mid-side nodes of the given quadratic elements to their edge midpoints
    (last-resort repair; shared nodes straighten the neighbours' edge too). Returns nodes moved."""
    ids = np.asarray(list(element_ids), np.int64)
    moved = set()
    for b in mesh.blocks:
        mids = {"tet10": TET_MIDS, "tri6": TRI_MIDS}.get(b.type.name)
        if mids is None:
            continue
        rows = np.flatnonzero(np.isin(b.ids, ids))
        nc = b.type.n_corners
        for r in rows:
            c = b.conn[r]
            for k, (i, j) in enumerate(mids):
                mesh.xyz[c[nc + k]] = 0.5 * (mesh.xyz[c[i]] + mesh.xyz[c[j]])
                moved.add(int(c[nc + k]))
    return len(moved)
