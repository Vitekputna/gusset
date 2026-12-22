"""Element type registry. Canonical node ordering = VTK ordering."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ElementType:
    name: str
    dim: int
    n_nodes: int
    order: int
    n_corners: int
    vtk_id: int
    family: str  # point | line | tri | quad | tet | hex | wedge | pyramid
    # Faces (for 3-D) / edges (for 2-D) as local *corner* indices, outward for solids.
    faces: tuple[tuple[int, ...], ...] = ()
    edges: tuple[tuple[int, int], ...] = ()

    @property
    def linear(self) -> ElementType:
        return BY_FAMILY_ORDER[(self.family, 1)]


_TET_FACES = ((0, 2, 1), (0, 1, 3), (1, 2, 3), (2, 0, 3))
_TET_EDGES = ((0, 1), (1, 2), (2, 0), (0, 3), (1, 3), (2, 3))
_HEX_FACES = ((0, 3, 2, 1), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7))
_HEX_EDGES = ((0, 1), (1, 2), (2, 3), (3, 0), (4, 5), (5, 6), (6, 7), (7, 4),
              (0, 4), (1, 5), (2, 6), (3, 7))
_WEDGE_FACES = ((0, 1, 2), (3, 5, 4), (0, 3, 4, 1), (1, 4, 5, 2), (2, 5, 3, 0))
_WEDGE_EDGES = ((0, 1), (1, 2), (2, 0), (3, 4), (4, 5), (5, 3), (0, 3), (1, 4), (2, 5))
_PYR_FACES = ((0, 3, 2, 1), (0, 1, 4), (1, 2, 4), (2, 3, 4), (3, 0, 4))
_PYR_EDGES = ((0, 1), (1, 2), (2, 3), (3, 0), (0, 4), (1, 4), (2, 4), (3, 4))
_TRI_EDGES = ((0, 1), (1, 2), (2, 0))
_QUAD_EDGES = ((0, 1), (1, 2), (2, 3), (3, 0))

TYPES: dict[str, ElementType] = {
    t.name: t
    for t in [
        ElementType("point1", 0, 1, 1, 1, 1, "point"),
        ElementType("line2", 1, 2, 1, 2, 3, "line", edges=((0, 1),)),
        ElementType("line3", 1, 3, 2, 2, 21, "line", edges=((0, 1),)),
        ElementType("tri3", 2, 3, 1, 3, 5, "tri", edges=_TRI_EDGES),
        ElementType("tri6", 2, 6, 2, 3, 22, "tri", edges=_TRI_EDGES),
        ElementType("quad4", 2, 4, 1, 4, 9, "quad", edges=_QUAD_EDGES),
        ElementType("quad8", 2, 8, 2, 4, 23, "quad", edges=_QUAD_EDGES),
        ElementType("quad9", 2, 9, 2, 4, 28, "quad", edges=_QUAD_EDGES),
        ElementType("tet4", 3, 4, 1, 4, 10, "tet", _TET_FACES, _TET_EDGES),
        ElementType("tet10", 3, 10, 2, 4, 24, "tet", _TET_FACES, _TET_EDGES),
        ElementType("hex8", 3, 8, 1, 8, 12, "hex", _HEX_FACES, _HEX_EDGES),
        ElementType("hex20", 3, 20, 2, 8, 25, "hex", _HEX_FACES, _HEX_EDGES),
        ElementType("hex27", 3, 27, 2, 8, 29, "hex", _HEX_FACES, _HEX_EDGES),
        ElementType("wedge6", 3, 6, 1, 6, 13, "wedge", _WEDGE_FACES, _WEDGE_EDGES),
        ElementType("wedge15", 3, 15, 2, 6, 26, "wedge", _WEDGE_FACES, _WEDGE_EDGES),
        ElementType("pyramid5", 3, 5, 1, 5, 14, "pyramid", _PYR_FACES, _PYR_EDGES),
        ElementType("pyramid13", 3, 13, 2, 5, 27, "pyramid", _PYR_FACES, _PYR_EDGES),
    ]
}

BY_FAMILY_ORDER = {(t.family, t.order): t for t in TYPES.values() if t.name not in ("quad9", "hex27")}
BY_VTK = {t.vtk_id: t for t in TYPES.values()}


def get(name: str | ElementType) -> ElementType:
    if isinstance(name, ElementType):
        return name
    try:
        return TYPES[name]
    except KeyError:
        raise KeyError(f"unknown element type {name!r}; known: {sorted(TYPES)}") from None
