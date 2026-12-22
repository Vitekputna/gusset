"""Thin compatibility layer over OCP so the rest of gusset doesn't care about OCCT 7.x vs 8.x.

OCCT 8 / OCP 8 moved the ``TopTools_IndexedMapOfShape`` style typedefs into ``OCP.collections``.
"""

from __future__ import annotations

from OCP.TopAbs import (
    TopAbs_EDGE,
    TopAbs_FACE,
    TopAbs_REVERSED,
    TopAbs_SHELL,
    TopAbs_SOLID,
    TopAbs_VERTEX,
)
from OCP.TopExp import TopExp

try:  # OCP >= 8
    from OCP.collections import (
        IndexedDataMap_TopoDS_Shape_List_TopoDS_Shape_TopTools_ShapeMapHasher as _IDMap,
    )
    from OCP.collections import (
        IndexedMap_TopoDS_Shape_TopTools_ShapeMapHasher as _IMap,
    )
except ImportError:  # OCP 7.x
    from OCP.TopTools import (  # type: ignore[no-redef]
        TopTools_IndexedDataMapOfShapeListOfShape as _IDMap,
    )
    from OCP.TopTools import TopTools_IndexedMapOfShape as _IMap  # type: ignore[no-redef]

from OCP.TopoDS import TopoDS as _TopoDS


def _downcast(name: str):
    return getattr(_TopoDS, f"{name}_s", None) or getattr(_TopoDS, name)


to_face = _downcast("Face")
to_edge = _downcast("Edge")
to_vertex = _downcast("Vertex")
to_solid = _downcast("Solid")
to_shell = _downcast("Shell")
to_wire = _downcast("Wire")
to_compound = _downcast("Compound")

KIND_TO_TOPABS = {
    "solid": TopAbs_SOLID,
    "shell": TopAbs_SHELL,
    "face": TopAbs_FACE,
    "edge": TopAbs_EDGE,
    "vertex": TopAbs_VERTEX,
}


def indexed_map(shape, kind: str):
    """Return an OCC indexed map (1-based) of all sub-shapes of ``kind``."""
    m = _IMap()
    TopExp.MapShapes_s(shape, KIND_TO_TOPABS[kind], m)
    return m


def ancestor_map(shape, kind: str, ancestor_kind: str):
    """Map sub-shapes of ``kind`` to the list of their ancestors of ``ancestor_kind``."""
    m = _IDMap()
    TopExp.MapShapesAndAncestors_s(
        shape, KIND_TO_TOPABS[kind], KIND_TO_TOPABS[ancestor_kind], m
    )
    return m


def iter_list(lst):
    """Iterate an OCC TopTools_ListOfShape / List_TopoDS_Shape. Empty lists short-circuit:
    iterating an empty OCP list from Python costs ~0.3 ms (exception path)."""
    size = getattr(lst, "Size", None)
    if size is None:  # already a Python sequence (history adapters)
        return iter(lst)
    return iter(list(lst)) if size() else iter(())


DOWNCAST = {"face": to_face, "edge": to_edge, "vertex": to_vertex, "solid": to_solid,
            "shell": to_shell, "wire": to_wire}

__all__ = [
    "DOWNCAST",
    "KIND_TO_TOPABS",
    "to_compound",
    "to_edge",
    "to_face",
    "to_shell",
    "to_solid",
    "to_vertex",
    "to_wire",
    "TopAbs_REVERSED",
    "ancestor_map",
    "indexed_map",
    "iter_list",
]
