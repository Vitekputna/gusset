"""Mesh engine protocol and registry.

The core never imports a concrete mesher. Engines register through the
``gusset.mesh_engines`` entry-point group (e.g. the GPL ``gusset-gmsh`` plugin) or at runtime
with :func:`register_engine`.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from importlib.metadata import entry_points
from typing import TYPE_CHECKING, Any, Protocol, runtime_checkable

if TYPE_CHECKING:
    from ..geometry.shape import Geometry
    from ..sets import EntitySet
    from .mesh import Mesh


@dataclass
class LocalSize:
    target: EntitySet  # face / edge / vertex / solid selection
    size: float


@dataclass
class MeshSpec:
    """Engine-neutral meshing request.

    ``size`` is the global target element size (model length units).
    ``dim``: 2 = surface mesh only, 3 = volume mesh.
    ``element``: ``"tri"``/``"quad"`` for surfaces, ``"tet"``/``"hex"`` for volumes
    (quad/hex are best-effort recombination).
    ``options`` is a raw passthrough to the engine (e.g. gmsh option names).
    """

    size: float | None = None
    size_min: float | None = None
    size_max: float | None = None
    order: int = 1
    dim: int = 3
    element: str = "tet"
    local: list[LocalSize] = field(default_factory=list)
    curvature_points: int | None = None  # elements per 2*pi of curvature
    optimize: bool = True
    seed: int = 0
    options: dict[str, Any] = field(default_factory=dict)
    # virtual topology: groups of faces (or edges) meshed as one, so small faces / short edges do
    # not force tiny elements; the B-rep is unchanged and elements keep their original faces
    merge: list = field(default_factory=list)

    def validate(self) -> None:
        if self.order not in (1, 2):
            raise ValueError("order must be 1 or 2")
        if self.dim not in (1, 2, 3):
            raise ValueError("dim must be 1, 2 or 3")
        for name in ("size", "size_min", "size_max"):
            v = getattr(self, name)
            if v is not None and not v > 0:
                raise ValueError(f"{name} must be > 0")
        if self.element not in ("tri", "quad", "tet", "hex"):
            raise ValueError("element must be tri, quad, tet or hex")
        if self.dim == 3 and self.element not in ("tet", "hex"):
            raise ValueError(f"dim=3 needs element='tet' or 'hex', got {self.element!r}")
        if self.dim == 2 and self.element not in ("tri", "quad"):
            raise ValueError(f"dim=2 needs element='tri' or 'quad', got {self.element!r}")
        if self.size_min and self.size and self.size_min > self.size:
            raise ValueError("size_min exceeds size")


@runtime_checkable
class MeshEngine(Protocol):
    name: str

    def mesh(self, geometry: Geometry, spec: MeshSpec) -> Mesh: ...


_REGISTRY: dict[str, Any] = {}


def register_engine(name: str, factory) -> None:
    _REGISTRY[name] = factory


def available_engines() -> list[str]:
    names = set(_REGISTRY)
    names.update(ep.name for ep in entry_points(group="gusset.mesh_engines"))
    return sorted(names)


def get_engine(name: str = "gmsh") -> MeshEngine:
    if name in _REGISTRY:
        return _REGISTRY[name]()
    for ep in entry_points(group="gusset.mesh_engines"):
        if ep.name == name:
            return ep.load()()
    raise LookupError(
        f"mesh engine {name!r} not available (installed: {available_engines()}). "
        "For gmsh install the GPL plugin: pip install gusset-gmsh"
    )
