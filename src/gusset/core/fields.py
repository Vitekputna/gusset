"""``Field``: the one container every solver result and every spatial input goes through.

A field is a table of values attached to entities:

- ``node``          — one row per node id
- ``element``       — one row per element id (centroid / constant value)
- ``element_node``  — one row per (element id, node id) pair (unaveraged corner values)
- ``face``          — one row per *geometry* face id
- ``point``         — one row per free point (``points`` holds coordinates); used for mapping

Metadata carried for later mapping (P7): ``intensive``/``extensive``, units, coordinate system.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any

import numpy as np

from .sets import EntitySet


class StaleResultError(ValueError):
    """Results or a field of one mesh used with another: ids match, places do not."""


def require_mesh(f, mesh, what: str) -> None:
    """Refuse a result field that was computed on another mesh (``meta["mesh"]``, set by the solver
    runs). Fields without the stamp (made by hand, mapped) are taken as given."""
    stamp = f.meta.get("mesh") if f is not None else None
    if stamp is not None and mesh is not None and stamp != mesh.digest():
        raise StaleResultError(f"{what}: {f.name!r} was computed on another mesh - the model has been re-meshed (or "
                               "its geometry changed) since, and the same node ids are other places now. Evaluate "
                               "results before re-meshing, or run again")


class Location(StrEnum):
    NODE = "node"
    ELEMENT = "element"
    ELEMENT_NODE = "element_node"
    FACE = "face"
    POINT = "point"


STANDARD_COMPONENTS: dict[str, tuple[str, ...]] = {
    "scalar": ("value",),
    "vector": ("x", "y", "z"),
    "displacement": ("tx", "ty", "tz", "rx", "ry", "rz"),
    "stress": ("xx", "yy", "zz", "xy", "yz", "zx"),
}


@dataclass
class Field:
    name: str
    location: Location | str
    ids: np.ndarray
    values: np.ndarray
    components: tuple[str, ...] = ("value",)
    quantity: str | None = None  # e.g. "displacement", "stress", "pressure", "temperature"
    unit: str | None = None  # unit of the values (model units unless stated)
    cs: int = 0  # coordinate system id the vector/tensor components refer to
    extensive: bool = False  # True for totals (force on node), False for densities (pressure)
    points: np.ndarray | None = None  # (n,3) for location=point
    meta: dict[str, Any] = field(default_factory=dict)  # subcase, mode, freq, time, ...

    def __post_init__(self):
        self.location = Location(self.location)
        ids = np.asarray(self.ids, dtype=np.int64)
        vals = np.asarray(self.values, dtype=float)
        if vals.ndim == 1:
            vals = vals[:, None]
        if self.location is Location.ELEMENT_NODE:
            if ids.ndim != 2 or ids.shape[1] != 2:
                raise ValueError("element_node fields need ids of shape (n, 2) = (element, node)")
        elif self.location is Location.POINT:
            if self.points is None:
                raise ValueError("point fields need `points`")
            self.points = np.asarray(self.points, dtype=float).reshape(-1, 3)
            if ids.size == 0:
                ids = np.arange(1, len(self.points) + 1, dtype=np.int64)
        elif ids.ndim != 1:
            raise ValueError("ids must be 1-D")
        if ids.ndim == 1 and len(np.unique(ids)) != len(ids):
            raise ValueError(f"field {self.name!r} has duplicate ids")
        if ids.ndim == 2 and len(np.unique(ids, axis=0)) != len(ids):
            raise ValueError(f"field {self.name!r} has duplicate (element, node) rows")
        if len(ids) != len(vals):
            raise ValueError(f"{len(ids)} ids but {len(vals)} value rows")
        self.components = tuple(self.components)
        if vals.shape[1] != len(self.components):
            raise ValueError(f"values have {vals.shape[1]} columns but {len(self.components)} components")
        self.ids, self.values = ids, vals
        self._lookup = None

    # ---- access -------------------------------------------------------------------
    def __len__(self) -> int:
        return len(self.ids)

    @property
    def ncomp(self) -> int:
        return self.values.shape[1]

    def __getitem__(self, component: str | int) -> np.ndarray:
        if isinstance(component, str):
            try:
                component = self.components.index(component)
            except ValueError:
                raise KeyError(f"no component {component!r}; have {self.components}") from None
        return self.values[:, component]

    def _index(self, ids) -> np.ndarray:
        if self.location is Location.ELEMENT_NODE:
            raise TypeError("element_node fields are indexed by (element, node) pairs; "
                            "filter field.ids / field.values directly")
        q = ids.ids if isinstance(ids, EntitySet) else np.asarray(ids, dtype=np.int64).ravel()
        if self._lookup is None:
            order = np.argsort(self.ids, kind="stable")
            self._lookup = (self.ids[order], order)
        sorted_ids, order = self._lookup
        pos = np.searchsorted(sorted_ids, q)
        pos = np.clip(pos, 0, len(sorted_ids) - 1)
        ok = sorted_ids[pos] == q if len(sorted_ids) else np.zeros(len(q), bool)
        if not np.all(ok):
            missing = q[~ok][:10].tolist()
            raise KeyError(f"field {self.name!r} has no rows for ids {missing}")
        return order[pos]

    def at(self, ids) -> np.ndarray:
        """Value rows for the given ids, in the order given."""
        return self.values[self._index(ids)]

    def subset(self, ids) -> Field:
        idx = self._index(ids)
        return self._replace(ids=self.ids[idx], values=self.values[idx],
                             points=None if self.points is None else self.points[idx])

    def component(self, name: str) -> Field:
        return self._replace(values=self[name][:, None], components=(name,))

    def magnitude(self, components: tuple[str, ...] | None = None) -> Field:
        comps = components or self.components[: min(3, self.ncomp)]
        cols = [self.components.index(c) for c in comps]
        mag = np.linalg.norm(self.values[:, cols], axis=1)
        return self._replace(name=f"|{self.name}|", values=mag[:, None], components=("magnitude",))

    def max(self, component: str | int = 0) -> tuple[Any, float]:
        """(id, value) of the maximum of a component."""
        col = self[component]
        k = int(np.argmax(col))
        return self._id_at(k), float(col[k])

    def min(self, component: str | int = 0) -> tuple[Any, float]:
        col = self[component]
        k = int(np.argmin(col))
        return self._id_at(k), float(col[k])

    def _id_at(self, k: int):
        row = self.ids[k]
        return tuple(int(x) for x in row) if np.ndim(row) else int(row)

    def _replace(self, **changes) -> Field:
        d = dict(name=self.name, location=self.location, ids=self.ids, values=self.values,
                 components=self.components, quantity=self.quantity, unit=self.unit, cs=self.cs,
                 extensive=self.extensive, points=self.points, meta=dict(self.meta))
        d.update(changes)
        return Field(**d)

    def total(self) -> np.ndarray:
        """Column sums — only meaningful for extensive fields (e.g. nodal forces)."""
        if not self.extensive:
            raise ValueError(f"field {self.name!r} is intensive; integrate it instead of summing")
        return self.values.sum(axis=0)

    def __repr__(self) -> str:
        unit = f" [{self.unit}]" if self.unit else ""
        return (f"<Field {self.name!r} {self.location.value} n={len(self)} "
                f"components={self.components}{unit}>")
