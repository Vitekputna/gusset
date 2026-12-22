"""Typed entity sets with set algebra.

An :class:`EntitySet` is an immutable, sorted, de-duplicated array of integer IDs of one
*kind* (``node``, ``element``, ``vertex``, ``edge``, ``face``, ``solid``). Geometry selections
(:mod:`gusset.core.select`) subclass it and add query methods plus a re-playable *recipe*.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from typing import Any

import numpy as np

KINDS = ("node", "element", "vertex", "edge", "face", "solid")
GEOMETRY_KINDS = ("vertex", "edge", "face", "solid")
MESH_KINDS = ("node", "element")


class SetKindError(TypeError):
    pass


def _as_ids(ids: Any) -> np.ndarray:
    if isinstance(ids, EntitySet):
        return ids.ids
    if isinstance(ids, (int, np.integer)):
        return np.array([int(ids)], dtype=np.int64)
    arr = np.asarray(list(ids) if not isinstance(ids, np.ndarray) else ids)
    if arr.size == 0:
        return np.empty(0, dtype=np.int64)
    if not np.issubdtype(arr.dtype, np.integer):
        if np.issubdtype(arr.dtype, np.floating) and np.all(arr == np.round(arr)):
            arr = arr.astype(np.int64)
        else:
            raise TypeError(f"entity ids must be integers, got dtype {arr.dtype}")
    return np.unique(arr.astype(np.int64).ravel())


class EntitySet:
    """Sorted unique IDs of a single entity kind. Supports ``| & - ^`` and comparisons."""

    __slots__ = ("kind", "_ids", "owner", "recipe", "name")

    def __init__(self, kind: str, ids: Iterable[int] | np.ndarray = (), owner: Any = None,
                 recipe: Any = None, name: str | None = None):
        if kind not in KINDS:
            raise SetKindError(f"unknown kind {kind!r}; expected one of {KINDS}")
        self.kind = kind
        self._ids = _as_ids(ids)
        self._ids.setflags(write=False)
        self.owner = owner
        self.recipe = recipe
        self.name = name

    # ---- basic protocol -----------------------------------------------------------
    @property
    def ids(self) -> np.ndarray:
        return self._ids

    def __len__(self) -> int:
        return int(self._ids.size)

    def __iter__(self) -> Iterator[int]:
        return (int(i) for i in self._ids)

    def __contains__(self, item) -> bool:
        i = int(item)
        k = np.searchsorted(self._ids, i)
        return bool(k < self._ids.size and self._ids[k] == i)

    def __bool__(self) -> bool:
        return self._ids.size > 0

    def __eq__(self, other) -> bool:
        if not isinstance(other, EntitySet):
            return NotImplemented
        if self.owner is not None and other.owner is not None and self.owner is not other.owner:
            return False
        return self.kind == other.kind and np.array_equal(self._ids, other._ids)

    def __hash__(self) -> int:
        return hash((self.kind, self._ids.tobytes(), id(self.owner)))

    def tolist(self) -> list[int]:
        return [int(i) for i in self._ids]

    def first(self) -> int:
        if not len(self):
            raise IndexError("empty set")
        return int(self._ids[0])

    def one(self) -> int:
        """The single ID of a one-element set (raises otherwise) — handy in scripts."""
        if len(self) != 1:
            raise ValueError(f"expected exactly one {self.kind}, got {len(self)}: {self.tolist()[:10]}")
        return int(self._ids[0])

    # ---- algebra ------------------------------------------------------------------
    def _new(self, ids: np.ndarray, op: str | None = None, other: EntitySet | None = None):
        recipe = None
        if op is not None and self.recipe is not None and (other is None or other.recipe is not None):
            recipe = (op, self.recipe, None if other is None else other.recipe)
        out = self.__class__.__new__(self.__class__)
        EntitySet.__init__(out, self.kind, ids, self.owner, recipe)
        out._copy_extra(self)
        return out

    def _copy_extra(self, src: EntitySet) -> None:
        """Hook for subclasses carrying extra state."""

    def _check(self, other) -> EntitySet:
        if not isinstance(other, EntitySet):
            other = EntitySet(self.kind, other, owner=self.owner)
        if other.kind != self.kind:
            raise SetKindError(f"cannot combine {self.kind} set with {other.kind} set")
        if self.owner is not None and other.owner is not None and self.owner is not other.owner:
            raise SetKindError("cannot combine sets from different owners (geometries / meshes)")
        return other

    def __or__(self, other):
        o = self._check(other)
        return self._new(np.union1d(self._ids, o._ids), "or", o)

    def __and__(self, other):
        o = self._check(other)
        return self._new(np.intersect1d(self._ids, o._ids, assume_unique=True), "and", o)

    def __sub__(self, other):
        o = self._check(other)
        return self._new(np.setdiff1d(self._ids, o._ids, assume_unique=True), "sub", o)

    def __xor__(self, other):
        o = self._check(other)
        return self._new(np.setxor1d(self._ids, o._ids, assume_unique=True), "xor", o)

    __ror__ = __or__
    __rand__ = __and__
    __add__ = __or__  # (a + b reads as "these and those": the union, as | does)
    __radd__ = __or__

    def issubset(self, other) -> bool:
        o = self._check(other)
        return bool(np.isin(self._ids, o._ids, assume_unique=True).all())

    def issuperset(self, other) -> bool:
        return self._check(other).issubset(self)

    def isdisjoint(self, other) -> bool:
        o = self._check(other)
        return np.intersect1d(self._ids, o._ids, assume_unique=True).size == 0

    __le__ = issubset
    __ge__ = issuperset

    def __lt__(self, other) -> bool:
        return self.issubset(other) and len(self) < len(self._check(other))

    def __gt__(self, other) -> bool:
        return self.issuperset(other) and len(self) > len(self._check(other))

    # ---- display ------------------------------------------------------------------
    def __repr__(self) -> str:
        shown = ", ".join(str(i) for i in self._ids[:8])
        more = ", ..." if len(self) > 8 else ""
        tag = f" {self.name!r}" if self.name else ""
        return f"<{type(self).__name__}{tag} {self.kind} n={len(self)} [{shown}{more}]>"

    def compact(self) -> str:
        """Range-compressed text, e.g. ``1-4,7,9-12`` (Nastran THRU style)."""
        if not len(self):
            return ""
        ids = self._ids
        breaks = np.flatnonzero(np.diff(ids) != 1)
        starts = np.r_[ids[0], ids[breaks + 1]]
        ends = np.r_[ids[breaks], ids[-1]]
        return ",".join(f"{s}" if s == e else f"{s}-{e}" for s, e in zip(starts, ends, strict=True))


def empty(kind: str, owner=None) -> EntitySet:
    return EntitySet(kind, (), owner=owner)
