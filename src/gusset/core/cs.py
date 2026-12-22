"""Coordinate systems (rectangular, cylindrical, spherical), Nastran-style parent chains.

Local coordinates:
- ``rect``: (x, y, z)
- ``cyl``:  (r, theta[deg], z)
- ``sph``:  (r, theta[deg] from local z, phi[deg] in local xy from x)  — Nastran CORD2S convention

``axes`` rows are the local x, y, z unit vectors expressed in the *parent* frame.

Two ways to place a system relative to a parent:
- the constructor takes ``origin``/``axes`` in the parent's **Cartesian** frame;
- :meth:`CoordinateSystem.from_points` takes A/B/C in the parent's **own** coordinates
  (r, theta, z for a cylindrical parent), exactly like Nastran CORD2x with RID.
"""

from __future__ import annotations

from collections.abc import Iterator

import numpy as np

KINDS = ("rect", "cyl", "sph")


def _unit(v) -> np.ndarray:
    v = np.asarray(v, dtype=float)
    n = np.linalg.norm(v)
    if n == 0:
        raise ValueError("zero-length direction")
    return v / n


class CoordinateSystem:
    def __init__(
        self,
        origin=(0.0, 0.0, 0.0),
        axes=None,
        kind: str = "rect",
        parent: CoordinateSystem | None = None,
        name: str | None = None,
        id: int | None = None,  # noqa: A002
    ):
        if kind not in KINDS:
            raise ValueError(f"kind must be one of {KINDS}")
        self.origin = np.asarray(origin, dtype=float).reshape(3)
        axes = np.eye(3) if axes is None else np.asarray(axes, dtype=float).reshape(3, 3)
        # Re-orthonormalise (Gram-Schmidt on z then x) to absorb input noise.
        z = _unit(axes[2])
        x = axes[0] - np.dot(axes[0], z) * z
        x = _unit(x)
        y = np.cross(z, x)
        self.axes = np.vstack([x, y, z])
        self.kind = kind
        self.parent = parent
        self.name = name
        self.id = id

    # ---- construction -------------------------------------------------------------
    @classmethod
    def from_points(cls, a, b, c, kind="rect", parent=None, **kw) -> CoordinateSystem:
        """Nastran CORD2x convention: A = origin, B on +z axis, C in the xz-plane (x side).

        With a ``parent``, A/B/C are given in the parent's own coordinates (its kind), exactly
        as Nastran's RID field works.
        """
        a, b, c = (np.asarray(p, dtype=float) for p in (a, b, c))
        if parent is not None:
            a, b, c = (parent.to_global(p) for p in (a, b, c))
        z = _unit(b - a)
        x = c - a
        x = x - np.dot(x, z) * z
        if np.linalg.norm(x) < 1e-12 * max(1.0, np.linalg.norm(c - a)):
            raise ValueError("point C is on the z axis")
        x = _unit(x)
        axes_g = np.vstack([x, np.cross(z, x), z])
        if parent is None:
            return cls(a, axes_g, kind, None, **kw)
        # Store origin/axes in the parent's Cartesian frame (constructor convention).
        origin_p = parent._global_to_cart(a[None, :])[0]
        axes_p = axes_g @ parent.global_axes.T
        return cls(origin_p, axes_p, kind, parent, **kw)

    @classmethod
    def from_axes(cls, origin, z, x, kind="rect", parent=None, **kw) -> CoordinateSystem:
        z = _unit(z)
        x = np.asarray(x, dtype=float)
        x = _unit(x - np.dot(x, z) * z)
        return cls(origin, [x, np.cross(z, x), z], kind, parent, **kw)

    # ---- global placement ---------------------------------------------------------
    @property
    def global_axes(self) -> np.ndarray:
        if self.parent is None:
            return self.axes
        return self.axes @ self.parent.global_axes

    @property
    def global_origin(self) -> np.ndarray:
        if self.parent is None:
            return self.origin
        return self.parent._cart_to_global(self.origin[None, :])[0]

    def _cart_to_global(self, p_cart_local: np.ndarray) -> np.ndarray:
        return self.global_origin + p_cart_local @ self.global_axes

    def _global_to_cart(self, p_global: np.ndarray) -> np.ndarray:
        return (p_global - self.global_origin) @ self.global_axes.T

    # ---- points -------------------------------------------------------------------
    def to_global(self, local) -> np.ndarray:
        """Local coordinates (in this system's kind) -> global Cartesian points."""
        p = np.atleast_2d(np.asarray(local, dtype=float))
        cart = self._curvilinear_to_cart(p)
        out = self._cart_to_global(cart)
        return out[0] if np.ndim(local) == 1 else out

    def from_global(self, points) -> np.ndarray:
        """Global Cartesian points -> local coordinates of this system's kind."""
        p = np.atleast_2d(np.asarray(points, dtype=float))
        cart = self._global_to_cart(p)
        out = self._cart_to_curvilinear(cart)
        return out[0] if np.ndim(points) == 1 else out

    def _curvilinear_to_cart(self, p):
        if self.kind == "rect":
            return p.copy()
        if self.kind == "cyl":
            r, th, z = p[:, 0], np.radians(p[:, 1]), p[:, 2]
            return np.column_stack([r * np.cos(th), r * np.sin(th), z])
        r, th, ph = p[:, 0], np.radians(p[:, 1]), np.radians(p[:, 2])
        return np.column_stack(
            [r * np.sin(th) * np.cos(ph), r * np.sin(th) * np.sin(ph), r * np.cos(th)]
        )

    def _cart_to_curvilinear(self, c):
        if self.kind == "rect":
            return c
        x, y, z = c[:, 0], c[:, 1], c[:, 2]
        if self.kind == "cyl":
            return np.column_stack([np.hypot(x, y), np.degrees(np.arctan2(y, x)), z])
        r = np.sqrt(x * x + y * y + z * z)
        with np.errstate(invalid="ignore", divide="ignore"):
            th = np.where(r > 0, np.degrees(np.arccos(np.clip(z / np.where(r > 0, r, 1), -1, 1))), 0)
        return np.column_stack([r, th, np.degrees(np.arctan2(y, x))])

    # ---- vectors ------------------------------------------------------------------
    def basis_at(self, points_global) -> np.ndarray:
        """Local orthonormal basis (rows e1, e2, e3, global components) at each point: (n,3,3).

        Rectangular: constant. Cylindrical: (e_r, e_theta, e_z). Spherical: (e_r, e_theta, e_phi).
        On the axis, where e_r is undefined, the local x direction is used (Nastran behaviour).
        """
        p = np.atleast_2d(np.asarray(points_global, dtype=float))
        n = len(p)
        A = self.global_axes
        if self.kind == "rect":
            return np.broadcast_to(A, (n, 3, 3)).copy()
        loc = self._cart_to_curvilinear(self._global_to_cart(p))
        if self.kind == "cyl":
            th = np.radians(loc[:, 1])
            e_r = np.column_stack([np.cos(th), np.sin(th), np.zeros(n)])
            e_t = np.column_stack([-np.sin(th), np.cos(th), np.zeros(n)])
            e_z = np.tile([0.0, 0.0, 1.0], (n, 1))
            B = np.stack([e_r, e_t, e_z], axis=1)
        else:
            th, ph = np.radians(loc[:, 1]), np.radians(loc[:, 2])
            e_r = np.column_stack(
                [np.sin(th) * np.cos(ph), np.sin(th) * np.sin(ph), np.cos(th)]
            )
            e_t = np.column_stack(
                [np.cos(th) * np.cos(ph), np.cos(th) * np.sin(ph), -np.sin(th)]
            )
            e_p = np.column_stack([-np.sin(ph), np.cos(ph), np.zeros(n)])
            B = np.stack([e_r, e_t, e_p], axis=1)
        return B @ A  # local-cart basis -> global components

    def vectors_to_global(self, vectors_local, at_points_global) -> np.ndarray:
        v = np.atleast_2d(np.asarray(vectors_local, dtype=float))
        B = self.basis_at(at_points_global)
        return np.einsum("ni,nij->nj", v, B)

    def vectors_from_global(self, vectors_global, at_points_global) -> np.ndarray:
        v = np.atleast_2d(np.asarray(vectors_global, dtype=float))
        B = self.basis_at(at_points_global)
        return np.einsum("nij,nj->ni", B, v)

    def tensors_from_global(self, tensors_global, at_points_global) -> np.ndarray:
        """Rotate symmetric 3x3 tensors (n,3,3) into the local basis: T' = B T B^T."""
        T = np.asarray(tensors_global, dtype=float).reshape(-1, 3, 3)
        B = self.basis_at(at_points_global)
        return np.einsum("nij,njk,nlk->nil", B, T, B)

    def __repr__(self) -> str:
        tag = f" {self.name!r}" if self.name else ""
        return f"<CoordinateSystem{tag} id={self.id} kind={self.kind} origin={self.origin.tolist()}>"


class CSRegistry:
    """Coordinate systems of a model keyed by integer id; id 0 is the global rectangular system."""

    def __init__(self):
        self._cs: dict[int, CoordinateSystem] = {0: CoordinateSystem(name="global", id=0)}

    def add(self, cs: CoordinateSystem, id: int | None = None) -> CoordinateSystem:  # noqa: A002
        cid = id if id is not None else (cs.id if cs.id is not None else max(self._cs) + 1)
        if cid in self._cs and self._cs[cid] is not cs:
            raise KeyError(f"coordinate system id {cid} already defined")
        if cid == 0:
            raise KeyError("id 0 is reserved for the global system")
        cs.id = cid
        self._cs[cid] = cs
        return cs

    def __getitem__(self, key: int | str) -> CoordinateSystem:
        if isinstance(key, str):
            for cs in self._cs.values():
                if cs.name == key:
                    return cs
            raise KeyError(key)
        return self._cs[key]

    def __contains__(self, key) -> bool:
        try:
            self[key]
            return True
        except KeyError:
            return False

    def __iter__(self) -> Iterator[CoordinateSystem]:
        return iter(self._cs.values())

    def __len__(self) -> int:
        return len(self._cs)


GLOBAL = CoordinateSystem(name="global", id=0)
