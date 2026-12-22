"""Query selections on geometry.

A :class:`Selection` is an :class:`~gusset.core.sets.EntitySet` of geometry entities that
knows its geometry and carries a *recipe* — a JSON-able description of the query that made
it. Recipes are replayed on a new geometry revision (:func:`replay`) and rendered back to
script code (:meth:`Selection.to_code`) for the pick-to-code viewer.

>>> holes = geo.faces.where(type="cylinder", radius=3.3)              # doctest: +SKIP
>>> wall = geo.face_at((0, 0, 40)).grow("tangent")                    # doctest: +SKIP
>>> pattern = geo.face_at((25, 12, 3)).similar()                      # doctest: +SKIP
"""

from __future__ import annotations

from collections import deque
from collections.abc import Callable, Sequence
from typing import Any

import numpy as np

from .sets import EntitySet

DEFAULT_TANGENT_ANGLE = 2.0  # degrees: edges flatter than this count as tangent/smooth
DEFAULT_FEATURE_ANGLE = 30.0


class SelectionError(ValueError):
    pass


def _vec(v) -> np.ndarray:
    a = np.asarray(v, dtype=float).reshape(3)
    n = np.linalg.norm(a)
    if n == 0:
        raise SelectionError("zero-length direction")
    return a / n


def _match(values: np.ndarray, spec, tol: float) -> np.ndarray:
    """values == spec (within tol) or lo <= values <= hi for a (lo, hi) spec."""
    if isinstance(spec, (tuple, list)) and len(spec) == 2:
        lo, hi = spec
        lo = -np.inf if lo is None else lo
        hi = np.inf if hi is None else hi
        return (values >= lo - tol) & (values <= hi + tol)
    return np.abs(values - float(spec)) <= tol


def _match_rel(values: np.ndarray, spec, abs_tol: float) -> np.ndarray:
    """Like _match but with a 1e-6 relative floor (areas, volumes)."""
    if isinstance(spec, (tuple, list)) and len(spec) == 2:
        return _match(values, spec, abs_tol)
    return np.abs(values - float(spec)) <= max(1e-6 * abs(float(spec)), abs_tol)


_VALID_TYPES = {
    "face": {"plane", "cylinder", "cone", "sphere", "torus", "bezier", "bspline", "revolution",
             "extrusion", "offset", "other"},
    "edge": {"line", "circle", "ellipse", "hyperbola", "parabola", "bezier", "bspline", "offset",
             "other", "degenerated"},
    "vertex": {"vertex"},
    "solid": {"solid"},
}


def _angle_deg(a: np.ndarray, b: np.ndarray, signed: bool = True) -> np.ndarray:
    d = np.einsum("ij,j->i", a, b)
    if not signed:
        d = np.abs(d)
    return np.degrees(np.arccos(np.clip(d, -1.0, 1.0)))


class Selection(EntitySet):
    """Geometry entities of one kind + the query that produced them."""

    __slots__ = ()

    def __init__(self, geometry, kind: str, ids=(), recipe: Any = None, name: str | None = None):
        super().__init__(kind, ids, owner=geometry, recipe=recipe, name=name)

    @property
    def geometry(self):
        return self.owner

    def _sel(self, kind: str, ids, recipe) -> Selection:
        return Selection(self.owner, kind, ids, recipe)

    # ---- filters ------------------------------------------------------------------
    def where(self, predicate: Callable | None = None, *, type: str | Sequence[str] | None = None,  # noqa: A002
              radius=None, minor_radius=None, half_angle=None, area=None, length=None,
              volume=None, normal=None, axis=None, axis_through=None, center=None,
              in_box=None, in_sphere=None, on_plane=None, x=None, y=None, z=None,
              shared: bool | None = None, tol: float | None = None,
              angle_tol: float = 1.0) -> Selection:
        """Keep entities matching *all* given criteria.

        Tolerances: ``tol`` is an absolute length (default 1e-6 x geometry size) used as is
        for radii, lengths and positions; areas/volumes match within
        ``max(1e-6 relative, tol**2 / tol**3)``. ``(lo, hi)`` tuples are inclusive ranges
        (``None`` = open) — use them for loose matches. Directions match within ``angle_tol``
        degrees: ``normal`` is the oriented outward normal of *planar* faces (curved faces never
        match), ``axis`` is the sign-insensitive axis of cylinders/cones/tori, circles and lines.
        ``center`` is the exact centre of spheres/tori and circle edges.
        ``shared=True`` keeps faces bounding two or more solids (glued interfaces).

        - ``x``/``y``/``z``: entity bounding box within the value (``z=0``: lies in z=0)
          or range.
        - ``in_box=(xmin, ymin, zmin, xmax, ymax, zmax)``: bounding box fully inside.
        - ``in_sphere=((cx, cy, cz), r)``: bounding box fully inside the sphere.
        - ``on_plane=((px, py, pz), (nx, ny, nz))``: planar faces / straight edges / vertices
          lying in the plane.
        - ``axis_through=(x, y, z)``: cylinders/cones/tori/circles whose axis passes through it.
        - ``predicate``: callable ``f(geometry, id) -> bool`` (makes the recipe non-replayable).
        """
        g = self.owner
        L = float(tol) if tol is not None else 1e-6 * max(g.size, 1e-12)
        ids = self.ids
        keep = np.ones(len(ids), bool)
        k = self.kind
        idx = ids - 1
        if k == "face":
            T = g.face_table
            types, bbox = T.type[idx], T.bbox[idx]
        elif k == "edge":
            T = g.edge_table
            types, bbox = T.type[idx], T.bbox[idx]
        elif k == "vertex":
            T = None
            xyz = g.vertex_xyz[idx]
            types, bbox = np.full(len(ids), "vertex", object), np.hstack([xyz, xyz])
        else:  # solid
            T = None
            types = np.full(len(ids), "solid", object)
            bbox = np.array([_solid_bbox(g, i) for i in ids]).reshape(-1, 6)

        def need(cond, what):
            if not cond:
                raise SelectionError(f"filter {what!r} does not apply to {k} selections")

        if type is not None:
            wanted = {type} if isinstance(type, str) else set(type)
            valid = _VALID_TYPES[k]
            bad = wanted - valid
            if bad:
                raise SelectionError(f"unknown {k} type(s) {sorted(bad)}; valid: {sorted(valid)}")
            keep &= np.isin(types.astype(str), list(wanted))
        if radius is not None:
            need(k in ("face", "edge"), "radius")
            keep &= _match(T.radius[idx], radius, L) & ~np.isnan(T.radius[idx])
        if minor_radius is not None:
            need(k == "face", "minor_radius")
            keep &= _match(T.radius2[idx], minor_radius, L) & ~np.isnan(T.radius2[idx])
        if half_angle is not None:
            need(k == "face", "half_angle")
            keep &= _match(T.half_angle[idx], half_angle, angle_tol)
        if area is not None:
            need(k == "face", "area")
            keep &= _match_rel(T.area[idx], area, L * L)
        if length is not None:
            need(k == "edge", "length")
            keep &= _match(T.length[idx], length, L)
        if volume is not None:
            need(k == "solid", "volume")
            vols = g.solid_volumes()[idx]
            keep &= _match_rel(vols, volume, L ** 3)
        if normal is not None:
            need(k == "face", "normal")
            n = _vec(normal)
            keep &= (types == "plane") & (_angle_deg(np.nan_to_num(T.normal[idx]), n) <= angle_tol)
        if axis is not None:
            need(k in ("face", "edge"), "axis")
            a = _vec(axis)
            ad = T.axis_dir[idx]
            ok = ~np.isnan(ad).any(axis=1)
            if k == "face":
                ok &= np.isin(types.astype(str), ["cylinder", "cone", "torus"])
            keep &= ok & (_angle_deg(np.nan_to_num(ad), a, signed=False) <= angle_tol)
        if axis_through is not None:
            need(k in ("face", "edge"), "axis_through")
            p = np.asarray(axis_through, float)
            if k == "face":
                o, d = T.axis_origin[idx], T.axis_dir[idx]
                ok = np.isin(types.astype(str), ["cylinder", "cone", "torus", "sphere"])
            else:
                o, d = T.center[idx], T.axis_dir[idx]
                ok = types == "circle"
            dist = _point_line_distance(p, np.nan_to_num(o), np.nan_to_num(d))
            if k == "face":
                sph = types == "sphere"
                dist = np.where(sph, np.linalg.norm(np.nan_to_num(o) - p, axis=1), dist)
            keep &= ok & (dist <= L)
        if center is not None:
            need(k in ("face", "edge"), "center")
            c = np.asarray(center, float)
            if k == "face":
                src = np.where(np.isin(types.astype(str), ["sphere", "torus"])[:, None],
                               T.axis_origin[idx], np.nan)
            else:
                src = np.where((types == "circle")[:, None], T.center[idx], np.nan)
            keep &= np.linalg.norm(np.nan_to_num(src, nan=np.inf) - c, axis=1) <= L
        if shared is not None:
            need(k == "face", "shared")
            nsol = np.diff(g.adjacency.face_solids.ptr)[idx]
            keep &= (nsol >= 2) if shared else (nsol < 2)
        for ax_i, spec in enumerate((x, y, z)):
            if spec is None:
                continue
            lo, hi = (spec, spec) if not isinstance(spec, (tuple, list)) else spec
            lo = -np.inf if lo is None else lo
            hi = np.inf if hi is None else hi
            keep &= (bbox[:, ax_i] >= lo - L) & (bbox[:, ax_i + 3] <= hi + L)
        if in_box is not None:
            b = np.asarray(in_box, float)
            keep &= np.all(bbox[:, :3] >= b[:3] - L, axis=1) & np.all(bbox[:, 3:] <= b[3:] + L, axis=1)
        if in_sphere is not None:
            c, r = np.asarray(in_sphere[0], float), float(in_sphere[1])
            corners = _bbox_corners(bbox)
            keep &= np.all(np.linalg.norm(corners - c, axis=2) <= r + L, axis=1)
        if on_plane is not None:
            p0, n = np.asarray(on_plane[0], float), _vec(on_plane[1])
            tl = L
            if k == "face":
                ok = types == "plane"
                ok &= _angle_deg(np.nan_to_num(T.axis_dir[idx]), n, signed=False) <= angle_tol
                ok &= np.abs((T.point[idx] - p0) @ n) <= tl
            elif k == "edge":
                a_ = g.adjacency
                ok = np.zeros(len(ids), bool)
                for j, e in enumerate(ids):
                    pts = np.vstack([g.vertex_xyz[a_.edge_vertices.row(int(e)) - 1], T.midpoint[e - 1]])
                    on = bool(np.all(np.abs((pts - p0) @ n) <= tl))
                    if on and types[j] == "circle":
                        on = _angle_deg(T.axis_dir[e - 1][None], n, signed=False)[0] <= angle_tol
                    ok[j] = on
            elif k == "vertex":
                ok = np.abs((bbox[:, :3] - p0) @ n) <= tl
            else:
                raise SelectionError("on_plane does not apply to solids")
            keep &= ok
        recipe_args = {kk: _jsonable(v) for kk, v in dict(
            type=type, radius=radius, minor_radius=minor_radius, half_angle=half_angle, area=area,
            length=length, volume=volume, normal=normal, axis=axis, axis_through=axis_through,
            center=center, in_box=in_box, in_sphere=in_sphere, on_plane=on_plane, x=x, y=y, z=z,
            shared=shared, tol=tol, angle_tol=angle_tol if angle_tol != 1.0 else None).items()
            if v is not None}
        if predicate is not None:
            keep &= np.array([bool(predicate(g, int(i))) for i in ids], dtype=bool) if len(ids) else keep
            recipe = None
        else:
            recipe = None if self.recipe is None else ["where", self.recipe, recipe_args]
        return self._sel(k, ids[keep], recipe)

    # ---- sorting helpers ----------------------------------------------------------
    def largest(self, n: int = 1) -> Selection:
        return self._ranked(n, largest=True)

    def smallest(self, n: int = 1) -> Selection:
        return self._ranked(n, largest=False)

    def _ranked(self, n: int, largest: bool) -> Selection:
        g = self.owner
        m = {"face": lambda: g.face_table.area, "edge": lambda: g.edge_table.length,
             "solid": g.solid_volumes}.get(self.kind)
        if m is None:
            raise SelectionError(f"largest/smallest not defined for {self.kind}")
        vals = m()[self.ids - 1]
        order = np.argsort(-vals if largest else vals, kind="stable")[:n]
        rec = None if self.recipe is None else ["largest" if largest else "smallest", self.recipe, int(n)]
        return self._sel(self.kind, self.ids[order], rec)

    def nearest(self, point, n: int = 1) -> Selection:
        """The ``n`` entities closest to a point (exact B-rep distance)."""
        d = np.array([_distance(self.owner, self.kind, int(i), point) for i in self.ids])
        order = np.argsort(d, kind="stable")[:n]
        rec = None if self.recipe is None else ["nearest", self.recipe, _jsonable(point), int(n)]
        return self._sel(self.kind, self.ids[order], rec)

    # ---- topology navigation --------------------------------------------------------
    def faces(self) -> Selection:
        """Faces of these solids / faces bounded by these edges / faces at these vertices."""
        a = self.owner.adjacency
        if self.kind == "face":
            return self
        if self.kind == "solid":
            out = a.solid_faces.rows_of(self.ids)
        elif self.kind == "edge":
            out = a.edge_faces.rows_of(self.ids)
        else:
            out = a.edge_faces.rows_of(a.vertex_edges.rows_of(self.ids))
        return self._sel("face", out, None if self.recipe is None else ["faces", self.recipe])

    def edges(self) -> Selection:
        a = self.owner.adjacency
        if self.kind == "edge":
            return self
        if self.kind == "face":
            out = a.face_edges.rows_of(self.ids)
        elif self.kind == "solid":
            out = a.face_edges.rows_of(a.solid_faces.rows_of(self.ids))
        else:
            out = a.vertex_edges.rows_of(self.ids)
        return self._sel("edge", out, None if self.recipe is None else ["edges", self.recipe])

    def vertices(self) -> Selection:
        a = self.owner.adjacency
        if self.kind == "vertex":
            return self
        edges = self.edges().ids if self.kind != "edge" else self.ids
        out = a.edge_vertices.rows_of(edges)
        return self._sel("vertex", out, None if self.recipe is None else ["vertices", self.recipe])

    def solids(self) -> Selection:
        a = self.owner.adjacency
        if self.kind == "solid":
            return self
        faces = self.faces().ids if self.kind != "face" else self.ids
        out = a.face_solids.rows_of(faces)
        return self._sel("solid", out, None if self.recipe is None else ["solids", self.recipe])

    def boundary_edges(self) -> Selection:
        """Edges on the boundary of a face patch (used by exactly one face of the patch)."""
        self._need("face")
        a = self.owner.adjacency
        rows = a.face_edges.rows_of(self.ids)
        e, cnt = np.unique(rows, return_counts=True)
        # seam edges appear once per face but are internal to that face
        g = self.owner
        b = e[(cnt == 1) & ~a.edge_is_seam[e - 1] & ~g.edge_table.degenerated[e - 1]]
        return self._sel("edge", b, None if self.recipe is None else ["boundary_edges", self.recipe])

    def adjacent(self, max_angle: float | None = None) -> Selection:
        """Faces sharing an edge with this selection (not including it)."""
        self._need("face")
        a = self.owner.adjacency
        m = np.isin(a.pair_a, self.ids)
        if max_angle is not None:
            m &= a.pair_angle <= max_angle
        out = np.setdiff1d(a.pair_b[m], self.ids)
        rec = None if self.recipe is None else ["adjacent", self.recipe, max_angle]
        return self._sel("face", out, rec)

    # ---- grow ---------------------------------------------------------------------
    def grow(self, mode: str = "tangent", angle: float | None = None, propagation: str = "local",
             stop_at: EntitySet | None = None, max_steps: int | None = None) -> Selection:
        """Grow a face (or edge) selection across smooth edges.

        mode: ``"tangent"`` (crosses edges with dihedral deviation <= 2 deg) or ``"angle"``
        (crosses edges up to ``angle``, default 30 deg).
        propagation: ``"local"`` compares neighbouring faces across each edge;
        ``"seed"`` compares every candidate face's normal with its seed face's normal
        (planar-ish regions, e.g. "everything facing roughly +z").
        stop_at: faces never entered and/or edges never crossed.
        max_steps: number of rings to grow (None = until nothing changes).
        """
        if mode not in ("tangent", "angle"):
            raise SelectionError("mode must be 'tangent' or 'angle'")
        if propagation not in ("local", "seed"):
            raise SelectionError("propagation must be 'local' or 'seed'")
        if mode == "tangent" and angle is not None:
            raise SelectionError("angle= given with mode='tangent'; use grow('angle', angle=...)")
        if max_steps is not None:
            max_steps = int(max_steps)
        if angle is not None:
            angle = float(angle)
        if stop_at is not None:
            self._check_owner(stop_at, "stop_at")
        if self.kind == "edge":
            if propagation != "local":
                raise SelectionError("edge grow supports propagation='local' only")
            return self._grow_edges(mode, angle, stop_at, max_steps)
        self._need("face")
        lim = DEFAULT_TANGENT_ANGLE if mode == "tangent" else (
            DEFAULT_FEATURE_ANGLE if angle is None else float(angle))
        g = self.owner
        a = g.adjacency
        nf = g.n_faces
        blocked_face = np.zeros(nf + 1, bool)
        blocked_edge = np.zeros(g.n_edges + 1, bool)
        if stop_at is not None:
            if stop_at.kind == "face":
                blocked_face[stop_at.ids] = True
            elif stop_at.kind == "edge":
                blocked_edge[stop_at.ids] = True
            else:
                raise SelectionError("stop_at must be a face or edge selection")
        # neighbour lists (CSR by face) restricted to crossable edges
        ang = a.pair_angle
        crossable = ~blocked_edge[a.pair_edge] & ~blocked_face[a.pair_b]
        if propagation == "local":
            crossable &= ang <= lim
        src, dst = a.pair_a[crossable], a.pair_b[crossable]
        order = np.argsort(src, kind="stable")
        src, dst = src[order], dst[order]
        ptr = np.searchsorted(src, np.arange(1, nf + 2))
        normals = g.face_table.normal
        inside = np.zeros(nf + 1, bool)
        inside[self.ids] = True
        if propagation == "local":
            frontier = list(self.ids)
            step = 0
            while frontier and (max_steps is None or step < max_steps):
                nxt = []
                for f in frontier:
                    for h in dst[ptr[f - 1]:ptr[f]]:
                        if not inside[h]:
                            inside[h] = True
                            nxt.append(int(h))
                frontier = nxt
                step += 1
        else:
            for seed in self.ids:
                n0 = normals[seed - 1]
                q = deque([(int(seed), 0)])
                seen = {int(seed)}
                while q:
                    f, s = q.popleft()
                    if max_steps is not None and s >= max_steps:
                        continue
                    for h in dst[ptr[f - 1]:ptr[f]]:
                        h = int(h)
                        if h in seen:
                            continue
                        seen.add(h)
                        if _angle_deg(normals[h - 1][None], n0)[0] <= lim:
                            inside[h] = True
                            q.append((h, s + 1))
        rec = None
        if self.recipe is not None and (stop_at is None or stop_at.recipe is not None):
            rec = ["grow", self.recipe, mode, angle, propagation,
                   None if stop_at is None else stop_at.recipe, max_steps]
        return self._sel("face", np.flatnonzero(inside), rec)

    def _grow_edges(self, mode, angle, stop_at, max_steps) -> Selection:
        """Chain edges through vertices where they continue smoothly (tangent within limit)."""
        g = self.owner
        a = g.adjacency
        lim = DEFAULT_TANGENT_ANGLE if mode == "tangent" else (
            DEFAULT_FEATURE_ANGLE if angle is None else float(angle))
        if stop_at is not None and stop_at.kind not in ("edge", "vertex"):
            raise SelectionError("edge grow: stop_at must be an edge or vertex selection")
        blocked = set() if stop_at is None or stop_at.kind != "edge" else set(stop_at.ids.tolist())
        blocked_v = set() if stop_at is None or stop_at.kind != "vertex" else set(stop_at.ids.tolist())
        inside = set(self.ids.tolist())
        frontier = list(inside)
        step = 0
        while frontier and (max_steps is None or step < max_steps):
            nxt = []
            for e in frontier:
                for v in a.edge_vertices.row(e):
                    if int(v) in blocked_v:
                        continue
                    for e2 in a.vertex_edges.row(int(v)):
                        e2 = int(e2)
                        if e2 in inside or e2 in blocked or g.edge_table.degenerated[e2 - 1]:
                            continue
                        if _edge_turn_angle(g, e, e2, int(v)) <= lim:
                            inside.add(e2)
                            nxt.append(e2)
            frontier = nxt
            step += 1
        rec = None if self.recipe is None else ["grow", self.recipe, mode, angle, "local",
                                                None if stop_at is None else stop_at.recipe, max_steps]
        return self._sel("edge", sorted(inside), rec)

    # ---- similar ------------------------------------------------------------------
    def similar(self, tol: float | None = None, within: EntitySet | None = None) -> Selection:
        """All entities geometrically identical (up to rigid motion, incl. mirroring) to any
        entity here.

        Compares rigid-motion invariants, all expressed as lengths so ``tol`` is one absolute
        length (default 1e-5 x geometry size): faces — surface type, sqrt(area), edge count,
        radius/minor radius/cone angle, and the fourth roots of the principal second moments of area
        (distinguishes e.g. a rectangle from a trapezoid of equal area and perimeter);
        edges — type, length, radius; solids — volume, surface area, face count, principal
        moments of inertia. Results are restricted to ``within`` when given.
        """
        g = self.owner
        if within is not None:
            self._check_owner(within, "within")
        sig = signatures(g, self.kind)
        L = float(tol) if tol is not None else 1e-5 * max(g.size, 1e-12)
        pool = np.arange(1, len(sig) + 1) if within is None else within.ids
        found = np.zeros(len(sig) + 1, bool)
        seeds = sig[self.ids - 1]
        # distinct seed signatures only (a 2500-hole pattern is one comparison, not 2500)
        key = np.round(np.nan_to_num(seeds, nan=-1.0) / max(L, 1e-300)).astype(np.int64)
        _, first = np.unique(key, axis=0, return_index=True)
        cand = sig[pool - 1]
        for s0 in seeds[np.sort(first)]:
            same_type = cand[:, 0] == s0[0]
            diff = np.abs(cand[:, 1:] - s0[1:])
            nan_both = np.isnan(cand[:, 1:]) & np.isnan(s0[1:])
            close = np.all((diff <= L) | nan_both, axis=1)
            found[pool[same_type & close]] = True
        if within is None:
            found[self.ids] = True
        rec = None
        if self.recipe is not None and (within is None or within.recipe is not None):
            rec = ["similar", self.recipe, None if tol is None else float(tol),
                   None if within is None else within.recipe]
        return self._sel(self.kind, np.flatnonzero(found), rec)

    # ---- misc ---------------------------------------------------------------------
    def _check_owner(self, other: EntitySet, what: str) -> None:
        if other.owner is not None and other.owner is not self.owner:
            raise SelectionError(f"{what} belongs to a different geometry (revision)")

    def _need(self, kind: str):
        if self.kind != kind:
            raise SelectionError(f"operation needs a {kind} selection, got {self.kind}")

    def _copy_extra(self, src: EntitySet) -> None:
        pass

    def to_code(self, root: str = "geo") -> str:
        """Python expression reproducing this selection on another revision."""
        if self.recipe is None:
            return f'{root}.select("{self.kind}", {self.tolist()})'
        return recipe_to_code(self.recipe, root)

    def show(self, **kw):
        from ..viz.viewer import show

        return show(self.owner, highlight=self, **kw)


def fmt_pt(p, scale: float = 1.0) -> str:
    """'(x, y, z)' for messages: 4 significant digits, round-off below 1e-9 of ``scale`` shown as 0."""
    tiny = 1e-9 * max(abs(float(scale)), 1.0)
    return "(" + ", ".join(f"{(0.0 if abs(float(c)) < tiny else float(c)) + 0.0:.4g}" for c in p) + ")"


class Frame:
    """Maps coordinates recorded on a part onto this part: identity, or a rigid ``transform`` (4x4)."""

    def __init__(self, transform=None):
        self.transform = None if transform is None else np.asarray(transform, float).reshape(4, 4)

    def __call__(self, pts):
        if self.transform is None:
            return pts
        a = np.asarray(pts, float)
        q = a.reshape(-1, 3) @ self.transform[:3, :3].T + self.transform[:3, 3]
        if a.ndim == 1:
            return tuple(float(c) for c in q[0])
        return [tuple(float(c) for c in r) for r in q]

    def where(self, args: dict) -> dict:
        """``where()`` criteria recorded on the part, mapped onto this part: directions and points
        rotated and moved; axis-aligned positions (``x``/``y``/``z``, ``in_box``) follow a move and a
        rotation by quarter turns exactly; under another rotation a single ``x``/``y``/``z`` value
        becomes the plane it names (``on_plane``)."""
        if self.transform is None or not args:
            return dict(args)
        R, t = self.transform[:3, :3], self.transform[:3, 3]
        out = dict(args)

        def P(q):
            return [float(c) for c in R @ np.asarray(q, float).reshape(3) + t]

        def D(v):
            return [float(c) + 0.0 for c in R @ np.asarray(v, float).reshape(3)]

        for k in ("normal", "axis"):
            if out.get(k) is not None:
                out[k] = D(out[k])
        for k in ("center", "axis_through"):
            if out.get(k) is not None:
                out[k] = P(out[k])
        if out.get("on_plane") is not None:
            q, n = out["on_plane"]
            out["on_plane"] = (P(q), D(n))
        if out.get("in_sphere") is not None:
            c, r = out["in_sphere"]
            out["in_sphere"] = (P(c), r)
        perm = np.abs(np.round(R)) if np.allclose(np.abs(R), np.abs(np.round(R)), atol=1e-9) else None
        coords = {k: out.pop(k) for k in ("x", "y", "z") if out.get(k) is not None}
        box = out.pop("in_box", None)
        if perm is not None:  # quarter turns: each recorded axis becomes another (maybe reversed)
            names = "xyz"
            for k, v in coords.items():
                i = names.index(k)
                j = int(np.argmax(np.abs(R[:, i])))
                sgn = float(np.sign(R[j, i]))

                def m(c, j=j, sgn=sgn):
                    return None if c is None else sgn * float(c) + float(t[j])

                if isinstance(v, (tuple, list)):
                    lo, hi = m(v[0]), m(v[1])
                    if sgn < 0:
                        lo, hi = hi, lo
                    out[names[j]] = (lo, hi)
                else:
                    out[names[j]] = m(v)
            if box is not None:
                c = np.array([[box[0], box[1], box[2]], [box[3], box[4], box[5]]], float)
                q = c @ R.T + t
                out["in_box"] = tuple(float(x) for x in np.r_[q.min(axis=0), q.max(axis=0)])
        else:
            for k, v in coords.items():
                if isinstance(v, (tuple, list)):
                    out[k] = v  # (an axis-aligned range under an oblique rotation: kept as recorded)
                    continue
                e = np.zeros(3)
                e["xyz".index(k)] = 1.0
                out["on_plane"] = (P(e * float(v)), D(e))
            if box is not None:
                out["in_box"] = box
        return out

    def dir(self, v):
        """Map a recorded direction (rotation only)."""
        if self.transform is None or v is None:
            return v
        return tuple(float(c) for c in self.transform[:3, :3] @ np.asarray(v, float).reshape(3))

    def inv(self, pts):
        """Map points of this part back into the recorded part's coordinates."""
        a = np.asarray(pts, float)
        if self.transform is None:
            return a
        return (a.reshape(-1, 3) - self.transform[:3, 3]) @ self.transform[:3, :3]


def face_signature(geometry, f: int) -> tuple:
    """What a picked face was, so a script can tell it from another face now at the same point:
    ``(type, direction, area, bbox, radius)`` - the outward normal of a plane, the axis of a
    cylinder/cone/torus (else None), the radius of a cylinder/sphere (else None)."""
    ft = geometry.face_table
    t = str(ft.type[f - 1])
    d = None
    if t == "plane":
        d = ft.normal[f - 1]
    elif t in ("cylinder", "cone", "torus"):
        d = ft.axis_dir[f - 1]
    r = float(ft.radius[f - 1]) if t in ("cylinder", "sphere") and np.isfinite(ft.radius[f - 1]) else None

    def g(x):
        return float(f"{float(x) + 0.0:.7g}")

    return (t, None if d is None else tuple(g(c) for c in d), g(ft.area[f - 1]),
            tuple(g(c) for c in ft.bbox[f - 1]), None if r is None else g(r))


def _sig_fits(geometry, f: int, sig, frame: Frame) -> str | None:
    """None if face ``f`` is the kind of face ``sig`` recorded (type, direction, radius); else why not."""
    ft = geometry.face_table
    t = str(ft.type[f - 1])
    if t != sig[0]:
        return f"a {t} is there now, not a {sig[0]}"
    if sig[1] is not None:
        d0 = np.asarray(frame.dir(sig[1]), float)
        if t == "plane":
            if float(np.dot(ft.normal[f - 1], d0)) < 1 - 1e-4:
                return f"a plane facing {_dir_text(ft.normal[f - 1])} is there now, not one facing {_dir_text(d0)}"
        elif t in ("cylinder", "cone", "torus") and abs(float(np.dot(ft.axis_dir[f - 1], d0))) < 1 - 1e-4:
            return f"a {t} on another axis is there now"
    if len(sig) > 4 and sig[4] is not None and abs(float(ft.radius[f - 1]) - sig[4]) > 1e-4 * max(sig[4], 1e-12):
        return f"a {t} of radius {float(ft.radius[f - 1]):.4g} is there now, not {sig[4]:.4g}"
    return None


def _moved_along_normal(geometry, q, sig, frame: Frame):
    """(face, shift) of the one plane face of the picked kind, facing the same way and of the same area
    (1 %), that the recorded point ``q`` moved along that normal lies on - a pad or a plate side when the
    plate was made thicker or thinner - else (None, 0). Never more than a quarter of the part away."""
    if sig[0] != "plane" or sig[1] is None or len(sig) < 3 or not sig[2]:
        return None, 0.0
    ft = geometry.face_table
    n = np.asarray(frame.dir(sig[1]), float)
    n = n / max(np.linalg.norm(n), 1e-300)
    a0 = float(sig[2])
    size = max(geometry.size, 1e-12)
    cand = np.flatnonzero((ft.type == "plane") & (np.asarray(ft.normal, float) @ n >= 1 - 1e-6)
                          & (np.abs(np.asarray(ft.area, float) - a0) <= 0.01 * a0)) + 1
    found = []
    for f in cand.tolist():
        dz = float(np.dot(np.asarray(ft.point[f - 1], float) - q, n))
        if not 1e-6 * size < abs(dz) <= 0.25 * size:
            continue
        on = [int(i) for i in entity_at(geometry, "face", q + dz * n, 1e-6 * size).ids]
        if f in on:
            found.append((abs(dz), f, dz))
    if len(found) != 1:  # none, or several (stacked faces alike): not guessed
        return None, 0.0
    return found[0][1], found[0][2]


def _same_support(geometry, f: int, cands, tol: float) -> list[int]:
    """Faces among ``cands`` lying on the surface of face ``f`` (the pieces a split left)."""
    ft = geometry.face_table
    t = str(ft.type[f - 1])
    out = []
    for c in cands:
        c = int(c)
        if c == f or str(ft.type[c - 1]) != t:
            continue
        if t == "plane":
            n = ft.normal[f - 1]
            if float(np.dot(ft.normal[c - 1], n)) >= 1 - 1e-6 and \
                    abs(float(np.dot(np.asarray(ft.point[c - 1]) - ft.point[f - 1], n))) <= tol:
                out.append(c)
        elif t == "cylinder":
            a, o = np.asarray(ft.axis_dir[f - 1], float), np.asarray(ft.axis_origin[f - 1], float)
            if abs(float(np.dot(ft.axis_dir[c - 1], a))) < 1 - 1e-6 or \
                    abs(float(ft.radius[c - 1]) - float(ft.radius[f - 1])) > tol:
                continue
            v = np.asarray(ft.axis_origin[c - 1], float) - o
            if np.linalg.norm(v - np.dot(v, a) * a) <= tol:
                out.append(c)
    return out


def _dir_text(n) -> str:
    n = np.asarray(n, float)
    k = int(np.argmax(np.abs(n)))
    if abs(abs(n[k]) - 1.0) < 1e-9:
        return ("-" if n[k] < 0 else "+") + "XYZ"[k]
    return "(" + ", ".join(f"{c:.4g}" for c in n) + ")"


def _moved_text(d: float, geometry) -> str:
    if abs(d) <= 1e-5 * max(geometry.size, 1e-12):
        return "on the same plane (its outline changed)"
    return f"now {abs(d):.4g} {'further out' if d > 0 else 'further in'}"


def outermost_faces(geometry, direction, tol: float | None = None) -> Selection:
    """Planar faces facing ``direction`` that lie on the part's extreme plane in that direction (the
    end face of a bar, the bottom of a plate): what a picked end face means when the part is made
    longer or thicker and the face moves."""
    n = np.asarray(direction, float).reshape(3)
    n = n / max(np.linalg.norm(n), 1e-300)
    ft = geometry.face_table
    tol = 1e-5 * max(geometry.size, 1e-12) if tol is None else float(tol)
    V = np.asarray(geometry.vertex_xyz, float).reshape(-1, 3)
    top = max(float((V @ n).max()) if len(V) else -np.inf, float((np.asarray(ft.point) @ n).max()))
    ok = (ft.type == "plane") & (np.asarray(ft.normal) @ n >= 1 - 1e-6) & \
        (np.abs(np.asarray(ft.point) @ n - top) <= tol)
    return Selection(geometry, "face", np.flatnonzero(ok) + 1, ["outermost", "face", _jsonable(list(n))])


def is_outermost_pick(geometry, ids) -> np.ndarray | None:
    """The direction if the faces ``ids`` are exactly the part's outermost faces facing one way."""
    ids = sorted({int(i) for i in ids})
    if not ids:
        return None
    ft = geometry.face_table
    if any(ft.type[i - 1] != "plane" for i in ids):
        return None
    n = np.asarray(ft.normal[ids[0] - 1], float)
    if any(float(np.dot(ft.normal[i - 1], n)) < 1 - 1e-6 for i in ids):
        return None
    return n if sorted(outermost_faces(geometry, n).ids.tolist()) == ids else None


def entities_at(geometry, kind: str, points, tol: float | None = None, missing: str = "warn",
                lost: list | None = None, outermost=None, notes: list | None = None, like=None,
                frame=None) -> Selection:
    """Entities of ``kind`` at each of ``points`` (one interior point per picked entity: how a picked
    selection is written in a script - it survives a CAD file whose entity order changed). A point with
    nothing within ``tol`` is skipped with a RevisionWarning (``missing="warn"``) or raises.

    ``frame``: the points (and ``like``/``outermost`` directions) are in the recorded part's
    coordinates and ``frame`` maps them onto this part (generated scripts pass ``frame=X``).
    ``like``: per point, :func:`face_signature` of the picked face. A face at the point that is another
    kind of face (another type, facing another way, another radius) is not taken; a picked face the
    revision split is taken whole (the pieces on its surface inside its old extent); a change of area
    over 1 % is warned (the replay marks it ``changed``).
    ``outermost`` (a direction): the picked faces were the part's outermost faces facing it (an end
    face, the bottom); if they are not where they were - the part got longer or thicker - the
    outermost faces facing that way now are taken, with a RevisionWarning to check."""
    from .features import revision_warn

    if missing not in ("warn", "raise"):
        raise ValueError("missing must be 'warn' or 'raise'")
    fr = frame if frame is not None else Frame()
    raw = [np.asarray(q, float).reshape(3) for q in points]
    pts = [np.asarray(fr(q), float).reshape(3) for q in raw] if frame is not None else raw
    sigs = list(like) if like is not None and kind == "face" else [None] * len(pts)
    size = max(geometry.size, 1e-12)
    stol = 1e-5 * size
    ft = geometry.face_table if kind == "face" else None
    ids: list[int] = []
    gone, why, changed, shifted = 0, [], [], []
    for q, sig in zip(pts, sigs, strict=False):
        hit = [int(i) for i in entity_at(geometry, kind, q, tol).ids]
        if sig is not None and hit:
            reasons = [_sig_fits(geometry, f, sig, fr) for f in hit]
            ok = [f for f, r in zip(hit, reasons, strict=True) if r is None]
            if not ok:
                why.append(reasons[0])
            hit = ok
        if not hit and kind == "face" and sig is not None and outermost is None:  # (an end face: the rule below)
            f2, dz = _moved_along_normal(geometry, q, sig, fr)
            if f2 is not None:  # the plate was made thicker or thinner: the face moved along its normal
                hit = [f2]
                shifted.append(dz)
        if not hit:
            gone += 1
            continue
        ids += hit
        if sig is not None and len(sig) > 3 and sig[2]:
            a0 = float(sig[2])
            a1 = float(sum(ft.area[f - 1] for f in hit))
            if abs(a1 - a0) > 0.01 * a0:  # split, grown or cut: take the pieces on its surface inside its extent
                bb = np.asarray(sig[3], float).reshape(2, 3)
                q_ = np.asarray(fr.inv(ft.point), float).reshape(-1, 3)
                if len(sig) > 5 and sig[5] is not None:  # (the box as recorded, before the moves since)
                    Tb = np.asarray(sig[5], float).reshape(4, 4)
                    q_ = (q_ - Tb[:3, 3]) @ Tb[:3, :3]
                inside = np.flatnonzero(np.all((q_ >= bb[0] - stol) & (q_ <= bb[1] + stol), axis=1)) + 1
                more = _same_support(geometry, hit[0], inside, stol)
                more = [f for f in more if _sig_fits(geometry, f, sig, fr) is None and f not in ids]
                ids += more
                a1 = float(sum(ft.area[f - 1] for f in hit + more))
                if abs(a1 - a0) > 0.01 * a0:
                    changed.append(f"area {a0:.4g} -> {a1:.4g}" + (f" in {1 + len(more)} pieces" if more else ""))
                elif more:  # (as the replay says it: one face became several)
                    changed.append(f"now in {1 + len(more)} pieces, the same area - taken whole")
    if gone and outermost is not None and kind == "face":
        out_dir = fr.dir(outermost) if frame is not None else outermost
        o = outermost_faces(geometry, out_dir).ids
        a0 = sum(float(sg[2]) for sg in sigs if sg is not None and len(sg) > 2) if like is not None else 0.0
        if len(o) and a0 > 0 and float(geometry.face_table.area[np.asarray(o, np.int64) - 1].sum()) > 3 * a0:
            o = o[:0]  # a much bigger face out there now (a boss top deleted, the plate's top is outermost)
        if len(o):
            q0 = np.asarray(out_dir, float) / max(np.linalg.norm(out_dir), 1e-300)
            d = float(np.asarray(geometry.face_table.point)[int(o[0]) - 1] @ q0 - max(p @ q0 for p in pts))
            msg = (f"select_at: {gone} picked face(s) not where they were - taken as the outermost face(s) "
                   f"facing {_dir_text(q0)}, {_moved_text(d, geometry)}")
            ids += [int(i) for i in o]
            gone, why = 0, []
            if notes is not None:
                notes.append(msg)
            else:
                revision_warn(msg + " - check", stacklevel=3)
    if shifted:
        msg = (f"select_at: {len(shifted)} picked face(s) not where they were - the same face found moved along its "
               f"normal by {', '.join(f'{d:+.4g}' for d in shifted[:3])} (made thicker or thinner?)")
        if notes is not None:
            notes.append(msg)
        else:
            revision_warn(msg + " - check", stacklevel=3)
    if changed:
        msg = f"select_at: {len(changed)} picked face(s) changed ({'; '.join(changed[:3])})"
        if notes is not None:
            notes.append(msg)
        else:
            revision_warn(msg + " - check what is defined on them", stacklevel=3)
    if gone:
        msg = (f"select_at: {gone} of {len(pts)} picked {kind}(s) not found at their recorded positions "
               f"({why[0] if why else 'moved or gone on this revision'}) - skipped")
        if missing == "raise":
            raise SelectionError(msg)
        if lost is not None:
            lost.extend([-1] * gone)
        else:
            revision_warn(msg, lost=True, stacklevel=3)
    rec_pts = raw if frame is not None else pts
    rec = ["at_many", kind, [_jsonable(list(q)) for q in rec_pts], None if tol is None else float(tol)]
    if outermost is not None or like is not None:
        od = None if outermost is None else [float(c) for c in np.asarray(outermost, float).reshape(3)]
        rec.append(_jsonable(od))
    if like is not None:
        rec.append([list(x) if x is not None else None for x in like])
    return Selection(geometry, kind, sorted(set(ids)), rec)


# ======================================================================================
# Geometry-level entry points (attached to Geometry in geometry/shape.py)
# ======================================================================================

def all_of(geometry, kind: str) -> Selection:
    if kind not in _VALID_TYPES:
        raise SelectionError(f"kind must be one of {sorted(_VALID_TYPES)}, got {kind!r}")
    return Selection(geometry, kind, np.arange(1, geometry.count(kind) + 1), ["all", kind])


def select_ids(geometry, kind: str, ids) -> Selection:
    if kind not in _VALID_TYPES:
        raise SelectionError(f"kind must be one of {sorted(_VALID_TYPES)}, got {kind!r}")
    ids = sorted({int(i) for i in (ids.ids if isinstance(ids, EntitySet) else np.atleast_1d(ids))})
    n = geometry.count(kind)
    bad = [i for i in ids if not 1 <= i <= n]
    if bad:
        raise SelectionError(f"{kind} ids out of range 1..{n}: {bad[:10]}")
    # explicit ids replay literally on the same revision; revision changes map them geometrically
    return Selection(geometry, kind, ids, ["ids", kind, ids])


def entity_at(geometry, kind: str, point, tol: float | None = None, like=None, frame=None,
              outermost=None, notes: list | None = None, lost: list | None = None) -> Selection:
    """Entities of ``kind`` within ``tol`` of ``point`` (ties within 1e-9*size all returned).
    Faces: the recipe records what the face(s) were (:func:`face_signature`); given back as ``like``
    (on a revision), only a face of that kind is taken - another face now nearer the point (the wall
    of a hole that moved under it) is not, and with none of that kind the result is empty (lost).
    ``frame`` maps ``point`` and the recorded directions (generated scripts pass ``frame=X``).
    ``outermost`` (recorded with the pick when it was an end face): if no such face is at the point any
    more - the part got longer - the outermost face(s) facing that way are taken, with a warning (as
    :func:`entities_at`)."""
    if kind not in _VALID_TYPES:
        raise SelectionError(f"kind must be one of {sorted(_VALID_TYPES)}, got {kind!r}")
    if like is not None and kind == "face":
        rec = ["at", "face", _jsonable(point), _jsonable(tol), [list(x) for x in like],
               None if outermost is None else _jsonable([float(c) for c in np.asarray(outermost, float).reshape(3)])]
        if len(like) == 1:  # the select_at rules: kind, split pieces, outermost faces of a longer part
            sel = entities_at(geometry, "face", [point], tol, outermost=outermost, like=like, frame=frame,
                              notes=notes, lost=lost)
            return Selection(geometry, "face", sel.ids, rec)
        sel = _face_at_like(geometry, point, tol, like, frame)
        return Selection(geometry, "face", sel.ids, rec)
    p = np.asarray(point, float).reshape(3)
    size = max(geometry.size, 1e-12)
    tol = 2e-3 * size if tol is None else float(tol)  # >= viewer tessellation deflection
    if kind == "face":
        bbox = geometry.face_table.bbox
    elif kind == "edge":
        bbox = geometry.edge_table.bbox
    elif kind == "vertex":
        xyz = geometry.vertex_xyz
        bbox = np.hstack([xyz, xyz])
    else:
        bbox = np.array([_solid_bbox(geometry, i) for i in range(1, geometry.n_solids + 1)])
    near = np.all(p >= bbox[:, :3] - tol, axis=1) & np.all(p <= bbox[:, 3:] + tol, axis=1)
    near &= ~np.isnan(bbox).any(axis=1)
    cand = np.flatnonzero(near) + 1
    if not len(cand):
        return Selection(geometry, kind, [], ["at", kind, _jsonable(point), _jsonable(tol)])
    d = np.array([_distance(geometry, kind, int(i), p) for i in cand])
    dmin = d.min()
    if dmin > tol:
        hit = []
    else:
        hit = cand[d <= dmin + 1e-9 * size]
    rec = ["at", kind, _jsonable(point), _jsonable(tol)]
    if kind == "face" and len(hit):
        rec.append([list(face_signature(geometry, int(i))) for i in hit])
        od = is_outermost_pick(geometry, [int(i) for i in hit])  # an end face: followed if the part grows
        rec.append(None if od is None else _jsonable([float(c) for c in od]))
    return Selection(geometry, kind, hit, rec)


def _face_at_like(geometry, point, tol, like, frame=None) -> Selection:
    fr = frame if frame is not None else Frame()
    p = np.asarray(fr(point) if frame is not None else point, float).reshape(3)
    size = max(geometry.size, 1e-12)
    tol = 2e-3 * size if tol is None else float(tol)
    rec = ["at", "face", _jsonable(point), _jsonable(tol), [list(x) for x in like]]
    bbox = geometry.face_table.bbox
    near = np.all(p >= bbox[:, :3] - tol, axis=1) & np.all(p <= bbox[:, 3:] + tol, axis=1)
    near &= ~np.isnan(bbox).any(axis=1)
    cand = [int(i) for i in np.flatnonzero(near) + 1
            if any(_sig_fits(geometry, int(i), sg, fr) is None for sg in like)]
    if not cand:
        return Selection(geometry, "face", [], rec)
    d = np.array([_distance(geometry, "face", i, p) for i in cand])
    if d.min() > tol:
        return Selection(geometry, "face", [], rec)
    hit = [i for i, x in zip(cand, d, strict=True) if x <= d.min() + 1e-9 * size]
    return Selection(geometry, "face", hit, rec)


# ======================================================================================
# helpers
# ======================================================================================

def _solid_bbox(g, i):
    from .geometry.shape import _bbox

    return _bbox(g.shape_of("solid", int(i)))


def _bbox_corners(bbox: np.ndarray) -> np.ndarray:
    lo, hi = bbox[:, :3], bbox[:, 3:]
    corners = []
    for cx in (0, 1):
        for cy in (0, 1):
            for cz in (0, 1):
                corners.append(np.column_stack([(lo, hi)[cx][:, 0], (lo, hi)[cy][:, 1], (lo, hi)[cz][:, 2]]))
    return np.stack(corners, axis=1)


def _point_line_distance(p, o, d):
    dn = d / np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-300)
    v = p - o
    return np.linalg.norm(v - np.einsum("ij,ij->i", v, dn)[:, None] * dn, axis=1)


def _distance(g, kind: str, i: int, point) -> float:
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeVertex
    from OCP.BRepExtrema import BRepExtrema_DistShapeShape
    from OCP.gp import gp_Pnt

    if kind == "vertex":
        return float(np.linalg.norm(g.vertex_xyz[i - 1] - np.asarray(point, float)))
    v = BRepBuilderAPI_MakeVertex(gp_Pnt(*map(float, point))).Vertex()
    if kind == "solid":
        from OCP.BRepClass3d import BRepClass3d_SolidClassifier
        from OCP.TopAbs import TopAbs_IN, TopAbs_ON

        cl = BRepClass3d_SolidClassifier(g.shape_of("solid", i), gp_Pnt(*map(float, point)), 1e-9)
        if cl.State() in (TopAbs_IN, TopAbs_ON):
            return 0.0
    dss = BRepExtrema_DistShapeShape(v, g.shape_of(kind, i))
    return float(dss.Value()) if dss.IsDone() else np.inf


def _edge_turn_angle(g, e1: int, e2: int, v: int) -> float:
    """Angle between edge tangents where e1 and e2 meet at vertex v (0 = straight on)."""
    from OCP.BRepAdaptor import BRepAdaptor_Curve
    from OCP.gp import gp_Pnt, gp_Vec

    vp = g.vertex_xyz[v - 1]
    tans = []
    for e in (e1, e2):
        c = BRepAdaptor_Curve(g.shape_of("edge", e))
        t0, t1 = c.FirstParameter(), c.LastParameter()
        p0 = c.Value(t0)
        at_start = np.linalg.norm(np.array([p0.X(), p0.Y(), p0.Z()]) - vp) < \
            np.linalg.norm(np.array([c.Value(t1).X(), c.Value(t1).Y(), c.Value(t1).Z()]) - vp)
        p, d = gp_Pnt(), gp_Vec()
        c.D1(t0 if at_start else t1, p, d)
        t = np.array([d.X(), d.Y(), d.Z()])
        t = t / max(np.linalg.norm(t), 1e-300)
        tans.append(t if at_start else -t)  # pointing away from v
    # straight continuation: tangents pointing away from v are opposite
    return float(np.degrees(np.arccos(np.clip(-np.dot(tans[0], tans[1]), -1, 1))))


_SIG_CACHE_ATTR = "_signature_cache"


def _principal_moments(shape, surface: bool) -> tuple[float, float, float]:
    from OCP.BRepGProp import BRepGProp
    from OCP.GProp import GProp_GProps

    p = GProp_GProps()
    if surface:
        BRepGProp.SurfaceProperties_s(shape, p)
    else:
        BRepGProp.VolumeProperties_s(shape, p)
    m = p.MatrixOfInertia()  # about the centre of mass
    M = np.array([[m.Value(i, j) for j in (1, 2, 3)] for i in (1, 2, 3)])
    return tuple(np.sort(np.linalg.eigvalsh(0.5 * (M + M.T))))


def signatures(g, kind: str) -> np.ndarray:
    """Rigid-motion-invariant rows ``[type code, invariants as lengths...]`` (NaN = n/a)."""
    cache = g.__dict__.setdefault(_SIG_CACHE_ATTR, {})
    if kind in cache:
        return cache[kind]
    a = g.adjacency

    def root4(x):
        return np.sign(x) * np.abs(x) ** 0.25

    if kind == "face":
        T = g.face_table
        codes = {t: i for i, t in enumerate(sorted(_VALID_TYPES["face"]))}
        n = g.n_faces
        nedges = np.diff(a.face_edges.ptr).astype(float)
        mom = np.array([_principal_moments(g.shape_of("face", i), True) for i in range(1, n + 1)])
        sig = np.column_stack([
            [codes[t] for t in T.type.astype(str)], np.sqrt(T.area), nedges, T.radius,
            T.radius2, T.half_angle, root4(mom).reshape(-1, 3)])
    elif kind == "edge":
        T = g.edge_table
        codes = {t: i for i, t in enumerate(sorted(_VALID_TYPES["edge"]))}
        sig = np.column_stack([[codes[t] for t in T.type.astype(str)], T.length, T.radius])
    elif kind == "solid":
        from OCP.BRepGProp import BRepGProp
        from OCP.GProp import GProp_GProps

        vols = g.solid_volumes()
        areas = []
        mom = []
        for i in range(1, g.n_solids + 1):
            sh = g.shape_of("solid", i)
            p = GProp_GProps()
            BRepGProp.SurfaceProperties_s(sh, p)
            areas.append(p.Mass())
            mom.append(_principal_moments(sh, False))
        nf = np.diff(a.solid_faces.ptr).astype(float)
        sig = np.column_stack([np.zeros(len(vols)), np.cbrt(vols), np.sqrt(areas), nf,
                               root4(np.asarray(mom).reshape(-1, 3)) if len(mom) else np.empty((0, 3))])
    else:
        raise SelectionError("similar() is not defined for vertices")
    cache[kind] = sig
    return sig


def _jsonable(v):
    if v is None or isinstance(v, (str, bool)):
        return v
    if isinstance(v, (int, np.integer)):
        return int(v)
    if isinstance(v, (float, np.floating)):
        return float(v)
    if isinstance(v, np.generic):
        return v.item()
    if isinstance(v, (list, tuple, np.ndarray)):
        return [_jsonable(x) for x in (v.tolist() if isinstance(v, np.ndarray) else v)]
    return str(v)


# ======================================================================================
# recipes
# ======================================================================================

class ReplayContext:
    """Hooks for recipe leaves that depend on more than the geometry.

    ``map_ids(kind, ids) -> ids``: translate literal ids from the revision they were picked on
    (default: keep literally). ``unassigned(kind)``: the model's unassigned remainder.
    ``created(stage, role)``: ids an operation created.
    """

    def __init__(self):
        self.lost: list[int] = []
        self.low: list[int] = []
        self.moves: list[tuple[str, float]] = []  # (feature kind, distance) for feature_at leaves
        self.resized: list[str] = []  # feature_at leaves that came back with another size

    def map_ids(self, kind, ids):
        return ids

    def xf_point(self, p):
        """Map a recipe coordinate from the old revision's frame (identity by default)."""
        return p

    def xf_dir(self, v):
        """Map a recipe direction from the old revision's frame (identity by default)."""
        return v

    def frame(self) -> Frame:
        """The old revision's frame mapped onto the new one (identity by default)."""
        return Frame()

    def unassigned(self, kind):
        raise SelectionError("recipe uses patches.unassigned(); replay it through the Model")

    def created(self, stage, role):
        raise SelectionError("recipe uses an operation output; replay it through the Model")


def replay(recipe, geometry, ctx: ReplayContext | None = None) -> Selection:
    """Re-evaluate a recipe on (another revision of) a geometry."""
    ctx = ctx or ReplayContext()
    op = recipe[0]
    if op == "all":
        return all_of(geometry, recipe[1])
    if op == "at":
        like = recipe[4] if len(recipe) > 4 else None
        outer = recipe[5] if len(recipe) > 5 else None
        sel = entity_at(geometry, recipe[1], recipe[2], recipe[3], like=like, frame=ctx.frame(), outermost=outer,
                        notes=getattr(ctx, "resized", None), lost=getattr(ctx, "lost", None)) \
            if like else entity_at(geometry, recipe[1], ctx.xf_point(recipe[2]), recipe[3])
        sel.recipe = recipe  # keep the original (old-frame) definition
        return sel
    if op == "ids":
        ids = ctx.map_ids(recipe[1], recipe[2])
        return Selection(geometry, recipe[1], ids, ["ids", recipe[1], _jsonable(list(ids))])
    if op == "outermost":
        sel = outermost_faces(geometry, ctx.xf_dir(recipe[2]))
        sel.recipe = recipe
        return sel
    if op == "at_many":  # picked entities written by position (scripts)
        outer = recipe[4] if len(recipe) > 4 else None
        like = recipe[5] if len(recipe) > 5 else None
        sel = entities_at(geometry, recipe[1], recipe[2], recipe[3], lost=getattr(ctx, "lost", None),
                          notes=getattr(ctx, "resized", None), outermost=outer, like=like, frame=ctx.frame())
        sel.recipe = recipe
        return sel
    if op == "unassigned":
        s = ctx.unassigned(recipe[1])
        return Selection(geometry, recipe[1], s.ids, recipe)
    if op == "created":
        return Selection(geometry, "face", ctx.created(recipe[1], recipe[2]), recipe)
    if op == "feature":  # re-run the recogniser on this revision
        from .features import recognise

        fl = recognise(geometry, recipe[1], recipe[2])
        sel = fl.edges if fl.entity == "edge" else fl.faces
        sel.recipe = recipe
        return sel
    if op == "holes_at":  # holes recorded by position (and size): the replay's moved/gone rule
        fl = geometry.features.holes_at([ctx.xf_point(q) for q in recipe[1]], recipe[2], recipe[3],
                                        **(recipe[4] if len(recipe) > 4 else {}))
        sel = fl.faces
        sel.recipe = recipe
        return sel
    if op == "bores":  # main bore faces of the holes the inner hole recipe finds
        from .features import bores_of

        inner = replay(recipe[1], geometry, ctx)
        holes = [h for h in geometry.features.holes() if set(h.faces.tolist()) & set(inner.tolist())]
        return Selection(geometry, "face", bores_of(holes), recipe)
    if op == "feature_at":
        from .features import recognise_one

        pt = ctx.xf_point(recipe[3])
        notes: list[str] = []
        try:
            f = recognise_one(geometry, recipe[1], recipe[2], pt,
                              recorded_size=recipe[4] if len(recipe) > 4 else None,
                              recorded_radius=recipe[5] if len(recipe) > 5 else None, notes=notes,
                              probes=[ctx.xf_point(q) for q in recipe[6]] if len(recipe) > 6 and recipe[6]
                              else None)
        except ValueError as exc:
            if not getattr(ctx, "skip_gone", False):
                raise
            ctx.gone.append(str(exc))  # a feature to remove that is gone: nothing to do for it
            return Selection(geometry, "edge" if recipe[1] == "short_edges" else "face", [], recipe)
        from .features import _hole_distance

        moved = _hole_distance(f, np.asarray(pt, float)) if f.kind == "hole" else \
            float(np.linalg.norm(np.asarray(f.location, float) - np.asarray(pt, float)))
        if hasattr(ctx, "moves"):
            ctx.moves.append((recipe[1].rstrip("s"), moved))
        if notes and hasattr(ctx, "resized"):
            ctx.resized += notes
        sel = Selection(geometry, f.faces.kind, f.faces.ids, recipe)
        return sel
    if op in ("or", "and", "sub", "xor"):
        a, b = replay(recipe[1], geometry, ctx), replay(recipe[2], geometry, ctx)
        return {"or": a | b, "and": a & b, "sub": a - b, "xor": a ^ b}[op]
    base = replay(recipe[1], geometry, ctx)
    if op == "where":  # recorded coordinates follow a part found moved
        fr = ctx.frame() if hasattr(ctx, "frame") else None
        sel = base.where(**(fr.where(recipe[2]) if fr is not None else recipe[2]))
        sel.recipe = ["where", base.recipe, recipe[2]]
        return sel
    if op in ("largest", "smallest"):
        return getattr(base, op)(recipe[2])
    if op == "nearest":
        return base.nearest(ctx.xf_point(recipe[2]), recipe[3])
    if op in ("faces", "edges", "vertices", "solids", "boundary_edges"):
        return getattr(base, op)()
    if op == "adjacent":
        return base.adjacent(recipe[2])
    if op == "grow":
        stop = None if recipe[5] is None else replay(recipe[5], geometry, ctx)
        return base.grow(recipe[2], recipe[3], recipe[4], stop, recipe[6])
    if op == "similar":
        within = None if recipe[3] is None else replay(recipe[3], geometry, ctx)
        return base.similar(recipe[2], within)
    raise SelectionError(f"unknown recipe op {op!r}")


def transform_recipe(recipe, T):
    """``recipe`` with its recorded coordinates moved by the 4x4 rigid ``T`` (points rotated and
    shifted, directions rotated): what a recipe recorded on a part reads as on the same part moved.
    After a replay on a moved revision the recipes are kept in the new part's frame, so the next
    replay or a script written then starts from there. Ids and queries without coordinates are
    unchanged."""
    if T is None or not isinstance(recipe, (list, tuple)) or not recipe or not isinstance(recipe[0], str):
        return recipe
    T = np.asarray(T, float).reshape(4, 4)
    R, t = T[:3, :3], T[:3, 3]

    def P(q):
        return _jsonable([float(c) for c in R @ np.asarray(q, float).reshape(3) + t])

    def D(v):
        return None if v is None else _jsonable([float(c) + 0.0 for c in R @ np.asarray(v, float).reshape(3)])

    def sig_moved(sg):
        """A face signature moved: its direction turned; its extent box stays as recorded, with the move
        kept beside it (an axis-aligned box turned would grow and take in neighbouring faces)."""
        sg = list(sg) + [None] * (6 - len(sg))
        Tb = np.eye(4) if sg[5] is None else np.asarray(sg[5], float).reshape(4, 4)
        return [sg[0], D(sg[1]), sg[2], sg[3], sg[4], _jsonable((T @ Tb).tolist())]

    def sub(r):
        return transform_recipe(r, T)

    r = list(recipe)
    op = r[0]
    if op == "at":
        r[2] = P(r[2])
        if len(r) > 4 and r[4] is not None:
            r[4] = [sig_moved(sg) for sg in r[4]]
        if len(r) > 5 and r[5] is not None:
            r[5] = D(r[5])
    elif op == "outermost":
        r[2] = D(r[2])
    elif op == "at_many":
        r[2] = [P(q) for q in r[2]]
        if len(r) > 4 and r[4] is not None:
            r[4] = D(r[4])
        if len(r) > 5 and r[5] is not None:
            r[5] = [None if sg is None else sig_moved(sg) for sg in r[5]]
    elif op == "holes_at":
        r[1] = [P(q) for q in r[1]]
    elif op == "feature_at":
        r[3] = P(r[3])
        if len(r) > 6 and r[6]:
            r[6] = [P(q) for q in r[6]]
    elif op == "nearest":
        r[1], r[2] = sub(r[1]), P(r[2])
    elif op in ("or", "and", "sub", "xor"):
        r[1], r[2] = sub(r[1]), sub(r[2])
    elif op == "grow":
        r[1] = sub(r[1])
        if r[5] is not None:
            r[5] = sub(r[5])
    elif op == "similar":
        r[1] = sub(r[1])
        if r[3] is not None:
            r[3] = sub(r[3])
    elif op == "where":  # its coordinates and directions move with the part
        r[1] = sub(r[1])
        r[2] = {k: _jsonable(v) for k, v in Frame(T).where(r[2]).items()}
    elif op in ("bores", "largest", "smallest", "faces", "edges", "vertices", "solids",
                "boundary_edges", "adjacent"):
        r[1] = sub(r[1])
    return r


def recipe_uses(recipe, op: str) -> bool:
    if not isinstance(recipe, (list, tuple)) or not recipe:
        return False
    return recipe[0] == op or any(recipe_uses(r, op) for r in recipe[1:] if isinstance(r, (list, tuple)))


def _arg_code(v) -> str:
    """Finder argument as code: whole numbers without '.0', ranges as tuples, inf as None."""
    if isinstance(v, (list, tuple)):
        return "(" + ", ".join("None" if isinstance(x, float) and np.isinf(x) else _arg_code(x) for x in v) + ")"
    if isinstance(v, float) and v.is_integer() and abs(v) < 1e15:
        return str(int(v))
    if isinstance(v, float):
        return f"{v:.10g}"
    return repr(v)


def _sig_code(sig) -> str:
    if sig is None:
        return "None"

    def tup(v):
        return "None" if v is None else "(" + ", ".join(f"{float(c) + 0.0:.7g}" for c in v) + ")"

    r = "" if len(sig) < 5 or sig[4] is None else f", {float(sig[4]):.7g}"
    tb = ""
    if len(sig) > 5 and sig[5] is not None:  # the recorded extent's own frame (after moves)
        tb = ", [" + ", ".join("[" + ", ".join(f"{float(c) + 0.0:.12g}" for c in row) + "]"
                               for row in np.asarray(sig[5], float).reshape(4, 4)) + "]"
    return f"({sig[0]!r}, {tup(sig[1])}, {float(sig[2]):.7g}, {tup(sig[3])}{r if r else ', None'}{tb})"


def recipe_to_code(recipe, root: str = "geo", xf: str | None = None) -> str:
    """Python for a recipe; ``xf`` names a function applied to recorded points (a script's
    ``X = gs.recorded_frame(...)``: identity unless the part arrived moved rigidly)."""
    op = recipe[0]

    def P(text: str) -> str:
        return f"{xf}({text})" if xf else text

    def sub(r):
        return recipe_to_code(r, root, xf)

    if op == "unassigned":
        return "model.patches.unassigned()" if recipe[1] == "face" else "model.domains.unassigned()"
    if op == "created":
        return f"<{recipe[2]} created by geometry operation #{recipe[1]}>"
    if op == "all":
        return f"{root}.{recipe[1]}s" if recipe[1] != "vertex" else f"{root}.vertices"
    if op == "feature_at":  # re-found by the replay's moved/gone rule, not plain nearest
        pt = ", ".join(f"{c:.10g}" for c in recipe[3])
        extra = [f"size={recipe[4]:.10g}"] if len(recipe) > 4 and recipe[4] is not None else []
        extra += [f"radius={recipe[5]:.10g}"] if len(recipe) > 5 and recipe[5] is not None else []
        if len(recipe) > 6 and recipe[6]:  # points on its faces: a chain that grew is still found
            extra += ["probes=" + P("[" + ", ".join("(" + ", ".join(f"{c:.10g}" for c in q) + ")"
                                                    for q in recipe[6]) + "]")]
        extra += [f"{k}={_arg_code(v)}" for k, v in recipe[2].items()]
        return f"{root}.features.feature_at({recipe[1]!r}, {P('(' + pt + ')')}" + "".join(", " + e for e in extra) + ")"
    if op == "holes_at":
        pts = "[" + ", ".join("(" + ", ".join(f"{c:.10g}" for c in q) + ")" for q in recipe[1]) + "]"
        kw = "" if recipe[2] is None else ", sizes=[" + ", ".join(f"{x:.10g}" for x in recipe[2]) + "]"
        kw += "" if recipe[3] is None else ", diameters=[" + ", ".join(f"{x:.10g}" for x in recipe[3]) + "]"
        kw += "".join(f", {k}={_arg_code(v)}" for k, v in (recipe[4] if len(recipe) > 4 else {}).items())
        return f"{root}.features.holes_at({P(pts)}{kw}).faces"
    if op == "bores":
        inner = sub(recipe[1])
        return f"bores_of_selection({inner})"
    if op == "feature":
        args = ", ".join(f"{k}={_arg_code(v)}" for k, v in recipe[2].items())
        return f"{root}.features.{recipe[1]}({args}).{'edges' if recipe[1] == 'short_edges' else 'faces'}"
    if op == "at":
        pt = ", ".join(repr(float(c)) for c in recipe[2])
        if len(recipe) > 4 and recipe[4]:  # what the face was: another face now at the point is not taken
            fr = f", frame={xf}" if xf else ""
            if len(recipe) > 5 and recipe[5] is not None:  # an end face: followed if the part grows
                fr += ", outermost=(" + ", ".join(f"{c + 0.0:.10g}" for c in recipe[5]) + ")"
            return (f"{root}.{recipe[1]}_at(({pt}), tol={float(recipe[3])!r}{fr}, "
                    f"like=[" + ", ".join(_sig_code(x) for x in recipe[4]) + "])")
        return f"{root}.{recipe[1]}_at({P('(' + pt + ')')}, tol={float(recipe[3])!r})"
    if op == "ids":
        return f'{root}.select("{recipe[1]}", {recipe[2]})'
    if op == "at_many":
        pts = "[" + ", ".join("(" + ", ".join(f"{c:.10g}" for c in q) + ")" for q in recipe[2]) + "]"
        tol = "" if recipe[3] is None else f", tol={float(recipe[3])!r}"
        if len(recipe) > 5 and recipe[5] is not None:  # recorded-frame points, signatures: frame=X
            tol += f", frame={xf}" if xf else ""
            if recipe[4] is not None:
                tol += ", outermost=(" + ", ".join(f"{c + 0.0:.10g}" for c in recipe[4]) + ")"
            tol += ", like=[" + ", ".join(_sig_code(x) for x in recipe[5]) + "]"
            return f"{root}.select_at({recipe[1]!r}, {pts}{tol})"
        if len(recipe) > 4 and recipe[4] is not None:
            d = "(" + ", ".join(f"{c + 0.0:.10g}" for c in recipe[4]) + ")"  # no "-0"
            tol += f", outermost={xf + '.dir(' + d + ')' if xf else d}"
        return f"{root}.select_at({recipe[1]!r}, {P(pts)}{tol})"
    if op == "outermost":
        d = "(" + ", ".join(f"{c + 0.0:.10g}" for c in recipe[2]) + ")"
        return f"{root}.outermost_faces({xf + '.dir(' + d + ')' if xf else d})"
    sym = {"or": "|", "and": "&", "sub": "-", "xor": "^"}
    if op in sym:
        return f"({sub(recipe[1])} {sym[op]} {sub(recipe[2])})"
    base = sub(recipe[1])
    if op == "where":
        if xf and any(k in recipe[2] for k in ("normal", "axis", "center", "axis_through", "on_plane", "in_sphere",
                                               "x", "y", "z", "in_box")):
            return f"{base}.where(**{xf}.where({dict(recipe[2])!r}))"  # recorded coordinates follow a moved part
        args = ", ".join(f"{k}={v!r}" for k, v in recipe[2].items())
        return f"{base}.where({args})"
    if op in ("largest", "smallest"):
        return f"{base}.{op}({recipe[2]})"
    if op == "nearest":
        return f"{base}.nearest({P(repr(tuple(recipe[2])))}, {recipe[3]})"
    if op in ("faces", "edges", "vertices", "solids", "boundary_edges"):
        return f"{base}.{op}()"
    if op == "adjacent":
        return f"{base}.adjacent()" if recipe[2] is None else f"{base}.adjacent(max_angle={recipe[2]})"
    if op == "grow":
        args = [repr(recipe[2])]
        if recipe[3] is not None:
            args.append(f"angle={recipe[3]!r}")
        if recipe[4] != "local":
            args.append(f"propagation={recipe[4]!r}")
        if recipe[5] is not None:
            args.append(f"stop_at={sub(recipe[5])}")
        if recipe[6] is not None:
            args.append(f"max_steps={recipe[6]}")
        return f"{base}.grow({', '.join(args)})"
    if op == "similar":
        args = [] if recipe[2] is None else [f"tol={recipe[2]!r}"]
        if recipe[3] is not None:
            args.append(f"within={sub(recipe[3])}")
        return f"{base}.similar({', '.join(args)})"
    raise SelectionError(f"unknown recipe op {op!r}")
