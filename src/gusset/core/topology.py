"""Face/edge/solid adjacency graph with dihedral angles and convexity.

Built once per geometry revision (cached on the :class:`Geometry`), stored as CSR arrays so
selection queries (grow, adjacent, boundary) are pure numpy / tight python on integers.

Conventions
-----------
``edge_angle[e]``  dihedral *deviation* between the two faces at edge ``e`` in degrees:
0 = tangent (smooth), 90 = right-angle corner, 180 = knife edge. NaN for edges that do not
have exactly two distinct faces (free/boundary, seam, non-manifold) — for non-manifold
edges (glued solids, shells meeting at T-junctions) use the per-pair ``pair_angle``.
``edge_convexity[e]``  +1 convex (outside corner), -1 concave (inside corner/fillet root),
0 smooth or undefined.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from OCP.BRepAdaptor import BRepAdaptor_Curve, BRepAdaptor_Curve2d
from OCP.BRepGProp import BRepGProp_Face
from OCP.gp import gp_Pnt, gp_Vec
from OCP.TopAbs import TopAbs_EDGE, TopAbs_REVERSED
from OCP.TopExp import TopExp_Explorer

SAMPLES = (0.2, 0.5, 0.8)


@dataclass
class CSR:
    ptr: np.ndarray
    idx: np.ndarray

    def row(self, i: int) -> np.ndarray:
        """Row of 1-based entity ``i``."""
        return self.idx[self.ptr[i - 1]:self.ptr[i]]

    @classmethod
    def from_lists(cls, rows: list[list[int]]) -> CSR:
        ptr = np.zeros(len(rows) + 1, dtype=np.int64)
        ptr[1:] = np.cumsum([len(r) for r in rows])
        idx = np.fromiter((x for r in rows for x in r), dtype=np.int64, count=int(ptr[-1]))
        return cls(ptr, idx)

    def rows_of(self, ids: np.ndarray) -> np.ndarray:
        """Concatenated rows of several 1-based entities (vectorised)."""
        ids = np.asarray(ids, dtype=np.int64)
        if ids.size == 0:
            return np.empty(0, np.int64)
        starts, ends = self.ptr[ids - 1], self.ptr[ids]
        lens = ends - starts
        if lens.sum() == 0:
            return np.empty(0, np.int64)
        offs = np.repeat(starts - np.r_[0, np.cumsum(lens)[:-1]], lens)
        return self.idx[np.arange(lens.sum()) + offs]


@dataclass
class Adjacency:
    face_edges: CSR  # face -> edges
    edge_faces: CSR  # edge -> distinct faces
    face_solids: CSR
    solid_faces: CSR
    edge_vertices: CSR
    vertex_edges: CSR
    edge_angle: np.ndarray  # (n_edges,) degrees, NaN if not 2-face manifold
    edge_convexity: np.ndarray  # (n_edges,) int8
    edge_is_seam: np.ndarray  # (n_edges,) bool
    # face-face pairs across shared edges (both directions present; non-manifold edges
    # contribute every pair of their faces)
    pair_a: np.ndarray
    pair_b: np.ndarray
    pair_edge: np.ndarray
    pair_angle: np.ndarray  # dihedral deviation of that pair (deg)
    pair_convexity: np.ndarray

    def face_neighbors(self, face: int) -> np.ndarray:
        return np.unique(self.pair_b[self.pairs_of(face)])

    def pairs_of(self, face: int) -> np.ndarray:
        """Indices into the ``pair_*`` arrays of the pairs starting at ``face`` (O(degree))."""
        ptr, order = self._pair_index
        return order[ptr[face - 1]:ptr[face]]

    @property
    def _pair_index(self):
        cached = self.__dict__.get("_pi")
        if cached is None:
            order = np.argsort(self.pair_a, kind="stable")
            n = int(self.face_edges.ptr.size - 1)
            ptr = np.zeros(n + 1, dtype=np.int64)
            ptr[1:] = np.cumsum(np.bincount(self.pair_a, minlength=n + 1)[1:n + 1])
            cached = self.__dict__["_pi"] = (ptr, order)
        return cached


def _xyz(p):
    return np.array([p.X(), p.Y(), p.Z()])


def build_adjacency(geo) -> Adjacency:
    nf, ne, ns, nv = geo.n_faces, geo.n_edges, geo.n_solids, geo.n_vertices
    # face -> (edge, orientation-in-face) by exploring each face once
    face_edge_rows: list[list[int]] = []
    edge_face_rows: list[list[int]] = [[] for _ in range(ne)]
    edge_orient: dict[tuple[int, int], bool] = {}  # (edge, face) -> reversed?
    seam = np.zeros(ne, bool)
    for f in range(1, nf + 1):
        face = geo.shape_of("face", f)
        exp = TopExp_Explorer(face, TopAbs_EDGE)
        row: list[int] = []
        seen: dict[int, bool] = {}
        while exp.More():
            sub = exp.Current()
            e = geo.id_of("edge", sub)
            rev = sub.Orientation() == TopAbs_REVERSED
            if e in seen and seen[e] != rev:
                seam[e - 1] = True
            seen[e] = rev
            if e not in row:
                row.append(e)
            exp.Next()
        face_edge_rows.append(row)
        for e in row:
            edge_face_rows[e - 1].append(f)
            edge_orient[(e, f)] = seen[e]
    face_edges = CSR.from_lists(face_edge_rows)
    edge_faces = CSR.from_lists(edge_face_rows)

    solid_rows = [list(geo.sub_ids("face", "solid", s)) for s in range(1, ns + 1)]
    solid_faces = CSR.from_lists(solid_rows)
    fs_rows: list[list[int]] = [[] for _ in range(nf)]
    for s, row in enumerate(solid_rows, start=1):
        for f in row:
            fs_rows[f - 1].append(s)
    face_solids = CSR.from_lists(fs_rows)

    ev_rows = [list(geo.sub_ids("vertex", "edge", e)) for e in range(1, ne + 1)]
    edge_vertices = CSR.from_lists(ev_rows)
    ve_rows: list[list[int]] = [[] for _ in range(nv)]
    for e, row in enumerate(ev_rows, start=1):
        for v in row:
            ve_rows[v - 1].append(e)
    vertex_edges = CSR.from_lists(ve_rows)

    angle = np.full(ne, np.nan)
    convex = np.zeros(ne, np.int8)
    pa, pb, pe, pang, pconv = [], [], [], [], []
    degenerated = geo.edge_table.degenerated
    face_shapes = {}

    def unit(v):
        x, y, z = v.X(), v.Y(), v.Z()
        n = math.sqrt(x * x + y * y + z * z)
        return (x / n, y / n, z / n) if n > 0 else (0.0, 0.0, 0.0)

    for e in range(1, ne + 1):
        faces = edge_face_rows[e - 1]
        if len(faces) < 2 or degenerated[e - 1] or seam[e - 1]:
            continue
        edge = geo.shape_of("edge", e)
        c3 = BRepAdaptor_Curve(edge)
        t0, t1 = c3.FirstParameter(), c3.LastParameter()
        ts = [t0 + s * (t1 - t0) for s in SAMPLES]
        tans = []
        for t_ in ts:
            p, d = gp_Pnt(), gp_Vec()
            c3.D1(t_, p, d)
            tans.append((d.X(), d.Y(), d.Z()))
        normals = {}
        for f in faces:
            if f not in face_shapes:
                fs = geo.shape_of("face", f)
                face_shapes[f] = (fs, BRepGProp_Face(fs))
            fs, gpf = face_shapes[f]
            c2 = BRepAdaptor_Curve2d(edge, fs)
            ns = []
            for t_ in ts:
                uv = c2.Value(t_)
                p, v = gp_Pnt(), gp_Vec()
                gpf.Normal(uv.X(), uv.Y(), p, v)
                ns.append(unit(v))
            normals[f] = ns
        # every pair of faces on the edge (manifold: 1 pair; non-manifold/glued: several)
        worst_edge, conv_edge = 0.0, 0
        for a_i in range(len(faces)):
            for b_i in range(a_i + 1, len(faces)):
                f1, f2 = faces[a_i], faces[b_i]
                worst, votes = 0.0, 0.0
                for k in range(len(ts)):
                    n1, n2 = normals[f1][k], normals[f2][k]
                    dot = n1[0] * n2[0] + n1[1] * n2[1] + n1[2] * n2[2]
                    dev = math.degrees(math.acos(max(-1.0, min(1.0, dot))))
                    worst = max(worst, dev)
                    cx = n1[1] * n2[2] - n1[2] * n2[1]
                    cy = n1[2] * n2[0] - n1[0] * n2[2]
                    cz = n1[0] * n2[1] - n1[1] * n2[0]
                    tx, ty, tz = tans[k]
                    s_ = -1.0 if edge_orient[(e, f1)] else 1.0
                    votes += s_ * (cx * tx + cy * ty + cz * tz)
                conv = 0 if worst <= 1e-3 else (1 if votes > 0 else -1)
                pa += [f1, f2]
                pb += [f2, f1]
                pe += [e, e]
                pang += [worst, worst]
                pconv += [conv, conv]
                if len(faces) == 2:
                    worst_edge, conv_edge = worst, conv
        if len(faces) == 2:
            angle[e - 1] = worst_edge
            convex[e - 1] = conv_edge
    return Adjacency(face_edges, edge_faces, face_solids, solid_faces, edge_vertices, vertex_edges,
                     angle, convex, seam, np.asarray(pa, np.int64), np.asarray(pb, np.int64),
                     np.asarray(pe, np.int64), np.asarray(pang, float), np.asarray(pconv, np.int8))
