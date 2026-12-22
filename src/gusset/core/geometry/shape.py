"""Geometry: a B-rep (OCC ``TopoDS_Shape``) with stable 1-based entity IDs and cached properties.

IDs are the indices of OCC's indexed maps (``TopExp::MapShapes``) for one *revision* of the
shape. Any operation that changes the shape produces a new :class:`Geometry`; mapping IDs
between revisions is the job of the operation history (:mod:`gusset.core.history`).
"""

from __future__ import annotations

import os
import tempfile
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path

import numpy as np
from OCP.Bnd import Bnd_Box
from OCP.BRep import BRep_Builder, BRep_Tool
from OCP.BRepAdaptor import BRepAdaptor_Curve, BRepAdaptor_Surface
from OCP.BRepBndLib import BRepBndLib
from OCP.BRepGProp import BRepGProp, BRepGProp_Face
from OCP.BRepMesh import BRepMesh_IncrementalMesh
from OCP.BRepTools import BRepTools
from OCP.GeomAbs import GeomAbs_CurveType as CT
from OCP.GeomAbs import GeomAbs_SurfaceType as ST
from OCP.gp import gp_Pnt, gp_Vec
from OCP.GProp import GProp_GProps
from OCP.TopLoc import TopLoc_Location
from OCP.TopoDS import TopoDS_Shape

from ..sets import GEOMETRY_KINDS, EntitySet
from . import _occ

SURFACE_TYPES = {
    ST.GeomAbs_Plane: "plane",
    ST.GeomAbs_Cylinder: "cylinder",
    ST.GeomAbs_Cone: "cone",
    ST.GeomAbs_Sphere: "sphere",
    ST.GeomAbs_Torus: "torus",
    ST.GeomAbs_BezierSurface: "bezier",
    ST.GeomAbs_BSplineSurface: "bspline",
    ST.GeomAbs_SurfaceOfRevolution: "revolution",
    ST.GeomAbs_SurfaceOfExtrusion: "extrusion",
    ST.GeomAbs_OffsetSurface: "offset",
    ST.GeomAbs_OtherSurface: "other",
}
CURVE_TYPES = {
    CT.GeomAbs_Line: "line",
    CT.GeomAbs_Circle: "circle",
    CT.GeomAbs_Ellipse: "ellipse",
    CT.GeomAbs_Hyperbola: "hyperbola",
    CT.GeomAbs_Parabola: "parabola",
    CT.GeomAbs_BezierCurve: "bezier",
    CT.GeomAbs_BSplineCurve: "bspline",
    CT.GeomAbs_OffsetCurve: "offset",
    CT.GeomAbs_OtherCurve: "other",
}


def _xyz(p) -> list[float]:
    return [p.X(), p.Y(), p.Z()]


def _bbox(shape) -> np.ndarray:
    box = Bnd_Box()
    try:
        BRepBndLib.AddOptimal_s(shape, box, False, False)
    except Exception:  # pragma: no cover - fall back for exotic shapes
        BRepBndLib.Add_s(shape, box)
    if box.IsVoid():
        return np.full(6, np.nan)
    lo, hi = box.CornerMin(), box.CornerMax()
    return np.array([lo.X(), lo.Y(), lo.Z(), hi.X(), hi.Y(), hi.Z()])


def _bbox_sampled(face, n: int = 17) -> np.ndarray:
    """Box of a torus / sphere face from its surface sampled over its UV bounds (OCC's optimal box is
    slow on tori: 5-25 ms each, seconds on a pocketed panel). The UV rectangle holds the face, so the
    box is never too small; the margin covers the chord error between samples."""
    from OCP.BRepTools import BRepTools

    u0, u1, v0, v1 = BRepTools.UVBounds_s(face)
    ad = BRepAdaptor_Surface(face, True)
    us, vs = np.linspace(u0, u1, n), np.linspace(v0, v1, n)
    P = np.array([_xyz(ad.Value(u, v)) for u in us for v in vs])
    lo, hi = P.min(axis=0), P.max(axis=0)
    st = ad.GetType()
    r = 0.0
    if st == ST.GeomAbs_Torus:
        t = ad.Torus()
        r = t.MajorRadius() + t.MinorRadius()
    elif st == ST.GeomAbs_Sphere:
        r = ad.Sphere().Radius()
    step = max(abs(u1 - u0), abs(v1 - v0)) / (n - 1)
    pad = r * (1.0 - np.cos(min(step, np.pi) / 2)) + 1e-9 * max(float(np.linalg.norm(hi - lo)), 1.0)
    return np.r_[lo - pad, hi + pad]


def _revolved_circle(ad):
    """(major, minor, centre, axis) of a surface of revolution whose profile is a circle in a plane
    holding the axis (a torus; major 0: a sphere), else None."""
    try:
        c = ad.BasisCurve()
        ax = ad.AxeOfRevolution()
        a = np.array(_xyz(ax.Location()))
        u = np.array(_xyz(ax.Direction()))
        if c.GetType() == CT.GeomAbs_Circle:
            circ = c.Circle()
            cc = np.array(_xyz(circ.Location()))
            n = np.array(_xyz(circ.Axis().Direction()))
            rc = float(circ.Radius())
            tol = 1e-9 * max(rc, float(np.linalg.norm(cc - a)), 1.0)
            if abs(float(n @ u)) > 1e-9 or abs(float((a - cc) @ n)) > tol:
                return None  # the axis is not in the circle's plane
        elif c.GetType() in (CT.GeomAbs_BSplineCurve, CT.GeomAbs_BezierCurve):  # (a spline written for one)
            P = np.array([_xyz(c.Value(float(t))) for t in np.linspace(c.FirstParameter(), c.LastParameter(), 33)])
            v = P - a
            x = v @ u
            rad_ = v - np.outer(x, u)
            k = int(np.argmax(np.linalg.norm(rad_, axis=1)))
            if np.linalg.norm(rad_[k]) < 1e-12:
                return None
            e = rad_[k] / np.linalg.norm(rad_[k])
            n = np.cross(u, e)
            L = float(np.ptp(P, axis=0).max())
            if L <= 0 or np.abs(v @ n).max() > 1e-6 * L:
                return None  # not in one plane with the axis
            y = v @ e
            A = np.c_[x, y, np.ones_like(x)]
            D, E, F = np.linalg.lstsq(A, -(x * x + y * y), rcond=None)[0]
            cx, cy = -D / 2, -E / 2
            rc = float(np.sqrt(max(cx * cx + cy * cy - F, 0.0)))
            if rc <= 0 or np.abs(np.hypot(x - cx, y - cy) - rc).max() > 1e-6 * max(rc, L):
                return None
            cc = a + cx * u + cy * e
            tol = 1e-9 * max(rc, abs(cy), 1.0)
        else:
            return None
    except Exception:  # noqa: BLE001
        return None
    foot = a + float((cc - a) @ u) * u
    major = float(np.linalg.norm(cc - foot))
    return (major if major > tol else 0.0), rc, foot.tolist(), u.tolist()


def interior_uv(face, tries: int = 64) -> tuple[float, float] | None:
    """A (u, v) strictly inside a face (not in a hole, not on the boundary).

    Tessellation-free (OCC's mesher is very slow on faces with thousands of inner wires):
    UV-box centre, then points stepped inward from edge midpoints, then a quasi-random UV
    scan; every candidate is checked with ``BRepClass_FaceClassifier``.
    """
    from OCP.BRepAdaptor import BRepAdaptor_Curve2d
    from OCP.BRepClass import BRepClass_FaceClassifier
    from OCP.gp import gp_Pnt2d, gp_Vec2d
    from OCP.TopAbs import TopAbs_EDGE, TopAbs_IN
    from OCP.TopExp import TopExp_Explorer

    umin, umax, vmin, vmax = BRepTools.UVBounds_s(face)
    du, dv = umax - umin, vmax - vmin
    tol = 1e-9 * max(abs(du), abs(dv), 1e-12)

    def inside(u, v):
        return BRepClass_FaceClassifier(face, gp_Pnt2d(u, v), tol).State() == TopAbs_IN

    if inside(0.5 * (umin + umax), 0.5 * (vmin + vmax)):
        return (0.5 * (umin + umax), 0.5 * (vmin + vmax))
    exp = TopExp_Explorer(face, TopAbs_EDGE)
    n_edges = 0
    while exp.More() and n_edges < 8:
        edge = _occ.to_edge(exp.Current())
        exp.Next()
        n_edges += 1
        try:
            c2 = BRepAdaptor_Curve2d(edge, face)
        except Exception:  # pragma: no cover
            continue
        tm = 0.5 * (c2.FirstParameter() + c2.LastParameter())
        p, d = gp_Pnt2d(), gp_Vec2d()
        c2.D1(tm, p, d)
        nlen = (d.X() ** 2 + d.Y() ** 2) ** 0.5
        if nlen == 0:
            continue
        nx, ny = -d.Y() / nlen, d.X() / nlen
        for eps in (1e-2, 1e-3, 1e-4):
            step = eps * max(du, dv)
            for s in (1.0, -1.0):
                u, v = p.X() + s * step * nx, p.Y() + s * step * ny
                if inside(u, v):
                    return (u, v)
    for k in range(1, tries + 1):  # quasi-random scan
        a = (k * 0.6180339887498949) % 1.0
        b = (k * 0.7548776662466927) % 1.0
        u, v = umin + a * du, vmin + b * dv
        if inside(u, v):
            return (u, v)
    return None


@dataclass
class FaceTable:
    type: np.ndarray  # (n,) str
    area: np.ndarray
    centroid: np.ndarray  # (n,3) centre of area
    point: np.ndarray  # (n,3) a point guaranteed on the face (interior)
    normal: np.ndarray  # (n,3) outward unit normal at `point` (face orientation applied)
    bbox: np.ndarray  # (n,6) xmin ymin zmin xmax ymax zmax
    radius: np.ndarray  # cylinder/sphere/cone(ref)/torus(major) radius, else nan
    radius2: np.ndarray  # torus minor radius, else nan
    half_angle: np.ndarray  # cone semi-angle [deg], else nan
    axis_origin: np.ndarray  # (n,3) location of axis (cyl/cone/sph/torus) or plane origin
    axis_dir: np.ndarray  # (n,3) axis direction; for planes the oriented plane normal
    reversed: np.ndarray  # (n,) bool face orientation reversed w.r.t. its surface


@dataclass
class EdgeTable:
    type: np.ndarray
    length: np.ndarray
    midpoint: np.ndarray
    bbox: np.ndarray
    radius: np.ndarray  # circle radius else nan
    center: np.ndarray  # circle centre else nan
    axis_dir: np.ndarray  # circle axis / line direction
    degenerated: np.ndarray


@dataclass
class Tessellation:
    points: np.ndarray  # (m,3)
    triangles: np.ndarray  # (k,3) indices into points
    face_of_triangle: np.ndarray  # (k,) 1-based face ids
    deflection: float


class Geometry:
    """Immutable B-rep wrapper with 1-based entity IDs per kind."""

    def __init__(self, shape: TopoDS_Shape, name: str | None = None, length_unit: str = "mm"):
        if not isinstance(shape, TopoDS_Shape):
            shape = getattr(shape, "wrapped", shape)
        if not isinstance(shape, TopoDS_Shape) or shape.IsNull():
            raise TypeError("Geometry needs a non-null OCC TopoDS_Shape (or object with .wrapped)")
        self.shape = shape
        self.name = name
        self.length_unit = length_unit
        self._maps: dict[str, object] = {}
        self._tess: Tessellation | None = None
        self.revision = 0  # bumped by history when a new revision is derived

    # ---- construction / IO --------------------------------------------------------
    @classmethod
    def from_any(cls, src, name: str | None = None) -> Geometry:
        if isinstance(src, Geometry):
            return src
        if isinstance(src, (str, os.PathLike)):
            p = Path(src)
            suf = p.suffix.lower()
            if suf in (".step", ".stp"):
                return cls.from_step(p, name)
            if suf in (".brep", ".brp"):
                return cls.from_brep(p, name)
            raise ValueError(f"unsupported CAD file type {suf!r} (STEP and BREP supported)")
        return cls(src, name=name)

    @classmethod
    def from_step(cls, path, name: str | None = None, cache: bool | None = None) -> Geometry:
        """Read a STEP file (lengths in mm).

        Translating STEP is slow (20 s for a 2000-hole plate); the result is cached as BREP keyed by the
        file's content, so re-running a script or a batch on the same file reads it in a fraction of that.
        ``cache=False`` or ``GUSSET_STEP_CACHE=0`` turns it off; ``GUSSET_CACHE`` moves it (``~/.cache/gusset``).
        """
        from OCP.IFSelect import IFSelect_RetDone
        from OCP.STEPControl import STEPControl_Reader

        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(path)
        hit = _step_cache(path, cache)
        if hit is not None and hit.exists():
            try:
                g = cls.from_brep(hit, name=name or path.stem)
                os.utime(hit)  # most recently used
                return g
            except OSError:
                hit.unlink(missing_ok=True)
        reader = STEPControl_Reader()
        if reader.ReadFile(str(path)) != IFSelect_RetDone:
            raise OSError(f"failed to read STEP file {path}")
        reader.TransferRoots()
        shape = reader.OneShape()
        if shape.IsNull():
            raise OSError(f"STEP file {path} contains no shape")
        # OCC converts STEP lengths to millimetres by default.
        g = cls(shape, name=name or path.stem, length_unit="mm")
        if hit is not None:
            _step_cache_put(g, hit)
        return g

    @classmethod
    def from_brep(cls, path, name: str | None = None, length_unit: str = "mm") -> Geometry:
        shape = TopoDS_Shape()
        if not BRepTools.Read_s(shape, str(path), BRep_Builder()):
            raise OSError(f"failed to read BREP file {path}")
        return cls(shape, name=name or Path(path).stem, length_unit=length_unit)

    @classmethod
    def from_brep_string(cls, text: str, name: str | None = None, length_unit: str = "mm"):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "g.brep"
            p.write_text(text)
            return cls.from_brep(p, name=name, length_unit=length_unit)

    def write_brep(self, path, triangles: bool = False) -> Path:
        """Write OCC BREP. Viewer tessellation is left out unless ``triangles=True``."""
        from OCP.TopTools import TopTools_FormatVersion

        path = Path(path)
        ver = getattr(TopTools_FormatVersion, "TopTools_FormatVersion_VERSION_3",
                      getattr(TopTools_FormatVersion, "TopTools_FormatVersion_CURRENT", None))
        ok = BRepTools.Write_s(self.shape, str(path), triangles, False, ver)
        if not ok:
            raise OSError(f"failed to write {path}")
        return path

    def to_brep_string(self) -> str:
        with tempfile.TemporaryDirectory() as d:
            p = self.write_brep(Path(d) / "g.brep")
            return p.read_text()

    def write_step(self, path) -> Path:
        from OCP.Interface import Interface_Static
        from OCP.STEPControl import STEPControl_AsIs, STEPControl_Writer

        path = Path(path)
        Interface_Static.SetCVal_s("write.step.unit", "MM")
        w = STEPControl_Writer()
        w.Transfer(self.shape, STEPControl_AsIs)
        if w.Write(str(path)) != 1:  # IFSelect_RetDone
            raise OSError(f"failed to write {path}")
        return path

    def scaled(self, factor: float, length_unit: str) -> Geometry:
        from OCP.BRepBuilderAPI import BRepBuilderAPI_Transform
        from OCP.gp import gp_Trsf

        t = gp_Trsf()
        t.SetScale(gp_Pnt(0, 0, 0), float(factor))
        new = BRepBuilderAPI_Transform(self.shape, t, True).Shape()
        return Geometry(new, name=self.name, length_unit=length_unit)

    # ---- topology -----------------------------------------------------------------
    def _map(self, kind: str):
        if kind not in self._maps:
            self._maps[kind] = _occ.indexed_map(self.shape, kind)
        return self._maps[kind]

    def count(self, kind: str) -> int:
        return self._map(kind).Extent()

    @property
    def n_solids(self) -> int:
        return self.count("solid")

    @property
    def n_faces(self) -> int:
        return self.count("face")

    @property
    def n_edges(self) -> int:
        return self.count("edge")

    @property
    def n_vertices(self) -> int:
        return self.count("vertex")

    def shape_of(self, kind: str, id: int):  # noqa: A002
        n = self.count(kind)
        if not 1 <= id <= n:
            raise IndexError(f"{kind} id {id} out of range 1..{n}")
        return _occ.DOWNCAST[kind](self._map(kind).FindKey(int(id)))

    def id_of(self, kind: str, sub_shape) -> int:
        """1-based ID of a sub-shape (orientation-insensitive), 0 if not part of this geometry."""
        return int(self._map(kind).FindIndex(sub_shape))

    def all(self, kind: str) -> EntitySet:
        if kind not in GEOMETRY_KINDS:
            raise ValueError(f"kind must be one of {GEOMETRY_KINDS}")
        return EntitySet(kind, np.arange(1, self.count(kind) + 1), owner=self)

    def sub_ids(self, kind: str, of_kind: str, of_id: int) -> np.ndarray:
        """IDs of all ``kind`` sub-shapes contained in entity (``of_kind``, ``of_id``)."""
        sub = _occ.indexed_map(self.shape_of(of_kind, of_id), kind)
        return np.array(sorted(self.id_of(kind, sub.FindKey(i)) for i in range(1, sub.Extent() + 1)),
                        dtype=np.int64)

    # ---- global properties ----------------------------------------------------------
    def volume(self, rel_tol: float | None = None) -> float:
        """Total volume (cached: the wrapped shape never changes). OCC's default integration is off by
        up to ~1e-5 (relative) on curved intersections (a cross-drilled shaft); ``rel_tol`` integrates
        adaptively to that relative error instead (about 3x slower)."""
        if rel_tol is not None:
            p = GProp_GProps()
            BRepGProp.VolumeProperties_s(self.shape, p, float(rel_tol), False)
            return p.Mass()
        v = self.__dict__.get("_vol")
        if v is None:
            p = GProp_GProps()
            BRepGProp.VolumeProperties_s(self.shape, p)
            v = self.__dict__["_vol"] = p.Mass()
        return v

    def inertia_frame(self) -> tuple[np.ndarray, np.ndarray]:
        """(centre of mass, 3x3 volume inertia matrix about it), unit density (cached)."""
        v = self.__dict__.get("_inertia")
        if v is None:
            p = GProp_GProps()
            BRepGProp.VolumeProperties_s(self.shape, p)
            c, M = p.CentreOfMass(), p.MatrixOfInertia()
            self.__dict__.setdefault("_vol", p.Mass())
            v = self.__dict__["_inertia"] = (np.array([c.X(), c.Y(), c.Z()]),
                                             np.array([[M.Value(i, j) for j in (1, 2, 3)] for i in (1, 2, 3)]))
        return v

    def area(self) -> float:
        """Total surface area (cached)."""
        v = self.__dict__.get("_area")
        if v is None:
            p = GProp_GProps()
            BRepGProp.SurfaceProperties_s(self.shape, p)
            v = self.__dict__["_area"] = p.Mass()
        return v

    def bounding_box(self) -> np.ndarray:
        bb = self.__dict__.get("_bb")
        if bb is None:
            if self.n_faces and self.n_faces > 50:  # the union of the face boxes: OCC's optimal box of a
                fb = self.face_table.bbox             # whole pocketed panel takes seconds (its tori)
                fb = fb[np.isfinite(fb).all(axis=1)]
                bb = np.r_[fb[:, :3].min(axis=0), fb[:, 3:].max(axis=0)] if len(fb) else _bbox(self.shape)
            else:
                bb = _bbox(self.shape)
            self.__dict__["_bb"] = bb
        return bb.copy()

    @cached_property
    def size(self) -> float:
        """Bounding-box diagonal — the characteristic length used for tolerances (cached: the
        wrapped shape never changes)."""
        b = self.bounding_box()
        return float(np.linalg.norm(b[3:] - b[:3]))

    def solid_volumes(self) -> np.ndarray:
        out = np.empty(self.n_solids)
        for i in range(1, self.n_solids + 1):
            p = GProp_GProps()
            BRepGProp.VolumeProperties_s(self.shape_of("solid", i), p)
            out[i - 1] = p.Mass()
        return out

    # ---- tessellation -------------------------------------------------------------
    def tessellation(self, deflection: float | None = None, angular: float = 0.35) -> Tessellation:
        if deflection is None:
            deflection = 1e-3 * self.size
        if self._tess is not None and self._tess.deflection <= deflection:
            return self._tess
        BRepMesh_IncrementalMesh(self.shape, deflection, False, angular, True)
        pts, tris, fid = [], [], []
        offset = 0
        for i in range(1, self.n_faces + 1):
            f = self.shape_of("face", i)
            loc = TopLoc_Location()
            t = BRep_Tool.Triangulation_s(f, loc)
            if t is None:
                continue
            trsf = None if loc.IsIdentity() else loc.Transformation()
            nn = t.NbNodes()
            P = np.empty((nn, 3))
            for k in range(1, nn + 1):
                p = t.Node(k)
                if trsf is not None:
                    p = p.Transformed(trsf)
                P[k - 1] = (p.X(), p.Y(), p.Z())
            T = np.array([t.Triangle(k).Get() for k in range(1, t.NbTriangles() + 1)],
                         dtype=np.int64).reshape(-1, 3) - 1
            if f.Orientation() == _occ.TopAbs_REVERSED:
                T = T[:, [0, 2, 1]]
            pts.append(P)
            tris.append(T + offset)
            fid.append(np.full(len(T), i, np.int64))
            offset += nn
        self._tess = Tessellation(
            np.vstack(pts) if pts else np.empty((0, 3)),
            np.vstack(tris) if tris else np.empty((0, 3), np.int64),
            np.concatenate(fid) if fid else np.empty(0, np.int64),
            deflection,
        )
        return self._tess

    def edge_polylines(self, n_max: int = 64) -> list[np.ndarray]:
        out = []
        tab = self.edge_table
        for i in range(1, self.n_edges + 1):
            if tab.degenerated[i - 1]:
                out.append(np.empty((0, 3)))
                continue
            c = BRepAdaptor_Curve(self.shape_of("edge", i))
            n = 2 if tab.type[i - 1] == "line" else n_max
            ts = np.linspace(c.FirstParameter(), c.LastParameter(), n)
            out.append(np.array([_xyz(c.Value(t)) for t in ts]))
        return out

    # ---- per-entity property tables -----------------------------------------------
    @cached_property
    def face_table(self) -> FaceTable:
        n = self.n_faces
        typ = np.empty(n, dtype=object)
        area = np.empty(n)
        cen = np.empty((n, 3))
        pnt = np.full((n, 3), np.nan)
        nor = np.full((n, 3), np.nan)
        bbox = np.empty((n, 6))
        rad = np.full(n, np.nan)
        rad2 = np.full(n, np.nan)
        half = np.full(n, np.nan)
        ax_o = np.full((n, 3), np.nan)
        ax_d = np.full((n, 3), np.nan)
        rev = np.zeros(n, bool)
        for i in range(1, n + 1):
            f = self.shape_of("face", i)
            rev[i - 1] = f.Orientation() == _occ.TopAbs_REVERSED
            ad = BRepAdaptor_Surface(f, True)
            st = SURFACE_TYPES.get(ad.GetType(), "other")
            typ[i - 1] = st
            gp = GProp_GProps()
            BRepGProp.SurfaceProperties_s(f, gp)
            area[i - 1] = gp.Mass()
            cen[i - 1] = _xyz(gp.CentreOfMass())
            bbox[i - 1] = _bbox_sampled(f) if st in ("torus", "sphere") else _bbox(f)
            if st == "plane":
                pl = ad.Plane()
                d = pl.Axis().Direction()
                s = -1.0 if rev[i - 1] else 1.0
                ax_d[i - 1] = [s * d.X(), s * d.Y(), s * d.Z()]
                ax_o[i - 1] = _xyz(pl.Location())
            elif st == "cylinder":
                c = ad.Cylinder()
                rad[i - 1] = c.Radius()
                ax_o[i - 1] = _xyz(c.Axis().Location())
                ax_d[i - 1] = _xyz(c.Axis().Direction())
            elif st == "cone":
                c = ad.Cone()
                rad[i - 1] = c.RefRadius()
                half[i - 1] = np.degrees(c.SemiAngle())
                ax_o[i - 1] = _xyz(c.Axis().Location())
                ax_d[i - 1] = _xyz(c.Axis().Direction())
            elif st == "sphere":
                s_ = ad.Sphere()
                rad[i - 1] = s_.Radius()
                ax_o[i - 1] = _xyz(s_.Location())
                ax_d[i - 1] = _xyz(s_.Position().Direction())
            elif st == "torus":
                t_ = ad.Torus()
                rad[i - 1] = t_.MajorRadius()
                rad2[i - 1] = t_.MinorRadius()
                ax_o[i - 1] = _xyz(t_.Axis().Location())
                ax_d[i - 1] = _xyz(t_.Axis().Direction())
            elif st == "revolution":  # a circle revolved about an axis in its plane is a torus (STEP
                tor = _revolved_circle(ad)  # writes a spindle torus, minor > major, this way)
                if tor is not None:
                    typ[i - 1] = "torus" if tor[0] > 0 else "sphere"
                    rad[i - 1] = tor[0] if tor[0] > 0 else tor[1]
                    rad2[i - 1] = tor[1] if tor[0] > 0 else np.nan
                    ax_o[i - 1], ax_d[i - 1] = tor[2], tor[3]
            # interior point + oriented normal
            uv = interior_uv(f)
            if uv is not None:
                p, v = gp_Pnt(), gp_Vec()
                BRepGProp_Face(f).Normal(uv[0], uv[1], p, v)
                pnt[i - 1] = _xyz(p)
                mag = v.Magnitude()
                if mag > 0:
                    nor[i - 1] = [v.X() / mag, v.Y() / mag, v.Z() / mag]
        return FaceTable(typ, area, cen, pnt, nor, bbox, rad, rad2, half, ax_o, ax_d, rev)

    @cached_property
    def edge_table(self) -> EdgeTable:
        n = self.n_edges
        typ = np.empty(n, dtype=object)
        length = np.zeros(n)
        mid = np.full((n, 3), np.nan)
        bbox = np.full((n, 6), np.nan)
        rad = np.full(n, np.nan)
        cen = np.full((n, 3), np.nan)
        axd = np.full((n, 3), np.nan)
        deg = np.zeros(n, bool)
        for i in range(1, n + 1):
            e = self.shape_of("edge", i)
            deg[i - 1] = BRep_Tool.Degenerated_s(e)
            if deg[i - 1]:
                typ[i - 1] = "degenerated"
                continue
            c = BRepAdaptor_Curve(e)
            ct = CURVE_TYPES.get(c.GetType(), "other")
            typ[i - 1] = ct
            gp = GProp_GProps()
            BRepGProp.LinearProperties_s(e, gp)
            length[i - 1] = gp.Mass()
            mid[i - 1] = _xyz(c.Value(0.5 * (c.FirstParameter() + c.LastParameter())))
            bbox[i - 1] = _bbox(e)
            if ct == "circle":
                ci = c.Circle()
                rad[i - 1] = ci.Radius()
                cen[i - 1] = _xyz(ci.Location())
                axd[i - 1] = _xyz(ci.Axis().Direction())
            elif ct == "line":
                d = c.Line().Direction()
                axd[i - 1] = [d.X(), d.Y(), d.Z()]
        return EdgeTable(typ, length, mid, bbox, rad, cen, axd, deg)

    def build_index(self) -> dict[str, float]:
        """Build every per-revision index up front (tables, adjacency, similarity signatures).

        Queries build what they need lazily; call this to pay the cost once, e.g. before
        interactive picking. Returns seconds spent per index.
        """
        import time

        from ..select import signatures

        out = {}
        for name, fn in (("face_table", lambda: self.face_table), ("edge_table", lambda: self.edge_table),
                         ("adjacency", lambda: self.adjacency),
                         ("signatures", lambda: signatures(self, "face"))):
            t = time.perf_counter()
            fn()
            out[name] = time.perf_counter() - t
        return out

    @cached_property
    def adjacency(self):
        """Face/edge/solid/vertex adjacency with dihedral angles (built once, cached)."""
        from ..topology import build_adjacency

        return build_adjacency(self)

    @cached_property
    def vertex_xyz(self) -> np.ndarray:
        n = self.n_vertices
        out = np.empty((n, 3))
        for i in range(1, n + 1):
            out[i - 1] = _xyz(BRep_Tool.Pnt_s(self.shape_of("vertex", i)))
        return out

    # ---- selections ---------------------------------------------------------------
    @property
    def faces(self):
        """All faces as a query :class:`~gusset.core.select.Selection`."""
        from ..select import all_of

        return all_of(self, "face")

    @property
    def edges(self):
        from ..select import all_of

        return all_of(self, "edge")

    @property
    def vertices(self):
        from ..select import all_of

        return all_of(self, "vertex")

    @property
    def solids(self):
        from ..select import all_of

        return all_of(self, "solid")

    def select(self, kind: str, ids):
        """Selection from explicit IDs (not replayable on other revisions)."""
        from ..select import select_ids

        return select_ids(self, kind, ids)

    def select_at(self, kind: str, points, tol: float | None = None, missing: str = "warn", outermost=None,
                  like=None, frame=None):
        """The entities at ``points`` (one point per entity, e.g. a face's interior point): a picked
        selection that does not depend on the CAD file's entity order (generated scripts use it).
        ``frame``: the points are in a recorded part's coordinates (``X = gs.recorded_frame(...)``).
        ``like``: what each picked face was (``select.face_signature``) - another kind of face at the
        point is not taken, a face split in pieces is taken whole, a changed area is warned.
        ``outermost``: the picked faces were the part's outermost faces facing this direction - if they
        moved (a longer or thicker part), the outermost faces facing it now are taken."""
        from ..select import entities_at

        return entities_at(self, kind, points, tol, missing, outermost=outermost, like=like, frame=frame)

    def outermost_faces(self, direction, tol: float | None = None):
        """Planar faces facing ``direction`` on the part's extreme plane that way (end face, bottom)."""
        from ..select import outermost_faces

        return outermost_faces(self, direction, tol)

    def face_at(self, point, tol: float | None = None, like=None, frame=None, outermost=None):
        """Face(s) through ``point`` (closest within ``tol``, default 2e-3 x size). ``like``: the
        recorded :func:`~gusset.core.select.face_signature` (s) - only a face of that kind is taken
        (scripts); ``frame``: maps the recorded point and directions (a script's ``X``)."""
        from ..select import entity_at

        return entity_at(self, "face", point, tol, like=like, frame=frame, outermost=outermost)

    def edge_at(self, point, tol: float | None = None):
        from ..select import entity_at

        return entity_at(self, "edge", point, tol)

    def vertex_at(self, point, tol: float | None = None):
        from ..select import entity_at

        return entity_at(self, "vertex", point, tol)

    def solid_at(self, point, tol: float | None = None):
        from ..select import entity_at

        return entity_at(self, "solid", point, tol)

    # ---- convenience --------------------------------------------------------------
    @property
    def features(self):
        """Feature recognisers for this revision (holes, fillets, chamfers, small geometry)."""
        f = getattr(self, "_features", None)
        if f is None:
            from ..features import FeatureFinder

            f = self._features = FeatureFinder(self)
        return f

    def summary(self) -> dict:
        return {
            "name": self.name,
            "solids": self.n_solids,
            "faces": self.n_faces,
            "edges": self.n_edges,
            "vertices": self.n_vertices,
            "volume": self.volume(),
            "length_unit": self.length_unit,
        }

    def __repr__(self) -> str:
        return (f"<Geometry {self.name!r} solids={self.n_solids} faces={self.n_faces} "
                f"edges={self.n_edges} vertices={self.n_vertices} [{self.length_unit}]>")


STEP_CACHE_FILES = 200  # translated STEP files kept in the cache (least recently used dropped)


def _step_cache(path: Path, cache: bool | None) -> Path | None:
    """Cache file for a STEP file's translation, or None when caching is off."""
    import hashlib

    if cache is None:
        cache = os.environ.get("GUSSET_STEP_CACHE", "1").lower() not in ("0", "false", "no", "off")
    if not cache:
        return None
    root = os.environ.get("GUSSET_CACHE") or os.path.join(
        os.environ.get("XDG_CACHE_HOME") or os.path.join(os.path.expanduser("~"), ".cache"), "gusset")
    import OCP

    occ = "occ" + str(getattr(OCP, "__version__", "")).replace(".", "_")  # a new OCC may translate differently
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 22), b""):
            h.update(chunk)
    return Path(root) / "step" / f"{h.hexdigest()[:40]}-{occ}-v1.brep"


def _step_cache_put(g: Geometry, hit: Path) -> None:
    try:
        hit.parent.mkdir(parents=True, exist_ok=True)
        tmp = hit.with_suffix(f".{os.getpid()}.tmp")
        g.write_brep(tmp)
        os.replace(tmp, hit)
        old = sorted(hit.parent.glob("*.brep"), key=lambda q: q.stat().st_mtime)
        for q in old[:-STEP_CACHE_FILES]:
            q.unlink(missing_ok=True)
    except OSError:  # a read-only or full disk only costs the speed-up
        pass
