"""Midsurface extraction: solid plate/shell parts -> a conformal shell surface with thicknesses.

Algorithm (planar plates, coaxial cylindrical walls, and offset-surface walls: drafted cones, tori,
spheres, freeform):

1. **Pairs** - two faces of one solid with opposite outward normals (parallel planes, coaxial
   cylinders, or one surface the offset of the other), facing each other *through material* (the
   point midway between them is inside the solid), at distance t <= ``max_thickness`` (default:
   half the smaller face's size). The mid face of a pair is their overlap, moved to mid-thickness
   (cylinders: built analytically on the common axis, never split at a seam).
2. **Chunks** - a pair whose overlap is not plate-like (sqrt(area) < 4 t: boss walls, standoffs,
   counterbore floors, lugs) is left out *before* extraction (``report["excluded_chunky"]``, with
   the material it stands for; ``keep_chunky=`` overrides). Extended, such a pair became a tube stub
   that punched holes in the plate it sits under.
3. **Steps** - plane pairs that share a face and differ in thickness (a lip or pad on one side, a
   pocket floor) are one stepped plate: one reference plane (the thinnest pair's mid plane by
   default, ``step_reference=``) split at the regions' outlines, each region with its thickness and
   an ``offset`` (material mid-plane relative to the reference, along the mid face normal).
4. **Extend** every mid face in its own surface by ``extension`` (default 2 t_max + the largest
   fillet radius) so that plates meeting at an L, T or cross reach each other's mid-surface. A side
   that continues tangentially into another mid face (wall - corner radius - wall) is not extended:
   the chain is closed there already, and tangent face/face intersections are the weakest case
   for OCC Booleans.
5. **Trim** the extended faces to their own body's solid (``connect="merge"``: to the bodies they
   touch, fused - junctions between parts at their mid planes) and split them against each other,
   one Boolean per body, which makes the junctions conformal.
6. **Keep** the pieces that overlap their own original mid face, plus the pieces of the same face
   joined to them across edges no other plate's own piece runs along (a disc cut out only by a
   discarded extension); an *overhang* - beyond a junction, on the far side of the other plate's mid
   surface and within its half thickness - is never kept.
7. **Check** the result: per pair the area of its own mid face missing from the shell, free mid
   edges with material beyond them (false holes, cracks), and per body the shell / solid mass ratio
   (``report["checks"]``, ``report["bodies"]``, warnings).

The result keeps for every face its thickness, offset and the solid faces it came from, so loads
and supports defined on the solid can be mapped (``MidsurfaceResult.map``). Faces that found no
partner are reported in ``unpaired`` (fillets, side faces and the like are expected there).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from .geometry.shape import Geometry
from .select import Selection

CHUNKY_RATIO = 4.0  # a pair whose overlap extent sqrt(area) is below 4 t is a chunk, not a plate
OFFSET_KINDS = ("cone", "torus", "sphere", "bspline", "bezier", "revolution", "extrusion", "offset", "other")


class MidsurfaceError(RuntimeError):
    pass


@dataclass
class Pair:
    a: int
    b: int
    thickness: float
    kind: str  # plane | cylinder | cone | torus | sphere | offset (freeform offset surfaces)
    mid: object = field(repr=False, default=None)  # TopoDS_Face (or compound) at mid-thickness
    area: float = 0.0

    @property
    def faces(self) -> tuple[int, int]:
        return (self.a, self.b)

    @property
    def extent(self) -> float:
        """Square root of the overlap area: the plate's in-plane size."""
        return float(np.sqrt(max(self.area, 0.0)))

    @property
    def chunky(self) -> bool:
        """Thick compared with its extent (boss wall, standoff, counterbore floor): not a plate."""
        return self.extent < CHUNKY_RATIO * self.thickness


class OrientedFaces(Selection):
    """Face selection that knows which of its faces are *flipped* relative to the solid faces they
    stand for (mid faces of the pairs of a midsurface map). ``Problem.pressure`` honours it."""

    __slots__ = ("flipped", "mixed")

    def __init__(self, geometry, ids=(), flipped=(), recipe=None, name=None):
        super().__init__(geometry, "face", ids, recipe, name)
        self.flipped = tuple(sorted(int(f) for f in flipped))
        self.mixed = ()


@dataclass
class Mapped:
    """Result of :meth:`MidsurfaceResult.map`: ``faces`` (oriented), ``edges``, and the solid faces
    it came from. Unpacks as ``faces, edges``."""

    faces: OrientedFaces
    edges: Selection
    solid_faces: list[int]
    near: tuple[int, ...] = ()  # edges that stand for a face by lying close to it, not on it (a counterbore wall)

    def __iter__(self):
        yield self.faces
        yield self.edges

    def __getitem__(self, i: int):
        return (self.faces, self.edges)[i]

    @property
    def parts(self) -> list[Selection]:
        return [x for x in (self.faces, self.edges) if len(x)]

    def __len__(self) -> int:
        return len(self.faces) + len(self.edges)

    def __repr__(self) -> str:
        fl = f", {len(self.faces.flipped)} flipped" if self.faces.flipped else ""
        sf = self.solid_faces
        src = f"{sf[:6]}".rstrip("]") + (f", ... {len(sf) - 6} more]" if len(sf) > 6 else "]")
        return f"<Mapped {len(self.faces)} faces{fl}, {len(self.edges)} edges from {len(sf)} solid faces {src}>"


@dataclass
class MidsurfaceResult:
    geometry: Geometry
    thickness: dict[int, float]  # mid face id -> thickness
    source: dict[int, list[int]]  # mid face id -> solid faces of its pair(s)
    pairs: list[Pair]
    unpaired: Selection  # solid faces without a partner
    solid: Geometry
    warnings: list[str] = field(default_factory=list)
    report: dict = field(default_factory=dict)
    offset: dict[int, float] = field(default_factory=dict)  # mid face id -> offset (nonzero only)
    excluded: list[Pair] = field(default_factory=list)  # pairs left out (chunky, exclude_pairs)
    dropped: list = field(default_factory=list, repr=False)  # (pair index, TopoDS_Face) pieces not kept
    options: dict = field(default_factory=dict, repr=False)  # extract() arguments, for rerun()

    def thickness_groups(self, rel_tol: float = 1e-3) -> dict[float, Selection]:
        """{thickness: faces} with thicknesses equal within ``rel_tol`` grouped together."""
        out: dict[float, list[int]] = {}
        for f, t in sorted(self.thickness.items()):
            key = next((k for k in out if abs(k - t) <= rel_tol * max(k, t)), t)
            out.setdefault(key, []).append(f)
        return {k: Selection(self.geometry, "face", v, None) for k, v in out.items()}

    def section_groups(self, rel_tol: float = 1e-3) -> dict[tuple[float, float], Selection]:
        """{(thickness, offset): faces} - one shell section each (offset along the mid face normal)."""
        out: dict[tuple[float, float], list[int]] = {}
        for f, t in sorted(self.thickness.items()):
            o = float(self.offset.get(f, 0.0))
            key = next((k for k in out if abs(k[0] - t) <= rel_tol * max(k[0], t)
                        and abs(k[1] - o) <= rel_tol * max(k[0], t)), (t, o))
            out.setdefault(key, []).append(f)
        return {k: Selection(self.geometry, "face", v, None) for k, v in out.items()}

    def map(self, solid_faces) -> Mapped:
        """Shell entities standing for the given solid faces: mid faces of the pairs they belong to
        (oriented: ``.faces.flipped`` are mid faces whose normal points opposite to the solid face's
        outward normal, so a pressure keeps its direction) and mid edges lying on the remaining
        faces (plate sides, hole bores) with their whole length. A face with no edge on it (a counterbore's
        wall and floor, a pocket's wall, a fillet) gets the edges that run within half the local plate
        thickness of it all along; those are listed in ``.near``. Unpacks as ``faces, edges``; pass the whole result to
        ``Problem.fix / pressure / couplings``."""
        from .ops import _point_face_distance, face_normal_at

        geo = self.geometry
        want_all = {int(f) for f in solid_faces.ids}
        faces = sorted(f for f, src in self.source.items() if want_all & set(src))
        paired = {f for p in self.pairs for f in (p.a, p.b)}
        want = want_all - paired  # a pair face is represented by its mid face, not by edges
        tol = 1e-6 * max(self.solid.size, 1.0)
        et = geo.edge_table
        edges: set[int] = set()
        near: set[int] = set()
        if want:  # KD-tree on mid-edge midpoints, then exact distances from points along the edge
            from scipy.spatial import cKDTree

            mids = np.nan_to_num(et.midpoint, nan=np.inf)
            ok = np.isfinite(mids).all(axis=1)
            idx = np.flatnonzero(ok)
            tree = cKDTree(mids[ok]) if len(idx) else None
            sb = self.solid.face_table.bbox
            ga = geo.adjacency
            lines = None

            def reaches(e):
                """(on, near) distances for edge ``e``, from the plates that meet there: a trimmed mid face
                ends on the solid's side faces; a stepped region's reference plane may lie outside its
                material, |offset| - t/2 past the end of its side faces."""
                on = by = 0.0
                for mf in ga.edge_faces.row(e):
                    t_, o_ = self.thickness.get(int(mf), 0.0), abs(self.offset.get(int(mf), 0.0))
                    on, by = max(on, o_ - 0.5 * t_), max(by, 0.5 * t_ + o_)
                return on + tol, by + tol

            def along(e):
                """Points of the edge: midpoint first, its ends and up to six more between."""
                nonlocal lines
                if lines is None:
                    lines = geo.edge_polylines()
                pl = np.asarray(lines[e - 1], float).reshape(-1, 3)
                pick = np.unique(np.linspace(0, len(pl) - 1, min(len(pl), 8)).astype(int)) if len(pl) else []
                return np.vstack([et.midpoint[e - 1][None], pl[pick]])

            reach = max((reaches(e)[1] for e in range(1, geo.n_edges + 1)), default=tol)
            # an edge stands for a solid face of its own body only (stacked parts touch: a hole edge of
            # the plate above is within reach of the bore below)
            so = _solid_of(self.solid) if self.solid.n_solids > 1 else None
            body_of_mid = {}
            if so is not None:
                for mf, src in self.source.items():
                    body_of_mid[mf] = {so.get(int(x)) for x in src}
            for f in sorted(want):
                if tree is None:
                    break
                lo, hi = sb[f - 1, :3], sb[f - 1, 3:]
                c, rad = 0.5 * (lo + hi), 0.5 * float(np.linalg.norm(hi - lo)) + reach
                on_f, near_f = [], []
                for j in tree.query_ball_point(c, r=rad):
                    e = int(idx[j]) + 1
                    if so is not None and not any(so.get(f) in body_of_mid.get(int(mf), ())
                                                  for mf in ga.edge_faces.row(e)):
                        continue
                    r_on, r_by = reaches(e)
                    worst = 0.0
                    for q in along(e):  # (a neighbour's bore or a rib line only passes by: its far end is out)
                        worst = max(worst, _point_face_distance(self.solid, f, q))
                        if worst > r_by:
                            break
                    if worst <= r_on:
                        on_f.append(e)
                    elif worst <= r_by:
                        near_f.append(e)
                edges.update(on_f or near_f)
                if not on_f:
                    near.update(near_f)
        edges = sorted(edges)
        flipped, mixed = [], []
        ft = geo.face_table
        for f in faces:
            src = [s_ for s_ in self.source[f] if s_ in want_all]
            pt, n_mid = ft.point[f - 1], ft.normal[f - 1]
            signs = {bool(np.dot(face_normal_at(self.solid, Selection(self.solid, "face", [s_], None), pt),
                                 n_mid) < 0) for s_ in src}
            if len(signs) > 1:
                mixed.append(f)
            elif signs.pop():
                flipped.append(f)
        out_f = OrientedFaces(geo, faces, flipped)
        if mixed:
            out_f.mixed = tuple(mixed)
        return Mapped(out_f, Selection(geo, "edge", edges, None), sorted(want_all), tuple(sorted(near)))

    # ---- editing and re-running -----------------------------------------------------
    def rerun(self, pairs: list[Pair] | None = None, **changes) -> MidsurfaceResult:
        """Extract again from the same solid with ``pairs`` (edit ``mid.pairs``: drop, add or change
        pairs) and/or changed options (``keep_chunky=``, ``exclude_pairs=``, ``steps=``, ...). A
        result made by ``Model.midsurface`` comes back with its ``.model`` built the same way."""
        opts = dict(self.options)
        opts.update(changes)
        if pairs is not None:
            opts["pairs"] = list(pairs)
        model = getattr(self, "_from_model", None)
        if model is not None:
            return model._midsurface_from(opts)
        return extract(self.solid, **opts)

    @property
    def bodies(self) -> dict:
        """Per-body report (``report["bodies"]``): mass ratio, pairs, plate-likeness, ..."""
        return self.report.get("bodies", {})

    def show(self, dropped: bool = False, unpaired: bool = False, screenshot=None, **kw):
        """Render the mid surface coloured by thickness; ``dropped=True`` adds the trimmed pieces that
        were not kept (overhangs, cut-offs) in red, ``unpaired=True`` the solid's unpaired faces
        in grey. ``screenshot="mid.png"`` renders off-screen."""
        from ..viz.viewer import show_midsurface

        return show_midsurface(self, dropped=dropped, unpaired=unpaired, screenshot=screenshot, **kw)

    def imprint_washers(self, holes, outer_radius: float, name: str = "washers") -> Selection:
        """Split the mid faces around circular hole edges (``holes``: mid edges, or ``mid.map(bore
        faces)``) with a concentric circle of ``outer_radius``: a washer ring where a screw spider
        (``Problem.screw(..., mid.map(...))`` or a rigid coupling on the ring) takes the load in, as
        the bolt head does. Thickness, offset and source carry over; a model made by
        ``Model.midsurface`` is rebuilt with a patch ``name`` on the rings. Returns the ring faces."""
        from OCP.BRepAlgoAPI import BRepAlgoAPI_Splitter
        from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeEdge
        from OCP.gp import gp_Ax2, gp_Circ, gp_Dir, gp_Pnt

        from .ops import _to_list

        if hasattr(holes, "parts") and not hasattr(holes, "ids"):
            holes = holes.edges
        geo = self.geometry
        et = geo.edge_table
        ids = [int(e) for e in holes.ids if et.type[int(e) - 1] == "circle"]
        if not ids:
            raise MidsurfaceError("imprint_washers: no circular hole edge given")
        R = float(outer_radius)
        circles, centres = [], []
        for e in ids:
            c, ax, r = et.center[e - 1], et.axis_dir[e - 1], float(et.radius[e - 1])
            if not R > r:
                raise MidsurfaceError(f"imprint_washers: outer radius {R:g} is not larger than hole radius {r:g}")
            circ = gp_Circ(gp_Ax2(gp_Pnt(*map(float, c)), gp_Dir(*map(float, ax))), R)
            circles.append(BRepBuilderAPI_MakeEdge(circ).Edge())
            centres.append((np.asarray(c, float), np.asarray(ax, float) / np.linalg.norm(ax), r))
        sp = BRepAlgoAPI_Splitter()
        sp.SetArguments(_to_list([geo.shape]))
        sp.SetTools(_to_list(circles))
        sp.Build()
        if not sp.IsDone():
            raise MidsurfaceError("imprint_washers: splitting the mid faces failed")
        new = Geometry(sp.Shape(), name=geo.name, length_unit=geo.length_unit)
        th, src, off = {}, {}, {}
        for f in range(1, geo.n_faces + 1):
            old_f = geo.shape_of("face", f)
            imgs = list(_occ_iter(sp.Modified(old_f))) or [old_f]
            for im in imgs:
                nf = new.id_of("face", im)
                if not nf:
                    continue
                if f in self.thickness:
                    th[nf] = self.thickness[f]
                if f in self.source:
                    src[nf] = list(self.source[f])
                if f in self.offset:
                    off[nf] = self.offset[f]
        ft = new.face_table
        rings = []
        for f in range(1, new.n_faces + 1):
            q = ft.point[f - 1]
            for c, ax, r in centres:
                v = q - c
                rad = float(np.linalg.norm(v - np.dot(v, ax) * ax))
                if r < rad < R and abs(float(np.dot(v, ax))) <= 1e-6 * max(new.size, 1.0) + R:
                    rings.append(f)
                    break
        self.geometry, self.thickness, self.source, self.offset = new, th, src, off
        self.report.setdefault("washers", []).append({"holes": ids, "outer_radius": R, "faces": rings})
        model = getattr(self, "_from_model", None)
        if model is not None:
            model._mid_model(self)
            self.model.patches.add(name, Selection(self.model.geometry, "face", rings, None))
            return Selection(self.model.geometry, "face", rings, None)
        return Selection(new, "face", rings, None)

    # ---- export ---------------------------------------------------------------------
    def face_rows(self) -> list[dict]:
        """One row per mid face: id, thickness, offset, area, centroid, normal, source solid faces."""
        ft = self.geometry.face_table
        rows = []
        for f in range(1, self.geometry.n_faces + 1):
            rows.append({"face": f, "thickness": float(self.thickness.get(f, float("nan"))),
                         "offset": float(self.offset.get(f, 0.0)), "area": float(ft.area[f - 1]),
                         "centroid": [float(x) for x in ft.centroid[f - 1]],
                         "normal": [float(x) for x in ft.normal[f - 1]],
                         "type": str(ft.type[f - 1]), "source": [int(s) for s in self.source.get(f, [])]})
        return rows

    def write_step(self, path, sidecar: bool = True, names: bool = True):
        """Write the mid surface to STEP. Each face is named ``t=<thickness>`` (`` off=<offset>`` when
        nonzero) and, with ``sidecar=True``, ``<stem>.thickness.csv`` / ``.json`` list every face's
        thickness, offset, area, centroid and normal (match faces by centroid when another program
        renumbers them). Returns the paths written."""
        from pathlib import Path

        path = Path(path)
        out = [_write_named_step(self, path) if names else self.geometry.write_step(path)]
        if sidecar:
            import csv
            import json

            rows = self.face_rows()
            js = path.with_suffix(".thickness.json")
            js.write_text(json.dumps({"length_unit": self.geometry.length_unit, "faces": rows}, indent=1))
            cs = path.with_suffix(".thickness.csv")
            with cs.open("w", newline="") as fh:
                w = csv.writer(fh)
                w.writerow(["face", "thickness", "offset", "area", "cx", "cy", "cz", "nx", "ny", "nz", "type"])
                for r in rows:
                    w.writerow([r["face"], f"{r['thickness']:.12g}", f"{r['offset']:.12g}", f"{r['area']:.12g}",
                                *[f"{x:.12g}" for x in r["centroid"]], *[f"{x:.12g}" for x in r["normal"]],
                                r["type"]])
            out += [cs, js]
        return out

    def __repr__(self) -> str:
        ts = sorted({round(t, 6) for t in self.thickness.values()})
        r = self.report
        mass = f", shell mass {100 * r['mass_ratio']:.1f} % of solid" if r else ""
        flag = "" if not r or r.get("plate_like") else " - NOT plate-like, see .warnings"
        off = f", {len(self.offset)} offset" if self.offset else ""
        exc = f", {len(r['excluded_chunky'])} chunky regions left out" if r and r.get("excluded_chunky") else ""
        head = (f"<Midsurface {self.geometry.n_faces} faces, thicknesses {ts}{off}, {len(self.pairs)} pairs, "
                f"{len(self.unpaired)} unpaired solid faces{mass}{exc}{flag}")
        bodies = r.get("bodies", {}) if r else {}
        if len(bodies) > 1:
            lines = [head]
            for s, b in sorted(bodies.items()):
                bf = "" if b.get("plate_like") else " - NOT plate-like"
                lines.append(f"  body {s}: {b['mid_faces']} faces, {b['pairs']} pairs, thicknesses "
                             f"{b['thicknesses']}, shell mass {100 * b['mass_ratio']:.1f} %{bf}")
            return "\n".join(lines) + ">"
        return head + ">"


# ======================================================================================
# OCC helpers
# ======================================================================================

def _occ_iter(lst):
    from .geometry import _occ

    return _occ.iter_list(lst)


def _faces_of(shape) -> list:
    from OCP.TopAbs import TopAbs_FACE
    from OCP.TopExp import TopExp_Explorer

    from .geometry import _occ

    out, ex = [], TopExp_Explorer(shape, TopAbs_FACE)
    while ex.More():
        out.append(_occ.DOWNCAST["face"](ex.Current()))
        ex.Next()
    return out


def _edges_of(shape) -> list:
    from OCP.TopAbs import TopAbs_EDGE
    from OCP.TopExp import TopExp_Explorer

    from .geometry import _occ

    out, ex = [], TopExp_Explorer(shape, TopAbs_EDGE)
    while ex.More():
        out.append(_occ.DOWNCAST["edge"](ex.Current()))
        ex.Next()
    return out


def _area(shape) -> float:
    from OCP.BRepGProp import BRepGProp
    from OCP.GProp import GProp_GProps

    g = GProp_GProps()
    BRepGProp.SurfaceProperties_s(shape, g)
    return float(g.Mass())


def _area_centroid(shape) -> tuple[float, np.ndarray]:
    from OCP.BRepGProp import BRepGProp
    from OCP.GProp import GProp_GProps

    g = GProp_GProps()
    BRepGProp.SurfaceProperties_s(shape, g)
    c = g.CentreOfMass()
    return float(g.Mass()), np.array([c.X(), c.Y(), c.Z()])


def _volume_centroid(shape) -> tuple[float, np.ndarray]:
    from OCP.BRepGProp import BRepGProp
    from OCP.GProp import GProp_GProps

    g = GProp_GProps()
    BRepGProp.VolumeProperties_s(shape, g)
    c = g.CentreOfMass()
    return float(g.Mass()), np.array([c.X(), c.Y(), c.Z()])


def _compound(shapes):
    from OCP.BRep import BRep_Builder
    from OCP.TopoDS import TopoDS_Compound

    c, b = TopoDS_Compound(), BRep_Builder()
    b.MakeCompound(c)
    for s in shapes:
        b.Add(c, s)
    return c


def _translate(shape, v):
    from OCP.BRepBuilderAPI import BRepBuilderAPI_Transform
    from OCP.gp import gp_Trsf, gp_Vec

    t = gp_Trsf()
    t.SetTranslation(gp_Vec(*map(float, v)))
    return BRepBuilderAPI_Transform(shape, t, True).Shape()


def _common(a, b):
    from OCP.BRepAlgoAPI import BRepAlgoAPI_Common

    op = BRepAlgoAPI_Common(a, b)
    if not op.IsDone():
        return None
    return op.Shape()


def _cut(a, b):
    from OCP.BRepAlgoAPI import BRepAlgoAPI_Cut

    op = BRepAlgoAPI_Cut(a, b)
    if not op.IsDone():
        return None
    return op.Shape()


def _inside(solid, p, tol: float) -> bool:
    from OCP.BRepClass3d import BRepClass3d_SolidClassifier
    from OCP.gp import gp_Pnt
    from OCP.TopAbs import TopAbs_IN

    c = BRepClass3d_SolidClassifier(solid, gp_Pnt(*map(float, p)), tol)
    return c.State() == TopAbs_IN


class _Classifier:
    """Point-in-solid tests against one solid. A ray from the point crosses the faces an odd number of times
    when it is inside: only faces whose boxes the ray meets are intersected (a box test over all faces in
    numpy, then OCC per face hit), so a test costs about the same on a panel with 300 ribs as on one with 3
    (OCC's classifier visits every face: midsurfaces grew as n^2). A ray grazing an edge or a face is cast
    again in another direction; OCC's classifier decides if none is clean."""

    _DIRS = np.array([[0.5773, 0.6123, 0.5401], [-0.4137, 0.7251, 0.5506], [0.6611, -0.3907, 0.6406],
                      [-0.7071, -0.4472, 0.5477], [0.2236, 0.3162, -0.9220]])

    def __init__(self, solid, tol: float):
        from OCP.Bnd import Bnd_Box
        from OCP.BRepBndLib import BRepBndLib

        self.solid = solid
        self.tol = tol
        self.faces = _faces_of(solid)
        boxes = []
        for f in self.faces:
            b = Bnd_Box()
            BRepBndLib.Add_s(f, b)
            b.Enlarge(10 * tol)
            lo, hi = b.CornerMin(), b.CornerMax()
            boxes.append([lo.X(), lo.Y(), lo.Z(), hi.X(), hi.Y(), hi.Z()])
        self.lo = np.array([b[:3] for b in boxes]) if boxes else np.zeros((0, 3))
        self.hi = np.array([b[3:] for b in boxes]) if boxes else np.zeros((0, 3))
        span = (self.hi.max(axis=0) - self.lo.min(axis=0)) if boxes else np.ones(3)
        self.L = float(np.linalg.norm(span)) * 2 + 1.0
        self.ints: dict[int, object] = {}
        self.c = None

    def _hits(self, p, d):
        """Crossings of the ray p + s d (s > 0) with the faces; None if one grazes (on an edge)."""
        from OCP.gp import gp_Dir, gp_Lin, gp_Pnt
        from OCP.IntCurvesFace import IntCurvesFace_Intersector
        from OCP.TopAbs import TopAbs_IN

        with np.errstate(divide="ignore", invalid="ignore"):
            inv = 1.0 / d
            t1 = (self.lo - p) * inv
            t2 = (self.hi - p) * inv
        t1 = np.where(np.isnan(t1), -np.inf, t1)
        t2 = np.where(np.isnan(t2), np.inf, t2)
        tmin = np.minimum(t1, t2).max(axis=1)
        tmax = np.maximum(t1, t2).min(axis=1)
        cand = np.flatnonzero((tmax >= tmin) & (tmax >= 0))
        lin = gp_Lin(gp_Pnt(*map(float, p)), gp_Dir(*map(float, d)))
        n = 0
        for k in cand.tolist():
            it = self.ints.get(k)
            if it is None:
                it = self.ints[k] = IntCurvesFace_Intersector(self.faces[k], self.tol)
            it.Perform(lin, 0.0, self.L)
            for j in range(1, it.NbPnt() + 1):
                if it.WParameter(j) <= self.tol:
                    return -1  # on the face itself: not inside (as OCC's classifier has it: ON, not IN)
                if it.State(j) != TopAbs_IN:
                    return None  # on a face's boundary: counted twice or not at all
                n += 1
        return n

    def inside(self, p) -> bool:
        p = np.asarray(p, float)
        for d in self._DIRS:
            n = self._hits(p, d / np.linalg.norm(d))
            if n is not None:
                return n >= 0 and n % 2 == 1
        from OCP.BRepClass3d import BRepClass3d_SolidClassifier
        from OCP.gp import gp_Pnt
        from OCP.TopAbs import TopAbs_IN

        if self.c is None:
            self.c = BRepClass3d_SolidClassifier()
            self.c.Load(self.solid)
        self.c.Perform(gp_Pnt(*map(float, p)), self.tol)
        return self.c.State() == TopAbs_IN


class _FaceProbe:
    """Is a point on this face? Projected onto its surface, then classified in UV (cost per point
    independent of the face's hole count once built)."""

    def __init__(self, face, tol: float):
        from OCP.Bnd import Bnd_Box
        from OCP.BRep import BRep_Tool
        from OCP.BRepBndLib import BRepBndLib
        from OCP.BRepTools import BRepTools
        from OCP.IntTools import IntTools_FClass2d

        self.face = face
        self.surf = BRep_Tool.Surface_s(face)
        self.uv = BRepTools.UVBounds_s(face)
        self.cls = IntTools_FClass2d(face, 1e-9 * max(self.uv[1] - self.uv[0], self.uv[3] - self.uv[2], 1e-300))
        b = Bnd_Box()
        BRepBndLib.Add_s(face, b)
        b.Enlarge(10 * tol)
        lo, hi = b.CornerMin(), b.CornerMax()
        self.box = np.array([lo.X(), lo.Y(), lo.Z(), hi.X(), hi.Y(), hi.Z()])
        self.tol = tol
        uper, vper = self.surf.IsUPeriodic(), self.surf.IsVPeriodic()
        self.uperiod = self.surf.UPeriod() if uper else None
        self.vperiod = self.surf.VPeriod() if vper else None

    def contains(self, p) -> bool:
        from OCP.GeomAPI import GeomAPI_ProjectPointOnSurf
        from OCP.gp import gp_Pnt, gp_Pnt2d
        from OCP.TopAbs import TopAbs_OUT

        if np.any(p < self.box[:3]) or np.any(p > self.box[3:]):
            return False
        pr = GeomAPI_ProjectPointOnSurf(gp_Pnt(*map(float, p)), self.surf)
        if pr.NbPoints() == 0 or pr.LowerDistance() > 10 * self.tol:
            return False
        u, v = pr.LowerDistanceParameters()
        u0, u1, v0, v1 = self.uv
        if self.uperiod:
            while u < u0 - 1e-12:
                u += self.uperiod
            while u > u1 + 1e-12:
                u -= self.uperiod
        if self.vperiod:
            while v < v0 - 1e-12:
                v += self.vperiod
            while v > v1 + 1e-12:
                v -= self.vperiod
        return self.cls.Perform(gp_Pnt2d(u, v)) != TopAbs_OUT


def _sample_points(face, n_max: int = 40) -> np.ndarray:
    """Points strictly inside the face: a low-discrepancy (Halton) set in the UV box kept where the
    2-D classifier says IN - cost independent of how many holes the face has. Falls back to
    triangle centroids of a coarse triangulation for faces the UV sampling misses (slivers)."""
    return _sample_uv(face, n_max)[1]


def _sample_uv(face, n_max: int = 40):
    """(uv (k,2), points (k,3)) strictly inside the face (see ``_sample_points``); uv is NaN for the
    triangulation fallback."""
    from OCP.BRep import BRep_Tool
    from OCP.BRepTools import BRepTools
    from OCP.gp import gp_Pnt2d
    from OCP.IntTools import IntTools_FClass2d
    from OCP.TopAbs import TopAbs_IN

    u0, u1, v0, v1 = BRepTools.UVBounds_s(face)
    if np.isfinite([u0, u1, v0, v1]).all() and u1 > u0 and v1 > v0:
        surf = BRep_Tool.Surface_s(face)
        cls = IntTools_FClass2d(face, 1e-9 * max(u1 - u0, v1 - v0))
        uv, out = [], []
        for i in range(1, 40 * n_max + 1):
            u = u0 + (u1 - u0) * _halton(i, 2)
            v = v0 + (v1 - v0) * _halton(i, 3)
            if cls.Perform(gp_Pnt2d(u, v)) == TopAbs_IN:
                q = surf.Value(u, v)
                uv.append((u, v))
                out.append((q.X(), q.Y(), q.Z()))
                if len(out) >= n_max:
                    break
        if len(out) >= min(n_max, 3):
            return np.array(uv), np.array(out)
    P = _tri_points(face, n_max)
    return np.full((len(P), 2), np.nan), P


def _halton(i: int, b: int) -> float:
    f, r = 1.0, 0.0
    while i > 0:
        f /= b
        r += f * (i % b)
        i //= b
    return r


def _tri_points(face, n_max: int) -> np.ndarray:
    """Triangle centroids of a coarse triangulation (points strictly inside the face)."""
    from OCP.BRep import BRep_Tool
    from OCP.BRepMesh import BRepMesh_IncrementalMesh
    from OCP.TopLoc import TopLoc_Location

    size = np.sqrt(max(_area(face), 1e-300))
    BRepMesh_IncrementalMesh(face, 0.05 * size, False, 0.5, True)
    loc = TopLoc_Location()
    tri = BRep_Tool.Triangulation_s(face, loc)
    if tri is None:
        return np.zeros((0, 3))
    T = np.array([[tri.Triangle(i).Value(k) for k in (1, 2, 3)] for i in range(1, tri.NbTriangles() + 1)]) - 1
    if tri.HasUVNodes():  # centroids in (u, v) evaluated on the surface: exactly on the face
        surf = BRep_Tool.Surface_s(face)
        UV = np.array([[tri.UVNode(i).X(), tri.UVNode(i).Y()] for i in range(1, tri.NbNodes() + 1)])
        c = UV[T].mean(axis=1)
        if len(c) > n_max:
            c = c[np.linspace(0, len(c) - 1, n_max).astype(int)]
        C = np.array([[q.X(), q.Y(), q.Z()] for q in (surf.Value(float(u), float(v)) for u, v in c)])
        return C
    trsf = loc.Transformation()
    P = np.array([[*(lambda q: (q.X(), q.Y(), q.Z()))(tri.Node(i).Transformed(trsf))]
                  for i in range(1, tri.NbNodes() + 1)])
    C = P[T].mean(axis=1)
    if len(C) > n_max:
        C = C[np.linspace(0, len(C) - 1, n_max).astype(int)]
    return C


def _face_normals(face, uv: np.ndarray) -> np.ndarray:
    """Outward (orientation-applied) unit normals of ``face`` at parameter points ``uv``."""
    from OCP.BRepGProp import BRepGProp_Face
    from OCP.gp import gp_Pnt, gp_Vec

    gf = BRepGProp_Face(face)
    out = []
    for u, v in uv:
        p, n = gp_Pnt(), gp_Vec()
        gf.Normal(float(u), float(v), p, n)
        m = n.Magnitude()
        out.append((n.X() / m, n.Y() / m, n.Z() / m) if m > 0 else (np.nan, np.nan, np.nan))
    return np.array(out)


def _point_in_face(face, p, tol: float) -> bool:
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeVertex
    from OCP.BRepExtrema import BRepExtrema_DistShapeShape
    from OCP.gp import gp_Pnt

    v = BRepBuilderAPI_MakeVertex(gp_Pnt(*map(float, p))).Vertex()
    d = BRepExtrema_DistShapeShape(v, face)
    return d.IsDone() and d.Value() <= tol


def _dist_to_shape(shape, p) -> float:
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeVertex
    from OCP.BRepExtrema import BRepExtrema_DistShapeShape
    from OCP.gp import gp_Pnt

    v = BRepBuilderAPI_MakeVertex(gp_Pnt(*map(float, p))).Vertex()
    d = BRepExtrema_DistShapeShape(v, shape)
    return float(d.Value()) if d.IsDone() else np.inf


def _unify(shape):
    """Same-surface pieces of a shape merged into one face (a mid cylinder split at a seam)."""
    from OCP.ShapeUpgrade import ShapeUpgrade_UnifySameDomain

    u = ShapeUpgrade_UnifySameDomain(shape, True, True, False)
    u.Build()
    return u.Shape()


def _snap(t: float, rel: float = 1e-9) -> float:
    """``t`` without its round-off: the shortest decimal within ``rel`` (2.9999999999999942 -> 3.0)."""
    if not np.isfinite(t) or t == 0:
        return float(t)
    e = int(math.floor(math.log10(abs(t))))
    for k in range(0, 16):
        r = round(t, k - e)
        if abs(r - t) <= rel * abs(t):
            return float(r)
    return float(t)


# ======================================================================================
# 1. pairs
# ======================================================================================

def _plane_candidates(geo, planes, solid_of, max_thickness, tol):
    """Opposed parallel plane pairs (A, B) with B behind A, found by normal clustering and a sorted
    sweep over offsets - O(n log n + candidates) instead of all n^2 pairs."""
    import bisect

    from scipy.spatial import cKDTree

    ft = geo.face_table
    if len(planes) < 2:
        return
    N = np.array([ft.normal[f - 1] for f in planes])
    tree = cKDTree(N)
    cap = max_thickness if max_thickness is not None else np.inf
    seen_groups: dict[int, tuple] = {}
    for i, fa in enumerate(planes):
        na = N[i]
        js = tree.query_ball_point(-na, r=2e-4)
        js = [j for j in js if np.dot(na, N[j]) <= -1 + 1e-9]
        if not js:
            continue
        key = min(js)
        if key not in seen_groups:  # faces of this opposite-normal group, sorted by offset along na
            off = sorted((float(np.dot(ft.point[planes[j] - 1], na)), planes[j]) for j in js)
            seen_groups[key] = ([o for o, _ in off], [f for _, f in off], na)
        offs, fs, n0 = seen_groups[key]
        da = float(np.dot(ft.point[fa - 1], n0))
        sa = np.sqrt(ft.area[fa - 1])
        hi = da - tol  # B lies behind A: d_B < d_A
        lo = da - min(cap, 0.5 * sa) * (1 + 1e-9) - tol
        for k in range(bisect.bisect_left(offs, lo), bisect.bisect_right(offs, hi)):
            fb = fs[k]
            if fb > fa and solid_of.get(fa) == solid_of.get(fb):
                yield fa, fb


def _cyl_candidates(geo, cyls, solid_of):
    """Coaxial cylinder pairs, grouped by axis line (KD-tree) - no all-pairs loop."""
    from .features import _group_axes

    ft = geo.face_table
    L = max(geo.size, 1e-300)
    keys = []
    for f in cyls:
        d = ft.axis_dir[f - 1] / np.linalg.norm(ft.axis_dir[f - 1])
        if d[np.argmax(np.abs(d))] < 0:
            d = -d
        o = ft.axis_origin[f - 1]
        keys.append((f, d, o - np.dot(o, d) * d))
    groups, _ = _group_axes(keys, L)
    for grp in groups:
        grp = sorted(grp)
        for i, fa in enumerate(grp):
            for fb in grp[i + 1:]:
                if solid_of.get(fa) == solid_of.get(fb):
                    yield fa, fb


def _congruent(geo, fa: int, fb: int, shift, tol):
    """Fast path for the common case of a plate: face B moved by ``shift`` coincides with A (same
    area, same bounding box, same edges). Then the overlap is A itself and no Boolean is needed."""
    ft, a = geo.face_table, geo.adjacency
    if abs(ft.area[fa - 1] - ft.area[fb - 1]) > 1e-9 * max(ft.area[fa - 1], 1.0):
        return None
    ba, bb = ft.bbox[fa - 1], ft.bbox[fb - 1] + np.r_[shift, shift]
    if np.abs(ba - bb).max() > 10 * tol:
        return None
    ea, eb = a.face_edges.row(fa), a.face_edges.row(fb)
    if len(ea) != len(eb):
        return None
    et = geo.edge_table
    if np.isnan(et.midpoint[ea - 1]).any() or np.isnan(et.midpoint[eb - 1]).any():
        return None
    pa = np.round((et.midpoint[ea - 1]) / (100 * tol)).astype(np.int64)
    pb = np.round((et.midpoint[eb - 1] + shift) / (100 * tol)).astype(np.int64)
    if not np.array_equal(np.unique(pa, axis=0), np.unique(pb, axis=0)):
        return None
    if not np.allclose(np.sort(et.length[ea - 1]), np.sort(et.length[eb - 1]), rtol=1e-7, atol=tol):
        return None
    from OCP.BRepBuilderAPI import BRepBuilderAPI_Copy

    return BRepBuilderAPI_Copy(geo.shape_of("face", fa)).Shape()


def _loop_polys(geo, f: int, frame, shift, cache: dict):
    """Inner loops of face ``f`` as 2-D polygons in ``frame`` (origin, u, v), moved by ``shift``,
    with their bounding boxes; the edges are sampled densely enough for containment tests."""
    from .features import _edge_points
    from .ops import _face_loops

    o, u, v = frame
    outer, wires, _e2w, sets = _face_loops(geo, f, cache)
    polys = []
    for w, es in zip(wires, sets, strict=True):
        if not outer.IsNull() and w.IsSame(outer):
            continue
        P = np.vstack([_edge_points(geo, e, 33) for e in sorted(es)]) + shift
        Q = np.c_[(P - o) @ u, (P - o) @ v]
        polys.append((Q, np.r_[Q.min(axis=0), Q.max(axis=0)]))
    return polys


def _in_poly(pts: np.ndarray, poly: np.ndarray) -> np.ndarray:
    """Even-odd point-in-polygon for the vertices of an (unordered-segment-safe) sampled loop."""
    x, y = pts[:, 0][:, None], pts[:, 1][:, None]
    x0, y0 = poly[:, 0][None, :], poly[:, 1][None, :]
    x1, y1 = np.roll(poly[:, 0], -1)[None, :], np.roll(poly[:, 1], -1)[None, :]
    cross = ((y0 > y) != (y1 > y)) & (x < (x1 - x0) * (y - y0) / np.where(y1 == y0, 1e-300, y1 - y0) + x0)
    return (cross.sum(axis=1) % 2) == 1


def _nested(inner_polys, outer_polys) -> bool:
    """True if every loop of ``inner_polys`` lies inside some loop of ``outer_polys``."""
    if not inner_polys:
        return True
    if not outer_polys:
        return False
    from scipy.spatial import cKDTree

    cen = np.array([0.5 * (b[:2] + b[2:]) for _, b in outer_polys])
    rad = np.array([0.5 * np.linalg.norm(b[2:] - b[:2]) for _, b in outer_polys])
    tree = cKDTree(cen)
    for Q, b in inner_polys:
        c = 0.5 * (b[:2] + b[2:])
        ok = False
        for j in tree.query_ball_point(c, r=float(rad.max()) + 1e-300):
            P, bo = outer_polys[j]
            if np.any(b[:2] < bo[:2]) or np.any(b[2:] > bo[2:]):
                continue
            if _in_poly(Q, P).all() and not _in_poly(P, Q).any():
                ok = True
                break
        if not ok:
            return False
    return True


def _planar_overlap(geo, fa: int, fb: int, shift, tol, cache: dict):
    """A n (B moved by ``shift``) for parallel planar faces without the Boolean of two faces that
    both carry many holes (quadratic in OCC): when every hole of one face sits inside a hole of the
    other, the overlap is that face cut by the other's *outer* boundary only."""
    from OCP.BRep import BRep_Tool
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeFace
    from OCP.BRepTools import BRepTools

    from .geometry import _occ

    ft = geo.face_table
    n = ft.normal[fa - 1]
    u = np.cross(n, [1.0, 0, 0] if abs(n[0]) < 0.9 else [0, 1.0, 0])
    u /= np.linalg.norm(u)
    frame = (ft.point[fa - 1], u, np.cross(n, u))
    la = _loop_polys(geo, fa, frame, 0.0, cache)
    lb = _loop_polys(geo, fb, frame, shift, cache)
    if len(la) + len(lb) < 8:
        return None  # few holes: the plain Boolean is fast and fully general
    A = geo.shape_of("face", fa)
    Bt = _occ.DOWNCAST["face"](_translate(geo.shape_of("face", fb), shift))

    def outer_of(F):
        return BRepBuilderAPI_MakeFace(BRep_Tool.Surface_s(F), BRepTools.OuterWire_s(F)).Face()

    if _nested(lb, la):
        return _common(A, outer_of(Bt))
    if _nested(la, lb):
        return _common(outer_of(A), Bt)
    return None


def _outer_width(face) -> float:
    """Local width of a face, holes ignored: 2 A / P of the region inside its outer wire (a strip of
    width w gives w, a disc its radius)."""
    from OCP.BRep import BRep_Tool
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeFace
    from OCP.BRepGProp import BRepGProp
    from OCP.BRepTools import BRepTools
    from OCP.GProp import GProp_GProps

    w = BRepTools.OuterWire_s(face)
    g = GProp_GProps()
    BRepGProp.LinearProperties_s(w, g)
    per = g.Mass()
    if per <= 0:
        return np.inf
    full = BRepBuilderAPI_MakeFace(BRep_Tool.Surface_s(face), w).Face()
    return 2.0 * _area(full) / per


def _cut_many(a, tools):
    """``a`` minus every one of ``tools`` (each its own argument: overlapping tools are fine)."""
    from OCP.BRepAlgoAPI import BRepAlgoAPI_Cut

    from .ops import _to_list

    op = BRepAlgoAPI_Cut()
    op.SetArguments(_to_list([a]))
    op.SetTools(_to_list(list(tools)))
    op.SetRunParallel(True)
    op.Build()
    return op.Shape() if op.IsDone() else None


def _slab(q: Pair, geo):
    """The material of a wall pair as a prism: its mid face thickened by its thickness."""
    from OCP.BRepPrimAPI import BRepPrimAPI_MakePrism
    from OCP.gp import gp_Vec

    n = np.asarray(geo.face_table.normal[q.a - 1], float)
    h = 0.5 * q.thickness * (1 + 1e-6)
    base = _translate(q.mid, -h * n)
    return BRepPrimAPI_MakePrism(base, gp_Vec(*(2 * h * n))).Shape()


def _drop_wall_ends(geo, pairs: list[Pair]) -> list[Pair]:
    """Pairs one of whose faces runs over the end of a wall (a rib's top between the rib's walls, the top of
    an isogrid's webs) lose that strip: across a 3 mm rib's top and the plate's bottom 13 mm below there is
    no plate - the rib is one, between its walls - only a strip counted twice (crossing ribs: 33 % too
    stiff). What is left of the pair and narrower than half its height above the plate its other face
    belongs to goes too (where two ribs cross); a wide part stays (an isogrid's rim), and so do pads wider
    than high and the base running on behind a wall."""
    from .features import _perimeters

    ft, a = geo.face_table, geo.adjacency
    perim = _perimeters(geo)
    by_face: dict[int, list[int]] = {}
    for i, p in enumerate(pairs):
        for f in (p.a, p.b):
            by_face.setdefault(int(f), []).append(i)
    out = []
    for i, p in enumerate(pairs):
        if p.kind != "plane":
            out.append(p)
            continue
        new = p
        for F, other in ((p.a, p.b), (p.b, p.a)):
            nb = {int(b) for b in a.pair_b[a.pairs_of(int(F))].tolist()}
            walls = [pairs[j] for j in sorted({j for b in nb for j in by_face.get(b, [])}) if j != i
                     and pairs[j].kind == "plane" and int(pairs[j].a) in nb and int(pairs[j].b) in nb
                     and abs(float(np.dot(ft.normal[pairs[j].a - 1], ft.normal[F - 1]))) < 1e-6]
            if not walls:
                continue
            base = [pairs[j].thickness for j in by_face.get(int(other), []) if j != i]
            h = p.thickness - (min(base) if base else 0.0)
            w = 2.0 * float(ft.area[F - 1]) / max(float(perim[F - 1]), 1e-300)
            if not w < h * (1 - 1e-6):
                continue
            rest = _cut_many(new.mid, [_slab(q, geo) for q in walls])  # (one Boolean, every wall a tool)
            keep = []
            for f in _faces_of(rest) if rest is not None else []:
                g_ = _edges_of(f)
                from OCP.BRepGProp import BRepGProp
                from OCP.GProp import GProp_GProps

                gp_ = GProp_GProps()
                BRepGProp.LinearProperties_s(f, gp_)
                if gp_.Mass() > 0 and g_ and 2.0 * _area(f) / gp_.Mass() >= 0.5 * h:
                    keep.append(f)
            new = None if not keep else Pair(p.a, p.b, p.thickness, p.kind, _compound(keep),
                                              sum(_area(f) for f in keep))
            break
        if new is not None:
            out.append(new)
    return out


def _through(cls, pts, dirs, t: float) -> bool:
    """Material all through the thickness at each point (``dirs``: across the plate), not only at its
    middle: the far sides of two fins with a third between them face each other across air, and the
    middle of that gap is inside the fin between."""
    for p, d in zip(pts, dirs, strict=True):
        for s in (-0.35, 0.0, 0.35):
            if not cls.inside(p + s * t * d):
                return False
    return True


def _solid_of(geo) -> dict[int, int]:
    out = {}
    for s in range(1, geo.n_solids + 1):
        for f in geo.adjacency.solid_faces.row(s):
            out[int(f)] = s
    return out


def find_pairs(geo: Geometry, max_thickness: float | None = None, exclude=()) -> list[Pair]:
    """All plate pairs of ``geo``: parallel planes, coaxial cylinders and offset surfaces (drafted
    cones, tori, spheres, freeform), each with its thickness and mid face. Chunky pairs are included
    (``Pair.chunky``); ``extract`` leaves them out unless asked to keep them."""
    ft = geo.face_table
    tol = 1e-6 * max(geo.size, 1.0)
    solid_of = _solid_of(geo)
    excl = {int(f) for f in exclude}
    planes = [f for f in range(1, geo.n_faces + 1) if ft.type[f - 1] == "plane" and f not in excl]
    cyls = [f for f in range(1, geo.n_faces + 1) if ft.type[f - 1] == "cylinder" and f not in excl]
    others = [f for f in range(1, geo.n_faces + 1) if ft.type[f - 1] in OFFSET_KINDS and f not in excl]
    pairs: list[Pair] = []
    classifiers: dict[int, _Classifier] = {}

    def cls_of(s):
        if s not in classifiers:
            classifiers[s] = _Classifier(geo.shape_of("solid", s), tol)
        return classifiers[s]

    def size_of(f):
        return float(np.sqrt(ft.area[f - 1]))

    loops: dict = {}
    for fa, fb in _plane_candidates(geo, planes, solid_of, max_thickness, tol):
        na = ft.normal[fa - 1]
        t = float(np.dot(ft.point[fa - 1] - ft.point[fb - 1], na))  # B behind A (into the material)
        if t <= tol:
            continue
        tmax = max_thickness if max_thickness is not None else 0.5 * min(size_of(fa), size_of(fb))
        if t > tmax * (1 + 1e-9):
            continue
        ba, bb = ft.bbox[fa - 1], ft.bbox[fb - 1]
        pad = t + tol
        if np.any(ba[:3] - pad > bb[3:]) or np.any(bb[:3] - pad > ba[3:]):
            continue
        fA, fB = geo.shape_of("face", fa), geo.shape_of("face", fb)
        ov = _congruent(geo, fa, fb, t * na, tol)
        if ov is None:
            ov = _planar_overlap(geo, fa, fb, t * na, tol, loops)
        if ov is None:
            ov = _common(fA, _translate(fB, t * na))
        if ov is None:
            continue
        area = _area(ov)
        if area <= 1e-6 * min(ft.area[fa - 1], ft.area[fb - 1]):
            continue
        mid = _translate(ov, -0.5 * t * na)
        pts = np.vstack([_sample_points(f, 5)[:5] for f in _faces_of(mid)]) if _faces_of(mid) else np.zeros((0, 3))
        cls = cls_of(solid_of[fa])
        if not len(pts) or not _through(cls, pts[:10], [na] * len(pts[:10]), t):
            continue  # facing each other across air (the outer faces of a channel, fins with one between)
        pairs.append(Pair(fa, fb, _snap(t), "plane", mid, area))
    for fa, fb in _cyl_candidates(geo, cyls, solid_of):
        ra, rb = float(ft.radius[fa - 1]), float(ft.radius[fb - 1])
        t = abs(ra - rb)
        if t <= tol:
            continue
        tmax = max_thickness if max_thickness is not None else 0.5 * min(size_of(fa), size_of(fb))
        if t > tmax * (1 + 1e-9):
            continue
        outer, inner = (fa, fb) if ra > rb else (fb, fa)
        mid = _cyl_mid(geo, outer, inner, t)
        if mid is None:
            continue
        area = _area(mid)
        if area <= 1e-6 * min(ft.area[fa - 1], ft.area[fb - 1]):
            continue
        pts = _sample_points(_faces_of(mid)[0], 5)[:5]
        ax_o, ax_d = ft.axis_origin[outer - 1], ft.axis_dir[outer - 1] / np.linalg.norm(ft.axis_dir[outer - 1])
        rad = [(q - ax_o) - np.dot(q - ax_o, ax_d) * ax_d for q in pts]
        rad = [v / max(np.linalg.norm(v), 1e-300) for v in rad]
        if not len(pts) or not _through(cls_of(solid_of[fa]), pts, rad, t):
            continue
        pairs.append(Pair(outer, inner, _snap(t), "cylinder", mid, area))
    if len(others) >= 2:
        pairs += _offset_pairs(geo, others, solid_of, max_thickness, tol)
    return _drop_wall_ends(geo, pairs)


def _offset_candidates(geo, faces, solid_of, cap_of, tol):
    """Faces of the same type and solid whose boxes come within the thickness cap of each other."""
    from scipy.spatial import cKDTree

    ft = geo.face_table
    bb = ft.bbox[np.asarray(faces) - 1]
    cen = 0.5 * (bb[:, :3] + bb[:, 3:])
    half = 0.5 * np.linalg.norm(bb[:, 3:] - bb[:, :3], axis=1)
    cap = max(cap_of(f) for f in faces)
    tree = cKDTree(cen)
    for i, j in sorted(tree.query_pairs(r=float(2 * half.max() + cap + tol))):
        fa, fb = faces[i], faces[j]
        if ft.type[fa - 1] != ft.type[fb - 1] or solid_of.get(fa) != solid_of.get(fb):
            continue
        if np.linalg.norm(cen[i] - cen[j]) > half[i] + half[j] + min(cap_of(fa), cap_of(fb)) + tol:
            continue
        yield fa, fb


def _offset_pairs(geo, faces, solid_of, max_thickness, tol) -> list[Pair]:
    """Pairs of faces where one is the offset of the other (drafted cone walls, tori of an outer and
    inner round, spheres, freeform skins): every sampled point of A has its nearest point on B's
    surface at the same distance t, straight behind it (against A's outward normal)."""
    from OCP.BRep import BRep_Tool
    from OCP.GeomAPI import GeomAPI_ProjectPointOnSurf
    from OCP.gp import gp_Pnt

    ft = geo.face_table

    def cap_of(f):
        return max_thickness if max_thickness is not None else 0.5 * float(np.sqrt(ft.area[f - 1]))

    out: list[Pair] = []
    samples: dict[int, tuple] = {}
    for fa, fb in _offset_candidates(geo, faces, solid_of, cap_of, tol):
        found = None
        for A, B in ((fa, fb), (fb, fa)):
            if A not in samples:
                fA = geo.shape_of("face", A)
                uv, P = _sample_uv(fA, 9)
                samples[A] = (P, _face_normals(fA, uv)) if len(P) and not np.isnan(uv).any() else \
                    (np.zeros((0, 3)), np.zeros((0, 3)))
            P, N = samples[A]
            if len(P) < 3:
                continue
            sB = BRep_Tool.Surface_s(geo.shape_of("face", B))
            d, ok = [], True
            for p, n in zip(P, N, strict=True):
                pr = GeomAPI_ProjectPointOnSurf(gp_Pnt(*map(float, p)), sB)
                if pr.NbPoints() == 0:
                    ok = False
                    break
                q = pr.NearestPoint()
                v = np.array([q.X(), q.Y(), q.Z()]) - p
                dv = float(np.linalg.norm(v))
                if dv <= tol or np.dot(v / dv, n) > -1 + 1e-6:  # B straight behind A, into the material
                    ok = False
                    break
                d.append(dv)
            if not ok:
                continue
            d = np.array(d)
            t = float(d.mean())
            if d.max() - d.min() > 1e-6 * max(geo.size, 1.0) + 10 * tol:
                continue  # not at a constant distance: not offsets of each other
            if t > min(cap_of(A), cap_of(B)) * (1 + 1e-9):
                continue
            found = (A, B, t)
            break
        if found is None:
            continue
        A, B, t = found
        mid = _offset_mid(geo, A, B, t)
        if mid is None:
            continue
        area = _area(mid)
        if area <= 1e-6 * min(ft.area[A - 1], ft.area[B - 1]):
            continue
        fs = _faces_of(mid)
        pts = _sample_points(fs[0], 5) if fs else np.zeros((0, 3))
        solid = geo.shape_of("solid", solid_of[A])
        if not len(pts) or not all(_inside(solid, p, tol) for p in pts[:5]):
            continue
        typ = str(ft.type[A - 1])
        out.append(Pair(A, B, _snap(t), typ if typ in ("cone", "torus", "sphere") else "offset", mid, area))
    return out


def _simple_offset(face, value: float):
    from OCP.BRepOffset import BRepOffset_MakeSimpleOffset

    op = BRepOffset_MakeSimpleOffset(face, value)
    op.Perform()
    if not op.IsDone():
        return None
    return op.GetResultShape()


def _offset_mid(geo, A: int, B: int, t: float):
    """Overlap of two offset faces at mid-thickness. Faces that are their parameter boxes (drafted
    corner cones, tori of rounds) get it on A's surface offset by t/2 over the overlap of the two
    boxes in A's parameters - one face, whatever the seams (two offset cone patches with seams at
    different angles gave OCC's Common nothing, as cylinders did in B1/B2). Others: both moved half
    way and intersected, seam pieces unified."""
    mid = _uv_mid(geo.shape_of("face", A), geo.shape_of("face", B), t)
    if mid is not None:
        return mid
    ma = _simple_offset(geo.shape_of("face", A), -0.5 * t)
    mb = _simple_offset(geo.shape_of("face", B), -0.5 * t)
    if ma is None or mb is None:
        return None
    ov = _common(ma, mb)
    if ov is None or not _faces_of(ov):
        return None
    return _unify(ov) if len(_faces_of(ov)) > 1 else ov


def _box_face(face):
    """True if the face is its whole (u, v) box (no holes, no cut-outs, no trimmed corners)."""
    from OCP.BRep import BRep_Tool
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeFace
    from OCP.BRepTools import BRepTools

    u0, u1, v0, v1 = BRepTools.UVBounds_s(face)
    mk = BRepBuilderAPI_MakeFace(BRep_Tool.Surface_s(face), u0, u1, v0, v1, 1e-7)
    if not mk.IsDone():
        return False
    a, b = _area(face), _area(mk.Face())
    return b > 0 and abs(a - b) <= 1e-7 * b


def _uv_mid(fa, fb, t: float):
    """Mid face of an offset pair whose faces are their parameter boxes: A's surface moved by t/2
    into the material, over the overlap of A's box and B's box seen in A's parameters."""
    from OCP.BRep import BRep_Tool
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeFace
    from OCP.BRepTools import BRepTools
    from OCP.Geom import Geom_OffsetSurface
    from OCP.GeomAPI import GeomAPI_ProjectPointOnSurf
    from OCP.gp import gp_Pnt
    from OCP.TopAbs import TopAbs_REVERSED

    if not (_box_face(fa) and _box_face(fb)):
        return None
    sa = BRep_Tool.Surface_s(fa)
    u0, u1, v0, v1 = BRepTools.UVBounds_s(fa)
    P = _boundary_points(fb, 9)
    if not len(P):
        return None
    uv = []
    for p in P:
        pr = GeomAPI_ProjectPointOnSurf(gp_Pnt(*map(float, p)), sa)
        if pr.NbPoints() == 0:
            return None
        uv.append(pr.LowerDistanceParameters())
    uv = np.array(uv)
    if sa.IsUPeriodic():  # unwrap B's u next to A's box
        per = sa.UPeriod()
        c = 0.5 * (u0 + u1)
        uv[:, 0] = c + (uv[:, 0] - c + 0.5 * per) % per - 0.5 * per
    if sa.IsVPeriodic():
        per = sa.VPeriod()
        c = 0.5 * (v0 + v1)
        uv[:, 1] = c + (uv[:, 1] - c + 0.5 * per) % per - 0.5 * per
    bu0, bu1 = max(u0, uv[:, 0].min()), min(u1, uv[:, 0].max())
    bv0, bv1 = max(v0, uv[:, 1].min()), min(v1, uv[:, 1].max())
    if bu1 - bu0 <= 1e-12 or bv1 - bv0 <= 1e-12:
        return None
    d = 0.5 * t if fa.Orientation() == TopAbs_REVERSED else -0.5 * t  # into the material
    off = Geom_OffsetSurface(sa, d)
    try:
        surf = off.Surface() or off  # the equivalent analytic surface (a cone stays a cone)
    except Exception:  # pragma: no cover
        surf = off
    if surf is None:
        surf = off
    mk = BRepBuilderAPI_MakeFace(surf, bu0, bu1, bv0, bv1, 1e-7)
    if not mk.IsDone():
        return None
    f = mk.Face()
    # the analytic equivalent may be parametrised differently: check the face lies where it should
    q = _sample_points(f, 3)
    if not len(q):
        return None
    for x in q:
        pr = GeomAPI_ProjectPointOnSurf(gp_Pnt(*map(float, x)), sa)
        if pr.NbPoints() == 0 or abs(pr.LowerDistance() - 0.5 * t) > 1e-6 * max(t, 1.0):
            mk = BRepBuilderAPI_MakeFace(off, bu0, bu1, bv0, bv1, 1e-7)
            return mk.Face() if mk.IsDone() else None
    return f


def _uv_rectangular(face, kind: str) -> bool:
    """The face is its UV box (no holes, no cut-outs): area = r du dv (cylinder) or du dv (plane)."""
    from OCP.BRep import BRep_Tool
    from OCP.BRepTools import BRepTools
    from OCP.GeomAdaptor import GeomAdaptor_Surface

    u0, u1, v0, v1 = BRepTools.UVBounds_s(face)
    if kind == "cylinder":
        r = GeomAdaptor_Surface(BRep_Tool.Surface_s(face)).Cylinder().Radius()
        box = r * (u1 - u0) * (v1 - v0)
    else:
        box = (u1 - u0) * (v1 - v0)
    a = _area(face)
    return box > 0 and abs(a - box) <= 1e-7 * box


def _cyl_mid(geo, outer: int, inner: int, t: float):
    """Mid cylinder of a coaxial pair. Built analytically - same axis, mid radius, the overlap's angle
    range and height - when both walls are plain UV rectangles (corner radii, tubes, boss walls):
    one face per overlap interval, never split at a seam (a seam-split mid cylinder grew into two
    coincident full cylinders and emptied the whole trim). Walls with holes or cut-outs: both walls
    moved to mid radius and intersected, seam pieces unified."""
    fo, fi = geo.shape_of("face", outer), geo.shape_of("face", inner)
    if _uv_rectangular(fo, "cylinder") and _uv_rectangular(fi, "cylinder"):
        mid = _cyl_mid_analytic(fo, fi, t)
        if mid is not None:
            return mid
    mo = _simple_offset(fo, -0.5 * t)  # move both walls to mid radius along their own outward normals
    mi = _simple_offset(fi, -0.5 * t)
    if mo is None or mi is None:
        return None
    ov = _common(mo, mi)
    if ov is None or not _faces_of(ov):
        return None
    return _unify(ov) if len(_faces_of(ov)) > 1 else ov


def _cyl_mid_analytic(fo, fi, t: float):
    from OCP.BRep import BRep_Tool
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeFace
    from OCP.BRepTools import BRepTools
    from OCP.Geom import Geom_CylindricalSurface
    from OCP.GeomAdaptor import GeomAdaptor_Surface

    cyo = GeomAdaptor_Surface(BRep_Tool.Surface_s(fo)).Cylinder()
    ax = cyo.Position()
    o = np.array([ax.Location().X(), ax.Location().Y(), ax.Location().Z()])
    d = np.array([ax.Direction().X(), ax.Direction().Y(), ax.Direction().Z()])
    X = np.array([ax.XDirection().X(), ax.XDirection().Y(), ax.XDirection().Z()])
    Y = np.array([ax.YDirection().X(), ax.YDirection().Y(), ax.YDirection().Z()])
    r_mid = cyo.Radius() - 0.5 * t
    if r_mid <= 0:
        return None

    def interval(face):
        surf = BRep_Tool.Surface_s(face)
        cy = GeomAdaptor_Surface(surf).Cylinder()
        u0, u1, v0, v1 = BRepTools.UVBounds_s(face)
        dd = cy.Position().Direction()
        if abs(abs(np.dot([dd.X(), dd.Y(), dd.Z()], d)) - 1) > 1e-9:
            return None

        def ang_h(u, v):
            q = surf.Value(u, v)
            p = np.array([q.X(), q.Y(), q.Z()]) - o
            return math.atan2(float(p @ Y), float(p @ X)) % (2 * math.pi), float(p @ d)

        a0, h0 = ang_h(u0, v0)
        a1, h1 = ang_h(u1, v1)
        w = u1 - u0
        am, _ = ang_h(u0 + 0.25 * min(w, 1.0), v0)  # which way the face's u runs about the outer's axis
        fwd = ((am - a0) % (2 * math.pi)) < math.pi
        return (a0 if fwd else a1), w, min(h0, h1), max(h0, h1)

    ia, ib = interval(fo), interval(fi)
    if ia is None or ib is None:
        return None
    h0, h1 = max(ia[2], ib[2]), min(ia[3], ib[3])
    if h1 - h0 <= 1e-12:
        return None
    full_a, full_b = ia[1] >= 2 * math.pi - 1e-9, ib[1] >= 2 * math.pi - 1e-9
    if full_a and full_b:
        arcs = [(0.0, 2 * math.pi)]
    elif full_a or full_b:
        s, w = (ib[0], ib[1]) if full_a else (ia[0], ia[1])
        arcs = [(s, s + w)]
    else:
        arcs = []
        for k in (-1, 0, 1):
            lo = max(ia[0], ib[0] + 2 * math.pi * k)
            hi = min(ia[0] + ia[1], ib[0] + ib[1] + 2 * math.pi * k)
            if hi - lo > 1e-9:
                arcs.append((lo, hi))
    if not arcs:
        return None
    surf = Geom_CylindricalSurface(ax, r_mid)
    faces = []
    for lo, hi in arcs:
        mk = BRepBuilderAPI_MakeFace(surf, lo, hi, h0, h1, 1e-7)
        if not mk.IsDone():
            return None
        faces.append(mk.Face())
    return faces[0] if len(faces) == 1 else _compound(faces)


# ======================================================================================
# 2. chunks: left out before extraction, the material they stand for measured
# ======================================================================================

def _split_chunky(pairs: list[Pair], keep_chunky, geo=None) -> tuple[list[Pair], list[Pair]]:
    """(plates, chunks). ``keep_chunky``: False (leave every chunky pair out), True (keep all), or
    solid face ids / a selection - chunky pairs with a face in it are kept."""
    if keep_chunky is True:
        return list(pairs), []
    keep_faces: set[int] = set()
    if keep_chunky not in (False, None):
        ids = getattr(keep_chunky, "ids", keep_chunky)
        keep_faces = {int(f) for f in np.asarray(ids).ravel()}
    flags = _chunky_flags(pairs, geo)
    plates, chunks = [], []
    for i, p in enumerate(pairs):
        (chunks if flags[i] and not ({p.a, p.b} & keep_faces) else plates).append(p)
    return plates, chunks


def _chunky_flags(pairs: list[Pair], geo=None) -> list[bool]:
    """Per pair: is it a chunk rather than (part of) a plate? Pairs sharing a solid face are one plate
    (a washer ring and the rest of the plate face, a pad or lip and the plate under it), judged by the
    thickness of its largest pair; then each pair by what it adds to that plate: a pad standing ``h``
    above it is a chunk when narrower than 4 h (a 1.5 mm washer pad on a 3 mm plate is plate, a boss
    6 mm high and 16 mm across is a chunk, and so is a wall's top paired with the plate's bottom), a
    thinner region when narrower than 4 x its own thickness (a counterbore floor; a pocket floor is a
    plate step). With ``geo``, a rib is one plate across the ribs that cross it (its pieces between them
    are no lugs)."""
    ext = _plate_extents(pairs, geo)
    out = [_is_chunky(e, t0, p.thickness, np.sqrt(p.area)) for p, (e, t0) in zip(pairs, ext, strict=True)]
    if geo is not None:  # a whole tube whose wall is as thick as half its mean radius (a standoff round a
        from .features import _ang_span  # tapped hole: Ø8 / Ø2.5) is no shell: a chunk (a box's rounded
        ft = geo.face_table  # corner, a quarter of a tube, stays a plate)
        for i, p in enumerate(pairs):
            if p.kind == "cylinder" and not out[i]:
                r_mid = 0.5 * (float(ft.radius[p.a - 1]) + float(ft.radius[p.b - 1]))
                if p.thickness > TUBE_CHUNKY * r_mid and min(_ang_span(geo, p.a), _ang_span(geo, p.b)) >= 359.0:
                    out[i] = True
    return out


TUBE_CHUNKY = 0.5  # a tube with a wall thicker than this x its mean radius is a chunk, not a shell


def _is_chunky(plate_extent: float, plate_t: float, t: float, own_extent: float) -> bool:
    if plate_extent < CHUNKY_RATIO * plate_t:
        return True
    if t > plate_t * (1 + 1e-6):
        return bool(own_extent < CHUNKY_RATIO * (t - plate_t))
    if t < plate_t * (1 - 1e-6):
        return bool(own_extent < CHUNKY_RATIO * t)
    return False


def _plate_extents(pairs: list[Pair], geo=None) -> list[tuple[float, float]]:
    """Per pair: (extent, thickness) of the plate it is part of (pairs sharing a solid face, and with
    ``geo`` the pieces of a wall on either side of a wall crossing it): extent = sqrt(summed overlap
    area), thickness = that of the group's largest pair."""
    parent = list(range(len(pairs)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    by_face: dict[int, int] = {}
    for i, p in enumerate(pairs):
        for f in (p.a, p.b):
            if f in by_face:
                parent[find(i)] = find(by_face[f])
            else:
                by_face[f] = i
    if geo is not None:
        for i, j in _across_crossings(pairs, geo):
            parent[find(i)] = find(j)
    area: dict[int, float] = {}
    big: dict[int, tuple[float, float]] = {}
    for i, p in enumerate(pairs):
        r = find(i)
        area[r] = area.get(r, 0.0) + p.area
        if p.area > big.get(r, (-1.0, 0.0))[0]:
            big[r] = (p.area, p.thickness)
    return [(float(np.sqrt(area[find(i)])), big[find(i)][1]) for i in range(len(pairs))]


def _across_crossings(pairs: list[Pair], geo) -> list[tuple[int, int]]:
    """Plane pairs on one mid plane with one thickness that end on the two faces of a wall standing across
    them, one on either side of it: the pieces of one rib where another crosses it (the solid's rib side
    faces stop at the crossing). A row of tabs on a plate is not joined: the plate is under them, not
    between them."""
    ft, adj = geo.face_table, geo.adjacency
    pair_of: dict[int, list[int]] = {}
    plane = {}
    for i, p in enumerate(pairs):
        if p.kind != "plane" or ft.type[p.a - 1] != "plane" or ft.type[p.b - 1] != "plane":
            continue
        n = np.asarray(ft.normal[p.a - 1], float)
        n = n / np.linalg.norm(n)
        k = int(np.argmax(np.abs(n)))
        n = n if n[k] > 0 else -n
        d = 0.5 * float(n @ (np.asarray(ft.point[p.a - 1], float) + np.asarray(ft.point[p.b - 1], float)))
        plane[i] = (n, d)
        for f in (p.a, p.b):
            pair_of.setdefault(int(f), []).append(i)
    def touching(f):  # faces sharing an edge with f, or with a blend (a face in no pair) between them
        out = set()
        for g in adj.face_neighbors(f):
            g = int(g)
            out.add(g)
            if g not in pair_of and ft.type[g - 1] in ("cylinder", "torus", "bspline", "cone"):
                out |= {int(h) for h in adj.face_neighbors(g)}
        return out - {f}

    out = []
    for r, (nr, dr) in plane.items():
        side = {}
        for f in (pairs[r].a, pairs[r].b):
            for g in touching(int(f)):
                for i in pair_of.get(int(g), []):
                    if i == r or i not in plane:
                        continue
                    c = np.asarray(ft.centroid[int(g) - 1], float)
                    side.setdefault(i, set()).add(int(np.sign(float(nr @ c) - dr)))
        near = [i for i in side if abs(float(plane[i][0] @ nr)) < 0.1]  # pieces square to the crossing wall
        for x in range(len(near)):
            i = near[x]
            ni, di = plane[i]
            tol = 1e-3 * min(pairs[i].thickness, pairs[r].thickness)
            for j in near[x + 1:]:
                nj, dj = plane[j]
                if (abs(pairs[i].thickness - pairs[j].thickness) <= tol and float(ni @ nj) > 1 - 1e-9
                        and abs(di - dj) <= tol and side[i] != side[j] and 0 not in side[i] | side[j]
                        and len(side[i]) == 1 and len(side[j]) == 1):
                    out.append((i, j))
    return out


def _chunk_regions(geo, chunks: list[Pair], solid_of: dict[int, int]) -> list[dict]:
    """Excluded chunky pairs grouped into regions (a boss: its wall pairs; pairs sharing a face or
    touching along an edge), with the solid faces involved and a box around them."""
    if not chunks:
        return []
    a = geo.adjacency
    faces_of = [{p.a, p.b} for p in chunks]
    parent = list(range(len(chunks)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    owner: dict[int, list[int]] = {}  # chunky face -> chunky pairs it belongs to
    for i, fs in enumerate(faces_of):
        for f in fs:
            owner.setdefault(f, []).append(i)
    for f, idx in owner.items():  # pairs sharing a chunky face, or with chunky faces touching along an edge
        for e in a.face_edges.row(f):
            for g in a.edge_faces.row(int(e)):
                idx = idx + owner.get(int(g), [])
        for j in idx[1:]:
            parent[find(j)] = find(idx[0])
    groups: dict[int, list[int]] = {}
    for i in range(len(chunks)):
        groups.setdefault(find(i), []).append(i)
    ft = geo.face_table
    out = []
    for idx in groups.values():
        fs = sorted({f for i in idx for f in faces_of[i]})
        bb = ft.bbox[np.asarray(fs) - 1]
        out.append({"pairs": [chunks[i] for i in idx], "faces": fs, "body": solid_of.get(fs[0], 1),
                    "box": np.r_[bb[:, :3].min(axis=0), bb[:, 3:].max(axis=0)]})
    return out


def _lumps(geo, pairs: list[Pair], regions: list[dict], solid_of: dict[int, int]) -> list[dict]:
    """Solid lumps no pair stands for (a post or block standing on a plate, with no bore, so no wall pair
    either): connected faces that are in no pair, no chunky region and no hole, standing on inner loops of
    the faces around them (a plate's own side faces run along outer loops). Returned like chunky regions;
    the report keeps those with material the shell does not carry."""
    from OCP.BRepTools import BRepTools

    used = {int(f) for p in pairs for f in (p.a, p.b)}
    taken = {int(f) for r in regions for f in r["faces"]}
    hole_of = {int(f): {int(x) for x in h.faces.ids} for h in geo.features._all_holes() for f in h.faces.ids}
    holes = set(hole_of)
    a, ft = geo.adjacency, geo.face_table
    cand = [f for f in range(1, geo.n_faces + 1) if f not in used and f not in taken and f not in holes]
    cs = set(cand)
    parent = {f: f for f in cand}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for f in cand:
        for k in a.pairs_of(f):
            b = int(a.pair_b[k])
            if b in cs:
                parent[find(f)] = find(b)
    comps: dict[int, list[int]] = {}
    for f in cand:
        comps.setdefault(find(f), []).append(f)
    outer: dict[int, list] = {}

    def on_outer(face: int, edge) -> bool:
        if face not in outer:
            outer[face] = _edges_of(BRepTools.OuterWire_s(geo.shape_of("face", face)))
        return any(edge.IsSame(x) for x in outer[face])

    out = []
    for comp in comps.values():
        mine = set(comp)
        ok, n_b = True, 0
        for f in comp:
            for k in a.pairs_of(f):
                b = int(a.pair_b[k])
                if b in mine:
                    continue
                if b in holes:  # a hole that opens only onto the lump (a tapped hole in a post) is inside it
                    hf = hole_of[b]
                    if {int(x) for q in hf for x in a.pair_b[a.pairs_of(q)].tolist()} - hf <= mine:
                        continue
                if b in taken or on_outer(b, geo.shape_of("edge", int(a.pair_edge[k]))):
                    ok = False
                    break
                n_b += 1
            if not ok:
                break
        if not ok or not n_b:
            continue
        bb = ft.bbox[np.asarray(comp) - 1]
        out.append({"pairs": [], "faces": sorted(comp), "body": solid_of.get(comp[0], 1), "lump": True,
                    "box": np.r_[bb[:, :3].min(axis=0), bb[:, 3:].max(axis=0)]})
    return out


def _box_shape(box):
    from OCP.BRepPrimAPI import BRepPrimAPI_MakeBox
    from OCP.gp import gp_Pnt

    lo, hi = box[:3], box[3:]
    return BRepPrimAPI_MakeBox(gp_Pnt(*map(float, lo)), gp_Pnt(*map(float, hi))).Shape()


def _chunk_material(region: dict, solid, mid_faces, tol: float) -> tuple[float, np.ndarray]:
    """Volume and centroid of the material in the region's box that the shell does not carry:
    solid n box minus (mid faces n box) x thickness - a boss under a plate is its own volume, the
    plate around it cancels. ``mid_faces``: [(face, thickness)] of the body."""
    box = np.array(region["box"], float)
    span = box[3:] - box[:3]
    box[:3] -= 10 * tol + 1e-9 * span
    box[3:] += 10 * tol + 1e-9 * span
    B = _box_shape(box)
    sv = _common(solid, B)
    if sv is None:
        return 0.0, 0.5 * (box[:3] + box[3:])
    V, c = _volume_centroid(sv)
    m1 = V * c
    for f, t in mid_faces:
        cm = _common(f, B)
        if cm is None:
            continue
        for g in _faces_of(cm):
            a_, c_ = _area_centroid(g)
            V -= a_ * t
            m1 = m1 - a_ * t * c_
    if V <= 1e-9 * max(float(np.prod(np.maximum(span, 1e-300))), 1e-300):
        return 0.0, 0.5 * (box[:3] + box[3:])
    return float(V), m1 / V


# ======================================================================================
# 3. steps: plane pairs sharing a face, of different thickness - one reference plane
# ======================================================================================

@dataclass
class StepGroup:
    pairs: list[int]  # indices into the pair list
    normal: np.ndarray  # reference direction (offsets are measured along it)
    reference: float  # position of the reference plane along ``normal``
    offsets: dict[int, float]  # pair index -> offset of its material mid plane from the reference
    shared: list[int]  # solid faces shared by the group's pairs (the flat face of a one-sided step)

    def describe(self, pairs: list[Pair]) -> dict:
        return {"pairs": [(pairs[i].a, pairs[i].b) for i in self.pairs],
                "thickness": {f"{pairs[i].a}/{pairs[i].b}": pairs[i].thickness for i in self.pairs},
                "offset": {f"{pairs[i].a}/{pairs[i].b}": self.offsets[i] for i in self.pairs},
                "shared_faces": list(self.shared), "normal": [float(x) for x in self.normal]}


def _step_groups(geo, pairs: list[Pair], reference: str, tol: float, warnings: list[str]) -> list[StepGroup]:
    """Connected sets of plane pairs that share solid faces and differ in thickness: one plate with
    a lip, pad or pocket on one side (or steps on both). Same-thickness neighbours join the group."""
    if reference not in ("thinnest", "largest", "face"):
        raise ValueError(f"step_reference must be 'thinnest', 'largest' or 'face', got {reference!r}")
    idx = [i for i, p in enumerate(pairs) if p.kind == "plane"]
    by_face: dict[int, list[int]] = {}
    for i in idx:
        for f in (pairs[i].a, pairs[i].b):
            by_face.setdefault(f, []).append(i)
    parent = {i: i for i in idx}

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for ks in by_face.values():
        for k in ks[1:]:
            parent[find(k)] = find(ks[0])
    comps: dict[int, list[int]] = {}
    for i in idx:
        comps.setdefault(find(i), []).append(i)
    ft = geo.face_table
    out = []
    for comp in comps.values():
        ts = [pairs[i].thickness for i in comp]
        if len(comp) < 2 or max(ts) - min(ts) <= 1e3 * tol:
            continue
        n = np.array(ft.normal[pairs[comp[0]].a - 1], float)
        pos = {i: float(np.dot(0.5 * (ft.point[pairs[i].a - 1] + ft.point[pairs[i].b - 1]), n)) for i in comp}
        # regions must not overlap seen along the normal (two plates stacked is not a step)
        from OCP.BRepAlgoAPI import BRepAlgoAPI_Fuse

        flat = [_translate(pairs[i].mid, -(pos[i] - pos[comp[0]]) * n) for i in comp]
        fu = flat[0]
        for f_ in flat[1:]:
            op = BRepAlgoAPI_Fuse(fu, f_)
            fu = op.Shape() if op.IsDone() else fu
        if _area(fu) < sum(pairs[i].area for i in comp) * (1 - 1e-6):
            warnings.append(f"pairs {[(pairs[i].a, pairs[i].b) for i in comp]} share faces but overlap seen "
                            "along their normal: not treated as one stepped plate")
            continue
        shared = sorted(f for f, ks in by_face.items() if len(set(ks) & set(comp)) > 1)
        ref = None
        if reference == "face":
            common = [f for f in shared if all(f in (pairs[i].a, pairs[i].b) for i in comp)]
            if common:
                ref = float(np.dot(ft.point[common[0] - 1], n))
            else:
                warnings.append(f"step_reference='face': pairs {[(pairs[i].a, pairs[i].b) for i in comp]} share "
                                "no single face - using the thinnest pair's mid plane")
        if ref is None:
            if reference == "largest":
                ref = pos[min(comp, key=lambda i: (-pairs[i].area, pairs[i].thickness))]
            else:
                ref = pos[min(comp, key=lambda i: (pairs[i].thickness, -pairs[i].area))]
        offs = {i: (_snap(pos[i] - ref) if abs(pos[i] - ref) > tol else 0.0) for i in comp}
        out.append(StepGroup(sorted(comp), n, ref, offs, shared))
    return out


# ======================================================================================
# 4-6. extend, trim, split, keep
# ======================================================================================

@dataclass
class _Unit:
    """What is extended as one face: a pair's mid face, or one stepped plate's reference plane."""
    pairs: list[int]  # pair indices it stands for
    face: object  # the face that is extended
    kind: str
    originals: list  # faces counted as its own (over test); a step group: one region per pair
    region_pair: list[int]  # per original: the pair it stands for
    body: int
    keep_sides: frozenset = frozenset()
    frame: object = None  # plane frame aligned with the tangent edges (keep_sides on planes)
    group: int | None = None


def _extend(face, kind: str, delta: float, keep_sides=frozenset(), frame=None):
    """Face grown by ``delta`` in its own surface (outer boundary only; trims come back later).
    ``keep_sides`` ({"u0", "u1", "v0", "v1"}) are not grown: sides that continue tangentially into
    another mid face. Planes with kept sides are grown in ``frame`` (origin, normal, u direction)."""
    from OCP.BRep import BRep_Tool
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeFace
    from OCP.BRepTools import BRepTools
    from OCP.GeomAdaptor import GeomAdaptor_Surface

    def d(side):
        return 0.0 if side in keep_sides else delta

    surf = BRep_Tool.Surface_s(face)
    u0, u1, v0, v1 = BRepTools.UVBounds_s(face)
    if kind == "plane":
        if frame is not None:
            return _extend_plane_in_frame(face, frame, delta, keep_sides)
        mk = BRepBuilderAPI_MakeFace(surf, u0 - d("u0"), u1 + d("u1"), v0 - d("v0"), v1 + d("v1"), 1e-7)
    elif kind == "cylinder":
        r = GeomAdaptor_Surface(surf).Cylinder().Radius()
        uu0, uu1 = u0 - d("u0") / max(r, 1e-300), u1 + d("u1") / max(r, 1e-300)
        if uu1 - uu0 >= 2 * np.pi:
            # full turn: seam at the surface's own origin. A closed face whose seam sits at u0 != 0
            # is accepted by MakeFace but OCC's Common then returns a scrap (8.7 instead of 832 mm^2
            # on a corner radius) - silently.
            uu0, uu1 = 0.0, 2 * np.pi
        mk = BRepBuilderAPI_MakeFace(surf, uu0, uu1, v0 - d("v0"), v1 + d("v1"), 1e-7)
    elif kind == "cone":
        cone = GeomAdaptor_Surface(surf).Cone()
        R, s = cone.RefRadius(), math.sin(cone.SemiAngle())
        vv0, vv1 = v0 - d("v0"), v1 + d("v1")
        if abs(s) > 1e-12:  # never across the apex: keep at least 5 % of the face's smaller radius
            r_keep = 0.05 * max(min(abs(R + v0 * s), abs(R + v1 * s)), 1e-300)
            if s > 0:
                vv0 = max(vv0, (r_keep - R) / s)
            else:
                vv1 = min(vv1, (r_keep - R) / s)
        r_lo = max(min(abs(R + vv0 * s), abs(R + vv1 * s)), 1e-300)
        uu0, uu1 = u0 - d("u0") / r_lo, u1 + d("u1") / r_lo
        if uu1 - uu0 >= 2 * np.pi:
            uu0, uu1 = 0.0, 2 * np.pi
        mk = BRepBuilderAPI_MakeFace(surf, uu0, uu1, vv0, vv1, 1e-7)
    elif kind == "torus":
        tor = GeomAdaptor_Surface(surf).Torus()
        Rm, rm = tor.MajorRadius(), tor.MinorRadius()
        ru = max(Rm - rm, 1e-3 * Rm)
        uu0, uu1 = u0 - d("u0") / ru, u1 + d("u1") / ru
        if uu1 - uu0 >= 2 * np.pi:
            uu0, uu1 = 0.0, 2 * np.pi
        vv0, vv1 = v0 - d("v0") / rm, v1 + d("v1") / rm
        if vv1 - vv0 >= 2 * np.pi:
            vv0, vv1 = 0.0, 2 * np.pi
        mk = BRepBuilderAPI_MakeFace(surf, uu0, uu1, vv0, vv1, 1e-7)
    elif kind == "sphere":
        r = GeomAdaptor_Surface(surf).Sphere().Radius()
        vv0, vv1 = max(v0 - d("v0") / r, -0.5 * np.pi), min(v1 + d("v1") / r, 0.5 * np.pi)
        c = max(math.cos(max(abs(vv0), abs(vv1))), 1e-3)
        uu0, uu1 = u0 - d("u0") / (r * c), u1 + d("u1") / (r * c)
        if uu1 - uu0 >= 2 * np.pi:
            uu0, uu1 = 0.0, 2 * np.pi
        mk = BRepBuilderAPI_MakeFace(surf, uu0, uu1, vv0, vv1, 1e-7)
    else:
        return _extend_freeform(face, delta, keep_sides)
    if not mk.IsDone():
        raise MidsurfaceError("could not extend a mid face")
    return mk.Face()


def _extend_plane_in_frame(face, frame, delta: float, keep_sides):
    """A plane face grown in a frame whose u axis runs along its tangent edges, so those sides
    (``v0``/``v1`` here) can stay where they are."""
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeFace
    from OCP.gp import gp_Ax3, gp_Dir, gp_Pln, gp_Pnt

    o, n, du = frame
    dv = np.cross(n, du)
    P = _boundary_points(face)
    s, w = (P - o) @ du, (P - o) @ dv
    d = {k: (0.0 if k in keep_sides else delta) for k in ("u0", "u1", "v0", "v1")}
    pln = gp_Pln(gp_Ax3(gp_Pnt(*map(float, o)), gp_Dir(*map(float, n)), gp_Dir(*map(float, du))))
    mk = BRepBuilderAPI_MakeFace(pln, float(s.min() - d["u0"]), float(s.max() + d["u1"]),
                                 float(w.min() - d["v0"]), float(w.max() + d["v1"]))
    if not mk.IsDone():
        raise MidsurfaceError("could not extend a mid face")
    return mk.Face()


def _extend_freeform(face, delta: float, keep_sides):
    """A freeform (B-spline) face grown by ``delta`` in arc length on each side (GeomLib)."""
    from OCP.BRep import BRep_Tool
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeFace
    from OCP.BRepTools import BRepTools
    from OCP.Geom import Geom_RectangularTrimmedSurface
    from OCP.GeomConvert import GeomConvert
    from OCP.GeomLib import GeomLib

    surf = BRep_Tool.Surface_s(face)
    u0, u1, v0, v1 = BRepTools.UVBounds_s(face)
    bs = GeomConvert.SurfaceToBSplineSurface_s(Geom_RectangularTrimmedSurface(surf, u0, u1, v0, v1))
    for side, in_u, after in (("u0", True, False), ("u1", True, True), ("v0", False, False), ("v1", False, True)):
        if side in keep_sides:
            continue
        try:
            GeomLib.ExtendSurfByLength_s(bs, float(delta), 1, in_u, after)
        except Exception:  # pragma: no cover - extension refused (degenerate side): keep that side
            pass
    mk = BRepBuilderAPI_MakeFace(bs, 1e-7)
    if not mk.IsDone():
        raise MidsurfaceError("could not extend a freeform mid face")
    return mk.Face()


def _boundary_points(face, n_per_edge: int = 9) -> np.ndarray:
    from OCP.BRepAdaptor import BRepAdaptor_Curve

    pts = []
    for e in _edges_of(face):
        c = BRepAdaptor_Curve(e)
        for s in np.linspace(c.FirstParameter(), c.LastParameter(), n_per_edge):
            q = c.Value(float(s))
            pts.append((q.X(), q.Y(), q.Z()))
    return np.array(pts) if pts else np.zeros((0, 3))


def _edge_info(e):
    """(midpoint, unit tangent at the midpoint, length, is_line)."""
    from OCP.BRepAdaptor import BRepAdaptor_Curve
    from OCP.GCPnts import GCPnts_AbscissaPoint
    from OCP.GeomAbs import GeomAbs_Line
    from OCP.gp import gp_Pnt, gp_Vec

    c = BRepAdaptor_Curve(e)
    a, b = c.FirstParameter(), c.LastParameter()
    p, v = gp_Pnt(), gp_Vec()
    c.D1(0.5 * (a + b), p, v)
    m = v.Magnitude()
    tan = np.array([v.X(), v.Y(), v.Z()]) / m if m > 0 else np.full(3, np.nan)
    length = GCPnts_AbscissaPoint.Length_s(c)
    line = c.GetType() == GeomAbs_Line
    if not line and length > 0:  # a straight edge as a B-spline (offset faces): collinear samples
        P = np.array([(lambda q: (q.X(), q.Y(), q.Z()))(c.Value(float(t))) for t in np.linspace(a, b, 7)])
        d = P[-1] - P[0]
        dn = np.linalg.norm(d)
        if dn > 0:
            d /= dn
            off = (P - P[0]) - np.outer((P - P[0]) @ d, d)
            line = bool(np.abs(off).max() <= 1e-9 * max(dn, 1.0) + 1e-9) and abs(dn - length) <= 1e-7 * length
            if line:
                tan = d
    return np.array([p.X(), p.Y(), p.Z()]), tan, float(length), line


def _surface_normal_at(face, p) -> np.ndarray:
    """Unit normal of the face's surface (orientation applied) at the point of it nearest to ``p``."""
    from OCP.BRep import BRep_Tool
    from OCP.GeomAPI import GeomAPI_ProjectPointOnSurf
    from OCP.gp import gp_Pnt

    pr = GeomAPI_ProjectPointOnSurf(gp_Pnt(*map(float, p)), BRep_Tool.Surface_s(face))
    if pr.NbPoints() == 0:
        return np.full(3, np.nan)
    u, v = pr.LowerDistanceParameters()
    return _face_normals(face, np.array([[u, v]]))[0]


def _tangent_sides(units: list[_Unit], tol: float) -> None:
    """Sides of mid faces that continue tangentially into another unit's mid face - wall, corner
    radius, wall (drafted or not); a tube into an elbow - marked ``keep_sides`` so they are not
    extended: the chain is closed there already, and a tangent face/face intersection is the weakest
    case for OCC Booleans. Straight edges must be collinear and overlap (a wall cut short by a boss
    still continues into its corner); curved edges must coincide. The faces' normals must agree
    (G1) along the edge. Anything else keeps the full extension."""
    from scipy.spatial import cKDTree

    kinds = ("plane", "cylinder", "cone", "torus", "sphere")
    cand = [k for k, u in enumerate(units) if u.group is None and len(u.originals) == 1 and u.kind in kinds]
    if len(cand) < 2:
        return
    rows = []  # (unit, midpoint, unit tangent, half length, is_line, edge)
    for k in cand:
        for e in _edges_of(units[k].originals[0]):
            m, tan, length, line = _edge_info(e)
            if np.isfinite(tan).all() and length > 10 * tol:
                rows.append((k, m, tan, 0.5 * length, line, e))
    if len(rows) < 2:
        return
    tree = cKDTree(np.array([r[1] for r in rows]))
    hmax = max(r[3] for r in rows)
    tangent_edges: dict[int, list[tuple]] = {}
    for i, ri in enumerate(rows):
        for j in tree.query_ball_point(ri[1], r=ri[3] + hmax + 10 * tol):
            if j <= i:
                continue
            rj = rows[j]
            if ri[0] == rj[0] or ri[4] != rj[4]:
                continue
            if ri[4]:  # straight: collinear and overlapping
                if abs(abs(float(np.dot(ri[2], rj[2]))) - 1) > 1e-9:
                    continue
                v = rj[1] - ri[1]
                if np.linalg.norm(v - np.dot(v, ri[2]) * ri[2]) > 10 * tol:
                    continue
                s_j = float(np.dot(v, ri[2]))
                lo, hi = max(-ri[3], s_j - rj[3]), min(ri[3], s_j + rj[3])
                if hi - lo <= 10 * tol:
                    continue
                q = ri[1] + 0.5 * (lo + hi) * ri[2]
            else:  # curved: the same edge (midpoints, lengths and shapes coincide)
                if np.linalg.norm(ri[1] - rj[1]) > 10 * tol or abs(ri[3] - rj[3]) > 10 * tol:
                    continue
                Pi = _edge_samples(ri[5], 5)
                if max(_dist_to_shape(rj[5], x) for x in Pi) > 10 * tol:
                    continue
                q = ri[1]
            ni = _surface_normal_at(units[ri[0]].originals[0], q)
            nj = _surface_normal_at(units[rj[0]].originals[0], q)
            if not (np.isfinite(ni).all() and np.isfinite(nj).all()) or abs(abs(float(np.dot(ni, nj))) - 1) > 1e-6:
                continue  # not G1 across the edge: a real junction, extended as usual
            tangent_edges.setdefault(ri[0], []).append(ri)
            tangent_edges.setdefault(rj[0], []).append(rj)
    for k, er in tangent_edges.items():
        u = units[k]
        got = _sides_of(u.originals[0], u.kind, er, tol)
        if got is not None and got[0]:
            u.keep_sides = frozenset(got[0])
            u.frame = got[1]


def _edge_samples(e, n: int) -> np.ndarray:
    from OCP.BRepAdaptor import BRepAdaptor_Curve

    c = BRepAdaptor_Curve(e)
    return np.array([(lambda q: (q.X(), q.Y(), q.Z()))(c.Value(float(t)))
                     for t in np.linspace(c.FirstParameter(), c.LastParameter(), n)])


def _sides_of(face, kind: str, edge_rows, tol: float):
    """Which sides of ``face``'s parameter box the tangent edges lie on, as ({sides}, frame). A side
    the face continues tangentially across (even part of the way: a boss notch next to a corner
    radius) is not grown - the neighbour carries on there. Analytic surfaces: the edge must be an
    iso-parameter line on a side of the (u, v) box; planes: straight, parallel edges, on the sides
    of the face's box in a frame along them."""
    from OCP.BRep import BRep_Tool
    from OCP.BRepTools import BRepTools
    from OCP.GeomAPI import GeomAPI_ProjectPointOnSurf
    from OCP.gp import gp_Pnt

    if kind != "plane":
        u0, u1, v0, v1 = BRepTools.UVBounds_s(face)
        surf = BRep_Tool.Surface_s(face)
        up = surf.UPeriod() if surf.IsUPeriodic() else None
        vp = surf.VPeriod() if surf.IsVPeriodic() else None

        def near(x, x0, per):
            d = abs(x - x0)
            if per:
                d = min(d, abs(x - x0 - per), abs(x - x0 + per))
            return d < 1e-7 * max(1.0, abs(x0))

        out = set()
        for r in edge_rows:
            sides = None
            for x in _edge_samples(r[5], 5):
                pr = GeomAPI_ProjectPointOnSurf(gp_Pnt(*map(float, x)), surf)
                if pr.NbPoints() == 0:
                    return None
                u, v = pr.LowerDistanceParameters()
                here = {nm for nm, ok in (("u0", near(u, u0, up)), ("u1", near(u, u1, up)),
                                          ("v0", near(v, v0, vp)), ("v1", near(v, v1, vp))) if ok}
                sides = here if sides is None else sides & here
            if not sides:
                return None
            out |= sides
        return (out, None)
    # plane: a frame along the (parallel) tangent edges, the face's box in it
    if not all(r[4] for r in edge_rows):
        return None
    d = np.array(edge_rows[0][2], float)
    if any(abs(abs(float(np.dot(r[2], d))) - 1) > 1e-9 for r in edge_rows):
        return None
    n = _surface_normal_at(face, edge_rows[0][1])
    if not np.isfinite(n).all():
        return None
    d = d - np.dot(d, n) * n
    d /= np.linalg.norm(d)
    P = _boundary_points(face)
    o = P.mean(axis=0)
    dv = np.cross(n, d)
    w = (P - o) @ dv
    out = set()
    for r in edge_rows:
        wm = float((r[1] - o) @ dv)
        side = "v0" if abs(wm - w.min()) <= 10 * tol else ("v1" if abs(wm - w.max()) <= 10 * tol else None)
        if side is None:
            return None
        out.add(side)
    return (out, (o, n, d))


def _surface_distance(pair: Pair, signed: bool = False):
    """Distance function to the (unbounded) mid surface of a pair: analytic for planes and cylinders,
    by projection for any other surface. ``signed``: positive on the side the surface normal points to."""
    from OCP.BRep import BRep_Tool
    from OCP.GeomAbs import GeomAbs_Cylinder, GeomAbs_Plane
    from OCP.GeomAdaptor import GeomAdaptor_Surface

    fs = _faces_of(pair.mid)
    if not fs:
        return None
    surf = BRep_Tool.Surface_s(fs[0])
    ad = GeomAdaptor_Surface(surf)
    if ad.GetType() == GeomAbs_Plane:
        pl = ad.Plane()
        o, n = pl.Location(), pl.Axis().Direction()
        o, n = np.array([o.X(), o.Y(), o.Z()]), np.array([n.X(), n.Y(), n.Z()])
        return (lambda P: (P - o) @ n) if signed else (lambda P: np.abs((P - o) @ n))
    if ad.GetType() == GeomAbs_Cylinder:
        cy = ad.Cylinder()
        o, d, r = cy.Location(), cy.Axis().Direction(), cy.Radius()
        o, d = np.array([o.X(), o.Y(), o.Z()]), np.array([d.X(), d.Y(), d.Z()])

        def dist(P):
            v = P - o
            s = np.linalg.norm(v - np.outer(v @ d, d), axis=1) - r
            return s if signed else np.abs(s)

        return dist
    from OCP.GeomAPI import GeomAPI_ProjectPointOnSurf
    from OCP.GeomLProp import GeomLProp_SLProps
    from OCP.gp import gp_Pnt

    def dist_any(P):  # nearest point on the untrimmed surface; sign from its surface normal
        out = []
        for p in np.atleast_2d(P):
            pr = GeomAPI_ProjectPointOnSurf(gp_Pnt(*map(float, p)), surf)
            if pr.NbPoints() == 0:
                out.append(np.inf)
                continue
            q = pr.NearestPoint()
            dq = float(pr.LowerDistance())
            if signed:
                u, v = pr.LowerDistanceParameters()
                pp = GeomLProp_SLProps(surf, u, v, 1, 1e-9)
                if pp.IsNormalDefined():
                    nn = pp.Normal()
                    sg = np.sign(np.dot(p - np.array([q.X(), q.Y(), q.Z()]), [nn.X(), nn.Y(), nn.Z()]))
                    dq *= sg if sg != 0 else 1.0
            out.append(dq)
        return np.array(out)

    return dist_any


def _edge_owners(cand, with_edges: bool = False):
    """For every edge shared by two or more candidate pieces: the pieces sharing it (and the edge)."""
    from OCP.TopAbs import TopAbs_EDGE
    from OCP.TopExp import TopExp_Explorer

    owners: dict[int, list[tuple[object, list[int]]]] = {}  # edge hash -> [(edge, [cand idx])]
    for c, (_i, _k, pc) in enumerate(cand):
        ex = TopExp_Explorer(pc, TopAbs_EDGE)
        while ex.More():
            e = ex.Current()
            bucket = owners.setdefault(hash(e), [])
            slot = next((s for s in bucket if s[0].IsSame(e)), None)
            if slot is None:
                bucket.append((e, [c]))
            elif c not in slot[1]:
                slot[1].append(c)
            ex.Next()
    if with_edges:
        return [(e, cs) for bucket in owners.values() for e, cs in bucket if len(cs) > 1]
    return [cs for bucket in owners.values() for _e, cs in bucket if len(cs) > 1]


def _rejoin_cut_pieces(cand, over, pairs: list[Pair], tol: float, units: list[_Unit], groups=()) -> set[int]:
    """Which trimmed pieces to keep. A piece that overlaps its own original mid face is kept; so is
    a piece of the same extended face connected to it across edges where no other face's original
    piece runs (junction lines separate), unless the piece is an *overhang* into another plate j it
    meets (the part of an extended face poking into the plate beyond a junction).

    The overhang decision starts from the junction line L where the piece meets j, in the piece's
    own surface: a piece on the far side of L from its own original is beyond the junction - an
    overhang when it lies within j's half thickness (with a 5 % margin: no tolerance-edge call, e.g.
    a wall's extension past a corner radius' tangent line, which sits at exactly t/2). A piece on
    the near side and within the original's shadow along L bridges the original to the junction (a
    wall's strip up to the top's mid plane) and is never an overhang. A stepped plate has originals on
    both sides of a wall that crosses it; there the own piece next to this one, on its side of L, is
    the original that counts (the strips under the wall bridge both halves to the junction). Anything
    else - beside the original along L (a rib's extension into a wall below the rib), or no clear side
    - is an overhang when it lies within j's material (a stepped plate's: all its regions'). Without
    the rejoin, a cut made only by another face's discarded extension - the disc a corner radius'
    full-turn extension cuts out of a top plate - was dropped and left a hole with free edges in solid plate.

    ``cand`` rows are (unit index, pair index, piece). A piece whose samples all missed its own
    original but that touches an own piece of the same unit is checked by area (thin overlaps)."""
    if all(over):  # the common case (plain plates, ribs): nothing was cut off - no edge map needed
        return set(range(len(cand)))
    edge_rows = _edge_owners(cand, with_edges=True)
    edges = [cs for _e, cs in edge_rows]
    if units:  # thin overlaps the 40 samples missed: an area test for pieces touching own ones
        touching = {a for cs in edges for a in cs if not over[a]
                    and any(over[b] and cand[b][0] == cand[a][0] for b in cs)}
        for c in sorted(touching):
            own = units[cand[c][0]].originals
            ov = _common(cand[c][2], own[0] if len(own) == 1 else _compound(own))
            if ov is not None and _faces_of(ov) and _area(ov) > 1e-6 * max(_area(cand[c][2]), 1e-300):
                over[c] = True
    meets: dict[int, dict[int, list]] = {}  # piece -> {unit j of another face: [shared edges]}
    beside: dict[int, set[int]] = {}  # piece -> pieces of its own face next to it
    for e, cs in edge_rows:
        for a in cs:
            for b in cs:
                if cand[b][0] != cand[a][0]:
                    meets.setdefault(a, {}).setdefault(cand[b][0], []).append(e)
                elif a != b:
                    beside.setdefault(a, set()).add(b)
    slabs: dict[int, tuple] = {}
    orig_pts: dict[int, np.ndarray] = {}
    orig_box: dict[int, np.ndarray] = {}
    piece_pts: dict[int, tuple] = {}

    def slab(u: int):
        """(signed distance to the unit's mid or reference surface, lowest, highest material on it)."""
        if u not in slabs:
            un = units[u]
            if un.group is None:
                h = 0.5 * pairs[un.pairs[0]].thickness
                slabs[u] = (_surface_distance(pairs[un.pairs[0]], signed=True), -h, h)
            else:
                g = groups[un.group]
                n_, r_ = np.asarray(g.normal, float), float(g.reference)
                slabs[u] = (lambda P, n_=n_, r_=r_: P @ n_ - r_,
                            min(g.offsets[k] - 0.5 * pairs[k].thickness for k in g.pairs),
                            max(g.offsets[k] + 0.5 * pairs[k].thickness for k in g.pairs))
        return slabs[u]

    def originals_of(c: int) -> np.ndarray:
        u = cand[c][0]
        if u not in orig_pts:
            orig_pts[u] = np.vstack([_sample_points(f, 16) for f in units[u].originals])
            orig_box[u] = np.vstack([_boundary_points(f) for f in units[u].originals])
        return orig_pts[u]

    def points_of(c: int):  # (inside, on the outline)
        if c not in piece_pts:
            piece_pts[c] = (_sample_points(cand[c][2]), _boundary_points(cand[c][2]))
        return piece_pts[c]

    def junction_side(c: int, j: int, pts: np.ndarray):
        """(side of the piece relative to the original across L: +1 near, -1 far, 0 unclear,
        within the original's shadow along L)."""
        from .geometry import _occ

        es = meets.get(c, {}).get(j, [])
        P0 = originals_of(c)
        if not es or not len(P0):
            return 0, False
        e = _occ.to_edge(es[0])
        m, d, _length, _line = _edge_info(e)
        n = _surface_normal_at(cand[c][2], m)
        if not (np.isfinite(d).all() and np.isfinite(n).all()):
            return 0, False
        w = np.cross(n, d)
        if np.linalg.norm(w) == 0:
            return 0, False
        w /= np.linalg.norm(w)
        so = (P0 - m) @ w
        sp = (pts - m) @ w
        eps = 10 * tol
        outline = orig_box[cand[c][0]]
        if np.all(so > eps):
            orig = 1.0
        elif np.all(so < -eps):
            orig = -1.0
        else:  # own material on both sides of L: what counts is the own piece next to this one, on its side
            orig = 0.0
            for s_ in (1.0, -1.0):
                if np.all(sp * s_ > eps):
                    near = [b for b in beside.get(c, ()) if over[b] and len(points_of(b)[0])
                            and np.all((points_of(b)[0] - m) @ w * s_ > eps)]
                    if near:
                        orig, outline = s_, np.vstack([points_of(b)[1] for b in near])
            if orig == 0.0:
                return 0, False
        if np.all(sp * orig >= -eps):
            side = 1
        elif np.all(sp * orig <= eps):
            side = -1
        else:
            return 0, False
        # the original's shadow along L (the junction's own direction)
        if _line:
            to, tp = (outline - m) @ d, (points_of(c)[1] - m) @ d
            shadow = bool(tp.min() >= to.min() - eps and tp.max() <= to.max() + eps)
        else:
            shadow = True  # a curved junction: the shadow test is not defined; near side decides
        return side, shadow

    def overhang(c: int) -> bool:
        pts = points_of(c)[0]
        if not len(pts):
            return True
        for j in meets.get(c, {}):
            if units[j].pairs[0] == cand[c][1]:
                continue
            fn, lo, hi = slab(j)
            if fn is None:
                continue
            if units[cand[c][0]].kind == "plane" and units[j].kind == "plane":
                P0 = originals_of(c)
                if len(P0) and np.all(np.abs(fn(P0)) <= 10 * tol):
                    continue  # j's mid plane is this one's (a strip of the same plate behind a wall)
            s = fn(pts)
            half = 0.5 * (hi - lo)

            def within(extra, s=s, lo=lo, hi=hi, half=half):
                m_ = extra * half + 10 * tol
                return bool(np.all(s >= lo - m_) and np.all(s <= hi + m_))

            side, shadow = junction_side(c, j, pts)
            if side == 1 and shadow:
                continue  # bridges its original to the junction: a connector
            if side == -1:  # beyond the junction: an overhang if it lies inside plate j
                if within(0.05):
                    return True
                continue
            if within(1e-3):
                return True
        return False

    # a wall standing in a pocket reaches below a reference plane that lies above the pocket's floor: its
    # own original runs a little past the junction there. That foot is inside the plate, not the wall
    for c in range(len(cand)):
        if not over[c]:
            continue
        for j in meets.get(c, {}):
            if units[j].group is None or units[j] is units[cand[c][0]]:
                continue
            fn, lo, hi = slab(j)
            s = fn(points_of(c)[0]) if len(points_of(c)[0]) else np.zeros(0)
            if not len(s) or s.min() < lo - 10 * tol or s.max() > hi + 10 * tol or not (s.max() <= 0 or s.min() >= 0):
                continue
            side = np.sign(s.sum())  # the wall itself: own piece on the other side, reaching out of the plate
            for b in beside.get(c, ()):
                q = fn(points_of(b)[0]) if over[b] and len(points_of(b)[0]) else np.zeros(0)
                if len(q) and np.sign(q.sum()) == -side and np.abs(q).max() > max(hi, -lo):
                    over[c] = False
                    break
            if not over[c]:
                break

    parent = list(range(len(cand)))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    ok = {c: over[c] or not overhang(c) for c in range(len(cand))}
    for cs in edges:
        for a in cs:
            for b in cs:
                if b <= a or cand[a][0] != cand[b][0] or not (ok[a] and ok[b]):
                    continue
                if any(over[o] and cand[o][0] != cand[a][0] for o in cs):
                    continue  # a junction with another plate's own piece
                parent[find(a)] = find(b)
    roots = {find(c) for c in range(len(cand)) if over[c]}
    return {c for c in range(len(cand)) if find(c) in roots}


def _is_full_turn(face) -> bool:
    from OCP.BRepTools import BRepTools

    u0, u1, _v0, _v1 = BRepTools.UVBounds_s(face)
    return u1 - u0 >= 2 * np.pi - 1e-9


def _trim_and_split(exts, solid, extra=()):
    """One Boolean: the extended mid faces, cut to the solid *and* split against each other (a T
    joint splits the skin's mid face where the rib's meets it); ``extra`` shapes (step outlines as
    edges) split them too. Per face: the list of its pieces. None if OCC fails (the caller falls
    back to one Boolean per face)."""
    from OCP.BRepAlgoAPI import BRepAlgoAPI_Common

    from .geometry import _occ
    from .ops import _to_list

    op = BRepAlgoAPI_Common()
    op.SetArguments(_to_list(list(exts) + list(extra)))
    op.SetTools(_to_list([solid]))
    op.SetRunParallel(True)
    op.SetNonDestructive(True)
    op.Build()
    if not op.IsDone():
        return None
    res = _occ.indexed_map(op.Shape(), "face")
    out = []
    for e in exts:
        mods = list(_occ.iter_list(op.Modified(e)))
        if mods:
            out.append(mods)
        elif not op.IsDeleted(e) and res.Contains(e):
            out.append([e])
        else:
            out.append([])
    return out


def _trim_and_split_slow(exts, solid, pairs, origin, warnings, extra=()):
    from OCP.BRepAlgoAPI import BRepAlgoAPI_BuilderAlgo

    from .geometry import _occ
    from .ops import _to_list

    trimmed = []
    for e, k in zip(exts, origin, strict=True):
        tr = _common(e, solid)
        if tr is None:
            warnings.append(f"pair {pairs[k].a}/{pairs[k].b}: trimming the extended mid face failed")
            trimmed.append([])
            continue
        trimmed.append(_faces_of(tr))
    flat = [f for fs in trimmed for f in fs]
    ex = [x for x in (_common(s, solid) for s in extra) if x is not None]
    if len(flat) + len(ex) <= 1:
        return trimmed
    gf = BRepAlgoAPI_BuilderAlgo()
    gf.SetArguments(_to_list(flat + ex))
    gf.SetRunParallel(True)
    gf.SetNonDestructive(True)
    gf.Build()
    if not gf.IsDone():
        raise MidsurfaceError("splitting the mid faces against each other failed")
    return [[x for f in fs for x in (list(_occ.iter_list(gf.Modified(f))) or [f])] for fs in trimmed]


# ======================================================================================
# bodies: contacts, connected clusters
# ======================================================================================

def find_contacts(geo: Geometry, tol: float | None = None) -> list[dict]:
    """Faces of different bodies that touch: coplanar planar faces with opposite normals and a
    common area (a lid's wall bottoms on a base's rim). ``[{"bodies": (s1, s2), "faces": (f1, f2),
    "area": A, "point": centroid of the common area, "normal": f1's outward normal}]``."""
    if geo.n_solids < 2:
        return []
    tol = 1e-6 * max(geo.size, 1.0) if tol is None else tol
    ft = geo.face_table
    solid_of = _solid_of(geo)
    planes = [f for f in range(1, geo.n_faces + 1) if ft.type[f - 1] == "plane"]
    if len(planes) < 2:
        return []
    from scipy.spatial import cKDTree

    N = np.array([ft.normal[f - 1] for f in planes])
    tree = cKDTree(N)
    out, seen = [], set()
    for i, fa in enumerate(planes):
        for j in tree.query_ball_point(-N[i], r=2e-4):
            fb = planes[j]
            if fb <= fa or (fa, fb) in seen or solid_of.get(fa) == solid_of.get(fb):
                continue
            if np.dot(N[i], N[j]) > -1 + 1e-9:
                continue
            if abs(float(np.dot(ft.point[fb - 1] - ft.point[fa - 1], N[i]))) > 10 * tol:
                continue
            ba, bb = ft.bbox[fa - 1], ft.bbox[fb - 1]
            if np.any(ba[:3] - 10 * tol > bb[3:]) or np.any(bb[:3] - 10 * tol > ba[3:]):
                continue
            seen.add((fa, fb))
            cm = _common(geo.shape_of("face", fa), geo.shape_of("face", fb))
            if cm is None or not _faces_of(cm):
                continue
            a_, c_ = _area_centroid(cm)
            if a_ <= 1e-6 * min(ft.area[fa - 1], ft.area[fb - 1]):
                continue
            out.append({"bodies": (int(solid_of[fa]), int(solid_of[fb])), "faces": (int(fa), int(fb)),
                        "area": float(a_), "point": [float(x) for x in c_], "normal": [float(x) for x in N[i]]})
    return out


def _body_clusters(n_solids: int, contacts: list[dict]) -> list[list[int]]:
    parent = list(range(n_solids + 1))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for c in contacts:
        a, b = c["bodies"]
        parent[find(a)] = find(b)
    groups: dict[int, list[int]] = {}
    for s in range(1, n_solids + 1):
        groups.setdefault(find(s), []).append(s)
    return sorted(groups.values())


def _merge_tool(geo, body: int, contacts: list[dict], depth_of: dict[int, float]):
    """Trim tool of one body in a merged cluster: the body itself plus, under each face where it
    sits on another body, the column of that body down to (past) its mid surface - a wall's mid face
    then runs down into the base where the wall stands on it, and nowhere else (not under a cut-out)."""
    from OCP.BRepAlgoAPI import BRepAlgoAPI_Fuse
    from OCP.BRepCheck import BRepCheck_Analyzer
    from OCP.BRepPrimAPI import BRepPrimAPI_MakePrism
    from OCP.gp import gp_Vec

    tool = geo.shape_of("solid", body)
    added = False
    for c in contacts:
        if body not in c["bodies"]:
            continue
        mine = c["faces"][0] if c["bodies"][0] == body else c["faces"][1]
        other_body = c["bodies"][1] if c["bodies"][0] == body else c["bodies"][0]
        other = c["faces"][1] if c["bodies"][0] == body else c["faces"][0]
        cm = _common(geo.shape_of("face", mine), geo.shape_of("face", other))
        if cm is None or not _faces_of(cm):
            continue
        n = np.asarray(geo.face_table.normal[mine - 1], float)  # out of this body, into the other
        d = depth_of.get(other_body, 0.0)
        if d <= 0:
            continue
        for f in _faces_of(cm):
            col = _common(BRepPrimAPI_MakePrism(f, gp_Vec(*map(float, n * d))).Shape(),
                          geo.shape_of("solid", other_body))
            if col is None or not _faces_of(col):
                continue
            op = BRepAlgoAPI_Fuse(tool, col)
            if not op.IsDone():
                return None
            tool = op.Shape()
            added = True
    if added:
        tool = _unify(tool)
        if not BRepCheck_Analyzer(tool).IsValid():
            return None
    return tool


def _trim_merged(geo, cl, idx, exts, units, pairs, outlines, contacts, pieces_of, warnings, solid_of) -> bool:
    """connect='merge': each body's faces trimmed against its merge tool, then all pieces of the
    cluster split against each other (conformal junctions between the bodies)."""
    from OCP.BRepAlgoAPI import BRepAlgoAPI_BuilderAlgo

    from .geometry import _occ
    from .ops import _to_list

    depth_of = {s: 1.05 * max((p.thickness for p in pairs if solid_of.get(p.a) == s), default=0.0) for s in cl}
    stage = {}
    for s in cl:
        sub = [i for i in idx if units[i].body == s]
        if not sub:
            continue
        tool = _merge_tool(geo, s, contacts, depth_of)
        if tool is None:
            return False
        got = _trim_and_split(sub_exts := [exts[i] for i in sub], tool, outlines.get(s, []))
        if got is None or any(not pcs for pcs in got):
            got = _trim_and_split_slow(sub_exts, tool, pairs, [units[i].pairs[0] for i in sub], warnings,
                                       outlines.get(s, []))
        for i, pcs in zip(sub, got, strict=True):
            stage[i] = [_occ.DOWNCAST["face"](f) for f in pcs]
    flat = [f for i in idx for f in stage.get(i, [])]
    if len(flat) <= 1:
        for i in idx:
            pieces_of[i] = stage.get(i, [])
        return True
    gf = BRepAlgoAPI_BuilderAlgo()
    gf.SetArguments(_to_list(flat))
    gf.SetRunParallel(True)
    gf.SetNonDestructive(True)
    gf.Build()
    if not gf.IsDone():
        return False
    for i in idx:
        pieces_of[i] = [x for f in stage.get(i, []) for x in (list(_occ.iter_list(gf.Modified(f))) or [f])]
    return True



# ======================================================================================
# extract
# ======================================================================================

def extract(geo: Geometry, max_thickness: float | None = None, extension: float | None = None,
            exclude=(), pairs: list[Pair] | None = None, *, keep_chunky=False, exclude_pairs=(),
            steps: str = "offset", step_reference: str = "thinnest", connect: str | None = None,
            tangent_chains: bool = True, checks: bool = True) -> MidsurfaceResult:
    """Mid surface of the plate/shell parts in ``geo`` (see the module docstring).

    ``pairs``: use these pairs (edit ``find_pairs`` output or ``result.pairs``); ``exclude``: solid
    faces never paired; ``exclude_pairs``: pairs to leave out, as ``(a, b)`` face ids, ``Pair``s or a
    face selection (pairs with a face in it).
    ``keep_chunky``: chunky pairs (sqrt(overlap area) < 4 t) are left out unless True, or unless a
    face of theirs is in the given ids / selection; ``report["excluded_chunky"]`` lists each region
    with the material it stands for (``Problem.to_shells(..., chunky_masses=True)`` adds it back).
    ``steps="offset"`` (default) makes one plate of plane pairs that share a face and step in
    thickness (reference: ``step_reference`` "thinnest" / "largest" pair's mid plane, or the shared
    "face"); ``steps="ignore"`` extracts each pair alone (offset mid planes overlap - warned).
    ``connect="merge"``: bodies that touch are trimmed together, so their mid surfaces meet at
    conformal junctions (walls run down to the base's mid plane); default: each body alone, contacts
    listed in ``report["contacts"]``. ``tangent_chains=False`` extends every side (no chaining);
    ``checks=False`` skips the self-checks."""
    import time

    t_start = time.perf_counter()
    if steps not in ("offset", "ignore"):
        raise ValueError(f"steps must be 'offset' or 'ignore', got {steps!r}")
    if connect not in (None, "none", "merge"):
        raise ValueError(f"connect must be None or 'merge', got {connect!r}")
    connect = None if connect == "none" else connect
    options = {"max_thickness": max_thickness, "extension": extension, "exclude": tuple(int(f) for f in exclude),
               "keep_chunky": keep_chunky, "exclude_pairs": exclude_pairs, "steps": steps,
               "step_reference": step_reference, "connect": connect, "tangent_chains": tangent_chains,
               "checks": checks}
    all_pairs = find_pairs(geo, max_thickness, exclude) if pairs is None else list(pairs)
    warnings: list[str] = []
    excluded: list[Pair] = []
    drop = _excluded_pairs(all_pairs, exclude_pairs)
    if drop:
        excluded += [p for p in all_pairs if id(p) in drop]
        all_pairs = [p for p in all_pairs if id(p) not in drop]
    pairs, chunks = _split_chunky(all_pairs, keep_chunky, geo)
    if not pairs:
        if chunks:
            raise MidsurfaceError(f"all {len(chunks)} face pairs are chunky (extent < {CHUNKY_RATIO:g} x thickness): "
                                  "not a plate part; pass keep_chunky=True to extract them anyway")
        raise MidsurfaceError("no face pairs found (is this a plate/shell part? raise max_thickness?)")
    tol = 1e-6 * max(geo.size, 1.0)
    solid_of = _solid_of(geo)
    tmax = max(p.thickness for p in pairs)
    fil = list(geo.features.fillets())
    if extension is None:
        rfil = [f.params["radius"] for f in fil]
        extension = 2.0 * tmax + (max(rfil) if rfil else 0.0) + 10 * tol

    # ---- steps: one reference plane per stepped plate -------------------------------------
    groups = _step_groups(geo, pairs, step_reference, tol, warnings) if steps == "offset" else []
    in_group = {i: g for g, grp in enumerate(groups) for i in grp.pairs}
    units: list[_Unit] = []
    outlines: dict[int, list] = {}  # body -> step outline edges (they split the reference plane)
    for gi, grp in enumerate(groups):
        regs, rp = [], []
        for i in grp.pairs:
            for f in _faces_of(_translate(pairs[i].mid, -grp.offsets[i] * grp.normal)):
                regs.append(f)
                rp.append(i)
        ref = min(grp.pairs, key=lambda i: abs(grp.offsets[i]))
        base = _faces_of(_translate(pairs[ref].mid, -grp.offsets[ref] * grp.normal))[0]
        body = solid_of.get(pairs[grp.pairs[0]].a, 1)
        units.append(_Unit(list(grp.pairs), _group_face(base, regs), "plane", regs, rp, body, group=gi))
        outlines.setdefault(body, []).extend(e for r in regs for e in _edges_of(r))
    for k, p in enumerate(pairs):
        if k in in_group:
            continue
        full_done = False
        for mf in _faces_of(p.mid):
            if p.kind == "cylinder" and _is_full_turn(_extend(mf, p.kind, extension)):
                # pieces of one mid cylinder (split at a seam) all grow into the same full cylinder;
                # coincident arguments make the batch Boolean return nothing for every face
                if full_done:
                    continue
                full_done = True
            units.append(_Unit([k], mf, p.kind, [mf], [k], solid_of.get(p.a, 1)))
    _coplanar_outlines(geo, units, solid_of, outlines, tol)
    if tangent_chains:
        _tangent_sides(units, tol)
    exts = [_extend(u.face, u.kind, extension, u.keep_sides, u.frame) for u in units]
    for body, lines in _free_end_lines(geo, units, groups, extension, tol).items():
        outlines.setdefault(body, []).extend(lines)

    # ---- trim each body (or each cluster of touching bodies) against itself ------------------
    sharp = _sharpened(geo, pairs)  # (outer corner rounds off: walls reach the line where they meet)
    contacts = find_contacts(geo, tol) if geo.n_solids > 1 else []
    clusters = [[s] for s in range(1, geo.n_solids + 1)]
    if connect == "merge" and contacts:
        clusters = _body_clusters(geo.n_solids, contacts)
    cluster_of = {s: ci for ci, cl in enumerate(clusters) for s in cl}
    pieces_of: list = [None] * len(exts)
    by_cluster: dict[int, list[int]] = {}
    for i, u in enumerate(units):
        by_cluster.setdefault(cluster_of.get(u.body, 0), []).append(i)
    for ci, idx in sorted(by_cluster.items()):
        cl = clusters[ci]
        if len(cl) == 1:
            src = sharp if sharp is not None and sharp.n_solids == geo.n_solids else geo
            solid = src.shape if geo.n_solids == 1 else src.shape_of("solid", cl[0])
            _trim_group(idx, solid, exts, units, pairs, outlines.get(cl[0], []), pieces_of, warnings, cl[0])
            _fill_air_regions(solid, idx, units, exts, pairs, groups, pieces_of, tol)
            continue
        if not _trim_merged(geo, cl, idx, exts, units, pairs, outlines, contacts, pieces_of, warnings, solid_of):
            warnings.append(f"connect='merge': bodies {cl} could not be trimmed together; each trimmed alone "
                            "(no junctions between them)")
            for s in cl:
                sub = [i for i in idx if units[i].body == s]
                if sub:
                    _trim_group(sub, geo.shape_of("solid", s), exts, units, pairs, outlines.get(s, []), pieces_of,
                                warnings, s)
                    _fill_air_regions(geo.shape_of("solid", s), sub, units, exts, pairs, groups, pieces_of, tol)
            continue
        _fill_air_regions(_compound([geo.shape_of("solid", s) for s in cl]), idx, units, exts, pairs, groups,
                          pieces_of, tol)
    from .geometry import _occ

    cand: list[tuple[int, int, object]] = []  # (unit index, pair index, piece)
    over: list[bool] = []  # piece overlaps its own original mid face
    for i, (pcs, u) in enumerate(zip(pieces_of, units, strict=True)):
        probes = [_FaceProbe(m, tol) for m in u.originals] if pcs else []  # (once per unit: UV tests, boxed)
        for pc in pcs:
            pc = _occ.DOWNCAST["face"](pc)
            pts = _sample_points(pc)
            cand.append((i, u.pairs[0], pc))
            over.append(bool(len(pts)) and any(pr.contains(q) for q in pts for pr in probes))
    was_over = list(over)
    kept_idx = _rejoin_cut_pieces(cand, over, pairs, tol, units, groups)
    for c in sorted(set(np.flatnonzero(was_over).tolist()) - kept_idx):  # a foot inside a stepped plate: the plate's
        u = units[cand[c][0]]
        rows = [(f, k) for o, k in zip(u.originals, u.region_pair, strict=True)
                for f in _faces_of(_cut(o, cand[c][2]) or o)]
        u.originals, u.region_pair = [f for f, _k in rows], [k for _f, k in rows]

    # ---- keep: one face per distinct piece, with the pair (region) it stands for ----------------
    keep: list = []
    keep_pairs: list[list[int]] = []
    keep_units: list[list[int]] = []
    seen: dict[int, list[int]] = {}  # shape hash -> indices into keep (IsSame within a bucket)
    dropped = []
    for c, (i, k, pc) in enumerate(cand):
        if c not in kept_idx:
            dropped.append((k, pc))
            continue
        if units[i].group is not None:
            k = _region_of(pc, units[i], tol)
        bucket = seen.setdefault(hash(pc), [])
        j = next((x for x in bucket if keep[x].IsSame(pc)), None)
        if j is None:
            bucket.append(len(keep))
            keep.append(pc)
            keep_pairs.append([k])
            keep_units.append([i])
        else:
            if k not in keep_pairs[j]:
                keep_pairs[j].append(k)
            if i not in keep_units[j]:
                keep_units[j].append(i)
    if not keep:
        raise MidsurfaceError("no mid-surface piece survived trimming")
    thick_of = [float(np.mean([pairs[k].thickness for k in ks])) for ks in keep_pairs]
    for ks, t in zip(keep_pairs, thick_of, strict=True):
        ts = {round(pairs[k].thickness, 9) for k in ks}
        if len(ts) > 1:
            warnings.append(f"a mid face is shared by pairs of different thickness {sorted(ts)}; using {t:.4g}")
    group_of = [next((units[i].group for i in us if units[i].group is not None), None) for us in keep_units]
    off_of = [float(np.mean([groups[g].offsets[k] for k in ks])) if g is not None else 0.0
              for ks, g in zip(keep_pairs, group_of, strict=True)]

    # ---- merge same-surface pieces, never across a change of thickness, offset or source ------
    from OCP.ShapeUpgrade import ShapeUpgrade_UnifySameDomain

    uni = ShapeUpgrade_UnifySameDomain(_compound(keep), True, True, False)
    keys = [(round(t, 9), round(o, 9), tuple(sorted({f for k in ks for f in (pairs[k].a, pairs[k].b)})))
            for t, o, ks in zip(thick_of, off_of, keep_pairs, strict=True)]
    for e in _class_boundaries(keep, keys):
        uni.KeepShape(e)
    uni.Build()
    clean = _drop_slits(uni.Shape())
    out = Geometry(uni.Shape() if clean is None else clean.Apply(uni.Shape()), name=f"{geo.name or 'part'}_mid",
                   length_unit=geo.length_unit)
    # thickness / offset / source per final face: from the kept pieces it was merged from
    thickness, source, offset = {}, {}, {}
    hist = uni.History()
    off_ref: dict[int, tuple[np.ndarray, float]] = {}
    for pc, ks, g, t, o in zip(keep, keep_pairs, group_of, thick_of, off_of, strict=True):
        imgs = list(hist.Modified(pc)) or [pc]
        if hist.IsRemoved(pc) and not list(hist.Modified(pc)):
            imgs = []
        for im in imgs:
            fid = out.id_of("face", im if clean is None else clean.Value(im))
            if not fid:
                continue
            if fid in thickness and abs(thickness[fid] - t) > 1e-6 * t:
                warnings.append(f"mid face {fid} merged across thicknesses {thickness[fid]:.4g}/{t:.4g}")
            thickness[fid] = t
            if g is not None:
                off_ref[fid] = (groups[g].normal, o)
            source.setdefault(fid, [])
            for k in ks:
                source[fid] += [pairs[k].a, pairs[k].b]
    ft_out = out.face_table
    for fid, (n_ref, o) in off_ref.items():
        if abs(o) > tol:  # along the final face's own normal
            offset[fid] = _snap(o if float(np.dot(ft_out.normal[fid - 1], n_ref)) >= 0 else -o)
    missing = [f for f in range(1, out.n_faces + 1) if f not in thickness]
    if missing:
        warnings.append(f"mid faces {missing} lost their thickness bookkeeping")
    used = {f for p in pairs for f in (p.a, p.b)}
    unpaired = Selection(geo, "face", [f for f in range(1, geo.n_faces + 1) if f not in used], None)
    source = {k: sorted(set(v)) for k, v in source.items()}
    res = MidsurfaceResult(out, thickness, source, pairs, unpaired, geo, warnings, {}, offset,
                           excluded + chunks, dropped, options)

    # ---- report, chunks, checks ------------------------------------------------------------
    _report(res, geo, solid_of, groups, _chunk_regions(geo, chunks, solid_of), contacts, units, keep, keep_units,
            tol, checks, connect)
    tmin = min(p.thickness for p in pairs)
    used = {int(f) for p in pairs for f in (p.a, p.b)}  # (a bend's inner radius paired with its outer is in)
    lost_r = [float(f.params["radius"]) for f in fil if f.params.get("concave") and f.params["radius"] >= 0.5 * tmin
              and not {int(x) for x in f.faces.ids} <= used]
    if lost_r:  # they stiffen the junctions of a compact part; a mid surface has none
        res.report["fillets_left_out"] = {"count": len(lost_r), "max_radius": max(lost_r)}
    if steps == "ignore":
        _stepped_warning(pairs, warnings, tol)
    res.report["seconds"] = round(time.perf_counter() - t_start, 4)
    return res


def _sharpened(geo, pairs: list[Pair]):
    """The part with its outer corner rounds and chamfers taken off where they join two plates (a box
    corner R4 outside, sharp inside - or its inner round removed for meshing): trimmed against the part
    as it is, the two walls' mid planes stop where the round cuts them, short of the line where they
    meet, and the corner stays open. Trimmed against this, they reach it. None: nothing to take off."""
    from .ops import OperationError, defeature

    a, used = geo.adjacency, {}
    for i, p in enumerate(pairs):
        for f in (p.a, p.b):
            used.setdefault(int(f), set()).add(i)
    take = []
    feats = list(geo.features.fillets()) + list(geo.features.chamfers())
    for fl in feats:
        if fl.params.get("concave"):
            continue
        fs = {int(f) for f in fl.faces.ids}
        if fs & used.keys():
            continue  # a round that is a plate itself (the outer face of a corner cylinder pair)
        blended = {int(a.pair_b[k]) for f in fs for k in a.pairs_of(f)
                   if int(a.pair_b[k]) not in fs and abs(float(a.pair_angle[k])) < 1.0}
        if fl.kind == "chamfer" or not blended:  # a chamfer meets its faces at an angle
            blended = {int(a.pair_b[k]) for f in fs for k in a.pairs_of(f) if int(a.pair_b[k]) not in fs
                       and int(a.pair_b[k]) in used}
        owners = [used.get(b) for b in blended]
        if len(blended) < 2 or any(o is None for o in owners) or len(set().union(*owners)) < 2:
            continue
        take += sorted(fs)
    if not take:
        return None
    try:
        return defeature(geo, Selection(geo, "face", sorted(set(take)), None)).geometry
    except (OperationError, RuntimeError):
        return None


def _open_corners(res: MidsurfaceResult, tol: float, solid_of=None, merged: bool = False) -> list[dict]:
    """Free edges of two mid faces at an angle to each other that come closer than the thickness and are
    not joined (no edge in common): plates that should meet at a corner and do not (an open slit along the
    corner). Faces of different bodies count only when the bodies were merged."""
    from scipy.spatial import cKDTree

    out_geo = res.geometry
    a = out_geo.adjacency
    body: dict[int, int] = {}
    for f, src in res.source.items():
        bs = {(solid_of or {}).get(int(s), 1) for s in src}
        body[f] = min(bs) if bs else 1
    nbrs = {f: {int(b) for b in a.pair_b[a.pairs_of(f)].tolist()} for f in range(1, out_geo.n_faces + 1)}
    free = np.flatnonzero(np.diff(a.edge_faces.ptr) == 1) + 1
    if len(free) < 2:
        return []
    pts, owner = [], []
    for e in free:
        if out_geo.edge_table.degenerated[e - 1]:
            continue
        f = int(a.edge_faces.row(int(e))[0])
        for q in _edge_samples(out_geo.shape_of("edge", int(e)), 7):
            pts.append(q)
            owner.append((f, int(e)))
    if len(pts) < 2:
        return []
    pts = np.asarray(pts, float)
    tmax = max(res.thickness.values()) if res.thickness else 0.0
    tree = cKDTree(pts)
    found: dict[tuple[int, int], dict] = {}
    for i, j in tree.query_pairs(r=max(tmax, 10 * tol)):
        (fi, _ei), (fj, _ej) = owner[i], owner[j]
        if fi == fj or fj in nbrs.get(fi, ()) or (not merged and body.get(fi) != body.get(fj)):
            continue
        d = float(np.linalg.norm(pts[i] - pts[j]))
        t = max(res.thickness.get(fi, 0.0), res.thickness.get(fj, 0.0))
        if not 10 * tol < d < 0.75 * t:
            continue
        ni = _surface_normal_at(out_geo.shape_of("face", fi), pts[i])
        nj = _surface_normal_at(out_geo.shape_of("face", fj), pts[j])
        if not (np.isfinite(ni).all() and np.isfinite(nj).all()) or abs(float(np.dot(ni, nj))) > np.cos(np.radians(20)):
            continue
        key = (min(fi, fj), max(fi, fj))
        if key not in found or d < found[key]["gap"]:
            found[key] = {"faces": key, "gap": d, "at": [float(x) for x in 0.5 * (pts[i] + pts[j])]}
    return sorted(found.values(), key=lambda x: x["faces"])


def _coplanar_outlines(geo, units, solid_of, outlines, tol: float) -> None:
    """Solid faces lying in a mid plane (a counterbore floor exactly at mid-depth) split that plane:
    whether the piece over such a face stays then never depends on whether another face's extension
    happened to cut it out (two of four identical counterbores came out as seat-size holes)."""
    from OCP.BRep import BRep_Tool
    from OCP.GeomAdaptor import GeomAdaptor_Surface

    ft = geo.face_table
    planes = np.array([f for f in range(1, geo.n_faces + 1) if ft.type[f - 1] == "plane"], int)
    if not len(planes):
        return
    N = np.asarray(ft.normal, float)[planes - 1]
    P = np.asarray(ft.point, float)[planes - 1]
    seen = set()
    for u in units:
        if u.kind != "plane" or u.group is not None:
            continue
        pl = GeomAdaptor_Surface(BRep_Tool.Surface_s(u.face)).Plane()
        loc, d = pl.Location(), pl.Axis().Direction()
        n, p0 = np.array([d.X(), d.Y(), d.Z()]), np.array([loc.X(), loc.Y(), loc.Z()])
        hit = (np.abs(np.abs(N @ n) - 1) < 1e-9) & (np.abs((P - p0) @ n) <= 10 * tol)
        for f in planes[hit]:
            f = int(f)
            if f in seen or solid_of.get(f, 1) != u.body:
                continue
            seen.add(f)
            outlines.setdefault(u.body, []).extend(_edges_of(geo.shape_of("face", f)))


def _free_end_lines(geo, units, groups, delta: float, tol: float) -> dict[int, list]:
    """{body: [edges]}: where a plate ends free (a wall's side, a rib's end) and runs on into another plate,
    its side line carried on into that plate, in its own plane.

    An extended mid face is trimmed by the solid, so inside the plate it stands on nothing ends it: a wall
    40 wide on a base 80 wide got *fins*, 12 mm wide and half a base thickness high, at both ends (joined to
    the wall's own piece, so nothing could drop them). Cut along these lines they are pieces of their own,
    beside the original and inside the other plate: overhangs. Straight sides of planes only."""
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeEdge
    from OCP.gp import gp_Pnt

    out: dict[int, list] = {}
    solids: dict[int, _Classifier] = {}
    for u in units:
        if u.kind != "plane":
            continue
        if u.body not in solids:
            solids[u.body] = _Classifier(geo.shape_of("solid", u.body) if geo.n_solids > 1 else geo.shape, tol)
        cl = solids[u.body]
        probes = [_FaceProbe(f, tol) for f in u.originals]
        for f, k in zip(u.originals, u.region_pair, strict=True):
            lift = np.zeros(3)  # from the reference plane to the region's own mid plane
            if u.group is not None:
                lift = groups[u.group].offsets[k] * np.asarray(groups[u.group].normal, float)
            n = None
            for e in _edges_of(f):
                m, d, length, line = _edge_info(e)
                if not line or length <= 100 * tol or not np.isfinite(d).all():
                    continue
                if n is None:
                    n = _surface_normal_at(f, m)
                w = np.cross(n, d)
                h = max(min(1e-2 * length, 1e-2 * delta), 20 * tol)
                if any(pr.contains(m + h * w) for pr in probes):
                    w = -w
                    if any(pr.contains(m + h * w) for pr in probes):  # a line between two regions
                        continue
                if cl.inside(m + lift + h * w):
                    continue  # the side runs into other material (a junction, a fillet): no free end
                for s in (1.0, -1.0):
                    a = m + s * 0.5 * length * d
                    on = [a + x * s * d for x in (0.02 * delta, 0.1 * delta, 0.3 * delta, 0.6 * delta)]
                    if any(pr.contains(on[0]) for pr in probes) or not any(cl.inside(q + lift) for q in on):
                        continue  # runs on in the plate itself, or into the open
                    b = a + s * (delta + 10 * tol) * d
                    mk = BRepBuilderAPI_MakeEdge(gp_Pnt(*map(float, a)), gp_Pnt(*map(float, b)))
                    if mk.IsDone():
                        out.setdefault(u.body, []).append(mk.Edge())
    return out


def _excluded_pairs(pairs: list[Pair], spec) -> set[int]:
    """ids of the pairs ``exclude_pairs`` names: (a, b) tuples, Pair objects or a face selection."""
    if spec is None:
        return set()
    if hasattr(spec, "ids"):  # a selection: every pair with a face in it
        fs = {int(f) for f in spec.ids}
        return {id(p) for p in pairs if {p.a, p.b} & fs}
    out = set()
    for x in spec:
        if isinstance(x, Pair):
            out |= {id(p) for p in pairs if {p.a, p.b} == {x.a, x.b}}
        elif hasattr(x, "ids"):
            fs = {int(f) for f in x.ids}
            out |= {id(p) for p in pairs if {p.a, p.b} & fs}
        else:
            a, b = (int(v) for v in x)
            out |= {id(p) for p in pairs if {p.a, p.b} == {a, b}}
    return out


def _group_face(base, regions):
    """The reference plane face of a stepped plate covering all its regions (the box of the
    regions in the reference plane's own parameters)."""
    from OCP.BRep import BRep_Tool
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeFace
    from OCP.GeomAdaptor import GeomAdaptor_Surface

    surf = BRep_Tool.Surface_s(base)
    pos = GeomAdaptor_Surface(surf).Plane().Position()
    o = np.array([pos.Location().X(), pos.Location().Y(), pos.Location().Z()])
    X = np.array([pos.XDirection().X(), pos.XDirection().Y(), pos.XDirection().Z()])
    Y = np.array([pos.YDirection().X(), pos.YDirection().Y(), pos.YDirection().Z()])
    P = np.vstack([_boundary_points(f) for f in regions])
    u, v = (P - o) @ X, (P - o) @ Y
    mk = BRepBuilderAPI_MakeFace(surf, float(u.min()), float(u.max()), float(v.min()), float(v.max()), 1e-7)
    if not mk.IsDone():
        raise MidsurfaceError("could not build a stepped plate's reference face")
    return mk.Face()


def _trim_group(idx, solid, exts, units, pairs, extra, pieces_of, warnings, label) -> None:
    sub = [exts[i] for i in idx]
    got = _trim_and_split(sub, solid, extra)
    if got is not None and any(not pcs for pcs in got):
        # the batch Boolean can drop faces without failing: check the empty ones alone
        lost = [j for j, pcs in enumerate(got) if not pcs
                and (lambda c: c is not None and _faces_of(c))(_common(sub[j], solid))]
        if lost:
            warnings.append(f"batch trim dropped {len(lost)} mid face(s) on solid {label}; trimmed one by one")
            got = None
    if got is None:  # batch Boolean failed: trim one by one, then split against each other
        got = _trim_and_split_slow(sub, solid, pairs, [units[i].pairs[0] for i in idx], warnings, extra)
    for i, pcs in zip(idx, got, strict=True):
        pieces_of[i] = pcs


def _region_of(piece, unit: _Unit, tol: float) -> int:
    """The pair (region) of a stepped plate a kept piece stands for: the region it lies in, else
    the nearest (a piece grown into a junction)."""
    pts = _sample_points(piece, 3)
    for f, k in zip(unit.originals, unit.region_pair, strict=True):
        if len(pts) and _point_in_face(f, pts[0], 10 * tol):
            return k
    d = [min(_dist_to_shape(f, p) for p in pts) if len(pts) else np.inf for f in unit.originals]
    return unit.region_pair[int(np.argmin(d))]


def _drop_slits(shape):
    """A ``BRepTools_ReShape`` that takes lines out of the inside of a face that no other face uses (where a
    dropped fin met the plate), or None if there are none. A junction's line inside a plate stays."""
    from OCP.BRepTools import BRepTools_ReShape
    from OCP.TopAbs import TopAbs_EDGE, TopAbs_INTERNAL, TopAbs_WIRE
    from OCP.TopExp import TopExp_Explorer

    seen: dict[int, list] = {}  # edge hash -> [(edge, {face numbers}, internal everywhere)]
    faces = _faces_of(shape)
    for k, f in enumerate(faces):
        ex = TopExp_Explorer(f, TopAbs_EDGE)
        while ex.More():
            e = ex.Current()
            inner = e.Orientation() == TopAbs_INTERNAL
            row = next((r for r in seen.setdefault(hash(e), []) if r[0].IsSame(e)), None)
            if row is None:
                seen[hash(e)].append([e, {k}, inner])
            else:
                row[1].add(k)
                row[2] = row[2] and inner
            ex.Next()
    slits = [r[0] for rows in seen.values() for r in rows if len(r[1]) == 1 and r[2]]
    if not slits:
        return None
    out = BRepTools_ReShape()
    for f in faces:  # a wire made of slits only goes whole (an empty wire is no valid face boundary)
        ex = TopExp_Explorer(f, TopAbs_WIRE)
        while ex.More():
            es = _edges_of(ex.Current())
            if es and all(any(e.IsSame(s) for s in slits) for e in es):
                out.Remove(ex.Current())
            ex.Next()
    for e in slits:
        out.Remove(e)
    out.Apply(shape)
    return out


def _fill_air_regions(solid, idx, units, exts, pairs, groups, pieces_of, tol: float) -> None:
    """Regions of a stepped plate whose material does not reach the plate's reference plane (a pocket floor
    2.5 thick under a reference plane at 3: ``step_reference="largest"``): there the plane, trimmed by the
    solid, runs through air and the region was missing from the shell. Such a region is trimmed in its own
    mid plane and moved to the reference plane; the part that is not covered already is added, and all pieces
    of the body are split against each other once more, so the edges are shared."""
    from OCP.BRepAlgoAPI import BRepAlgoAPI_BuilderAlgo

    from .geometry import _occ
    from .ops import _to_list

    new: dict[int, list] = {}
    for i in idx:
        u = units[i]
        if u.group is None:
            continue
        g = groups[u.group]
        n = np.asarray(g.normal, float)
        out_of = {k for k in g.pairs if abs(g.offsets[k]) >= 0.5 * pairs[k].thickness - 10 * tol}
        for o in sorted({g.offsets[k] for k in out_of}):
            own = [f for f, k in zip(u.originals, u.region_pair, strict=True) if k in out_of and g.offsets[k] == o]
            sec = _common(_translate(exts[i], o * n), solid)
            if sec is None or not _faces_of(sec):
                continue
            flat = _translate(sec, -o * n)
            have = _compound(pieces_of[i]) if pieces_of[i] else None
            miss = flat if have is None else _cut(flat, have)
            if miss is None:
                continue
            probes = [_FaceProbe(f, tol) for f in own]
            for f in _faces_of(miss):
                pts = _sample_points(f)
                if len(pts) and _area(f) > 100 * tol * tol and any(pr.contains(q) for q in pts for pr in probes):
                    new.setdefault(i, []).append(f)
    if not new:
        return
    for i, fs in new.items():
        pieces_of[i] = [*pieces_of[i], *fs]
    flat = [f for i in idx for f in pieces_of[i]]
    gf = BRepAlgoAPI_BuilderAlgo()
    gf.SetArguments(_to_list(flat))
    gf.SetRunParallel(True)
    gf.SetNonDestructive(True)
    gf.Build()
    if not gf.IsDone():
        raise MidsurfaceError("joining the regions of a stepped plate failed")
    for i in idx:
        pieces_of[i] = [x for f in pieces_of[i] for x in (list(_occ.iter_list(gf.Modified(f))) or [f])]


def _class_boundaries(faces, keys) -> list:
    """Edges UnifySameDomain must keep: shared by faces of different keys (thickness, offset,
    source), or junctions (three or more faces) - merging across those would drop the edge another
    plate is joined on (a wall standing inside a plate whose junction line does not close)."""
    from OCP.TopAbs import TopAbs_EDGE
    from OCP.TopExp import TopExp_Explorer

    owners: dict[int, list[tuple[object, set]]] = {}
    for f, key in zip(faces, keys, strict=True):
        ex = TopExp_Explorer(f, TopAbs_EDGE)
        while ex.More():
            e = ex.Current()
            bucket = owners.setdefault(hash(e), [])
            slot = next((s for s in bucket if s[0].IsSame(e)), None)
            if slot is None:
                bucket.append((e, {key}, [1]))
            else:
                slot[1].add(key)
                slot[2][0] += 1
            ex.Next()
    return [e for bucket in owners.values() for e, ks, n in bucket if len(ks) > 1 or n[0] > 2]


# ======================================================================================
# 7. report and self-checks
# ======================================================================================

def _report(res: MidsurfaceResult, geo, solid_of, groups, regions, contacts, units, keep, keep_units, tol,
            checks: bool, connect) -> None:
    out, warnings, pairs = res.geometry, res.warnings, res.pairs
    ft = out.face_table
    thickness = res.thickness
    body_of_face: dict[int, int] = {}
    for f, src in res.source.items():
        bs = {solid_of.get(int(s)) for s in src} - {None}
        body_of_face[f] = min(bs) if bs else 1
    vols = geo.solid_volumes() if geo.n_solids > 1 else np.array([geo.volume()])
    v_solid = float(geo.volume())
    v_shell = sum(ft.area[f - 1] * t for f, t in thickness.items())
    ratio = v_shell / v_solid if v_solid > 0 else float("nan")
    # plates are thin compared with their extent; chunky faces kept in (keep_chunky) are chunks a
    # shell model misrepresents
    # a face is chunky when a pair it stands for is (the rule extraction used: its plate judged by
    # the plate's thickness, a pad by its height above it, a thinner region by its own thickness)
    flags = _chunky_flags(res.pairs, geo) if res.pairs else []
    chunky_pairs = [{p.a, p.b} for p, fl in zip(res.pairs, flags, strict=True) if fl]
    chunky = [(f, t, float(np.sqrt(ft.area[f - 1]))) for f, t in thickness.items()
              if any(cp <= set(res.source.get(f, [])) for cp in chunky_pairs)]
    v_chunky = sum(ft.area[f - 1] * t for f, t, _ in chunky)
    if chunky:
        warnings.append(f"{len(chunky)} mid face(s) {[f for f, _, _ in chunky][:10]} are not plate-like (extent < 4 x "
                        f"thickness, {100 * v_chunky / max(v_shell, 1e-300):.1f} % of the shell mass): "
                        "chunky regions such as bosses or counterbore floors - exclude them or keep them solid")
    # ---- chunky regions left out: the material they stand for ----------------------------------
    excluded = []
    regions = list(regions) + _lumps(geo, pairs, regions, solid_of)
    for reg in regions:
        b = reg["body"]
        mids = [(out.shape_of("face", f), thickness[f]) for f in thickness if body_of_face.get(f) == b]
        solid = geo.shape_of("solid", b) if geo.n_solids > 1 else geo.shape
        V, c = _chunk_material(reg, solid, mids, tol)
        if V <= (1e-4 if reg.get("lump") else 1e-6) * max(v_solid, 1e-300):  # under the shell already
            continue
        ext = (max(p.extent for p in reg["pairs"]) if reg["pairs"]
               else float(np.max(np.asarray(reg["box"][3:]) - np.asarray(reg["box"][:3]))))
        excluded.append({"body": int(b), "pairs": [(p.a, p.b) for p in reg["pairs"]],
                         "thickness": sorted({p.thickness for p in reg["pairs"]}),
                         "extent": round(ext, 6), "faces": reg["faces"],
                         "volume": float(V), "centroid": [float(x) for x in c],
                         "box": [float(x) for x in reg["box"]], "kind": "lump" if reg.get("lump") else "chunky"})
    if excluded:
        v_exc = sum(e["volume"] for e in excluded)
        n_l = sum(1 for e in excluded if e["kind"] == "lump")
        what = (f"{len(excluded) - n_l} chunky region(s) left out (bosses, standoffs, lugs: extent < "
                f"{CHUNKY_RATIO:g} x thickness)" if len(excluded) > n_l else "")
        if n_l:
            what += (" and " if what else "") + f"{n_l} solid lump(s) no plate stands for left out (posts, blocks)"
        warnings.append(f"{what} of the shell ({100 * v_exc / max(v_solid, 1e-300):.1f} % of the solid's "
                        "volume): report['excluded_chunky']; to_shells(..., chunky_masses=True) adds them as point "
                        "masses" + (", keep_chunky=True extracts the chunky ones" if len(excluded) > n_l else ""))
    # ---- per body ------------------------------------------------------------------------------
    bodies = {}
    for s in range(1, geo.n_solids + 1):
        fs = [f for f in thickness if body_of_face.get(f) == s]
        vs = float(sum(ft.area[f - 1] * thickness[f] for f in fs))
        vb = float(vols[s - 1])
        rb = vs / vb if vb > 0 else float("nan")
        ve = sum(e["volume"] for e in excluded if e["body"] == s)
        vc = sum(ft.area[f - 1] * t for f, t, _ in chunky if body_of_face.get(f) == s)
        bodies[s] = {"solid_volume": vb, "shell_volume": vs, "mass_ratio": float(rb),
                     "mass_ratio_with_chunks": float((vs + ve) / vb) if vb > 0 else float("nan"),
                     "pairs": sum(1 for p in pairs if solid_of.get(p.a) == s), "mid_faces": len(fs),
                     "thicknesses": sorted({round(float(thickness[f]), 9) for f in fs}),
                     "excluded_chunky": sum(1 for e in excluded if e["body"] == s),
                     "plate_like": bool(fs) and bool(abs(rb - 1) <= 0.10 and vc <= 0.05 * max(vs, 1e-300))}
        who = f"body {s}: " if geo.n_solids > 1 else ""
        if fs and vb > 0 and abs(rb - 1) > 0.05:
            warnings.append(f"{who}the shell carries {100 * rb:.1f} % of the solid's mass (area x thickness "
                            f"{vs:.4g} vs volume {vb:.4g}): material that is not plate-like is missing "
                            f"(see unpaired, excluded_chunky), overlaps at joints are counted twice, or "
                            "countersinks / counterbores / edge chamfers are not in the mid-plane section")
        elif not fs and geo.n_solids > 1:
            warnings.append(f"{who}no mid face (not a plate part)")
    v_exc_all = sum(e["volume"] for e in excluded)
    solid_area = geo.area()
    used = {f for p in pairs for f in (p.a, p.b)}
    paired_area = sum(geo.face_table.area[f - 1] for f in used)
    res.report.update({
        "mass_ratio": float(ratio),
        "mass_ratio_with_chunks": float((v_shell + v_exc_all) / v_solid) if v_solid else float("nan"),
        "shell_volume": float(v_shell), "solid_volume": v_solid,
        "paired_area_fraction": float(paired_area / solid_area) if solid_area else float("nan"),
        "thicknesses": sorted({round(float(t), 9) for t in thickness.values()}),
        "mid_faces": out.n_faces, "pairs": len(pairs), "unpaired_faces": len(res.unpaired),
        "chunky_faces": [f for f, _, _ in chunky], "excluded_chunky": excluded,
        "steps": [g.describe(pairs) for g in groups], "offsets": {int(k): float(v) for k, v in res.offset.items()},
        "contacts": contacts, "connect": connect or "none", "bodies": bodies,
        "plate_like": bool(all(b["plate_like"] for b in bodies.values() if b["mid_faces"])
                           and v_chunky <= 0.05 * max(v_shell, 1e-300))})
    if contacts and connect != "merge":
        bs = sorted({tuple(c["bodies"]) for c in contacts})
        warnings.append(f"bodies {bs} touch ({len(contacts)} contact face pair(s), report['contacts']) and are not "
                        "connected in the shell model: tie them in the FE problem, or midsurface(connect='merge')")
    if checks:
        res.report["checks"] = _self_checks(res, geo, solid_of, units, keep, keep_units, tol)
        _check_warnings(res)


def _self_checks(res: MidsurfaceResult, geo, solid_of, units, keep, keep_units, tol) -> dict:
    """Silent failures made loud: (1) per pair, the area of its own mid face that no kept piece
    covers; (2) free mid edges with material on both sides (a false hole or a crack)."""
    lost = []
    kept_of_unit: dict[int, list[int]] = {}
    for j, us in enumerate(keep_units):
        for i in us:
            kept_of_unit.setdefault(i, []).append(j)
    pairs = res.pairs
    for i, u in enumerate(units):
        pcs = [keep[j] for j in kept_of_unit.get(i, [])]
        probes = [_FaceProbe(pc, tol) for pc in pcs]  # (once per unit; per original only the pieces near it)
        for orig, k in zip(u.originals, u.region_pair, strict=True):
            a0 = _area(orig)
            if a0 <= 0:
                continue
            ob = _FaceProbe(orig, tol).box
            near = [j for j, pr in enumerate(probes) if np.all(pr.box[:3] <= ob[3:]) and np.all(pr.box[3:] >= ob[:3])]
            miss = _uncovered(orig, [pcs[j] for j in near], tol, probes=[probes[j] for j in near])
            if miss is None:
                continue
            area, where = miss
            if area > max(1e-4 * a0, 100 * tol * tol):
                lost.append({"pair": (pairs[k].a, pairs[k].b), "thickness": pairs[k].thickness,
                             "area": float(area), "fraction": float(area / a0), "at": [float(x) for x in where]})
    return {"lost_area": lost, "false_holes": _false_holes(res, geo, solid_of, tol),
            "open_corners": _open_corners(res, tol, solid_of, res.options.get("connect") == "merge")}


def _uncovered(orig, pieces, tol: float, n: int = 400, probes=None):
    """(area, centroid) of the part of ``orig`` no piece covers, or None if fully covered: exact (a
    Boolean of the face and its kept pieces) up to 400 edges, sampled beyond that (cost independent
    of the hole count; misses only losses below ~1/400 of the face)."""
    if not pieces:
        return _area_centroid(orig)
    pts = _sample_points(orig, n)
    probes = [_FaceProbe(pc, tol) for pc in pieces] if probes is None else probes
    miss = [p for p in pts if not any(pr.contains(p) for pr in probes)] if len(pts) else []
    est = (_area(orig) * len(miss) / len(pts), np.mean(miss, axis=0)) if miss else None
    if len(_edges_of(orig)) <= 400:  # exact area, checked against the samples (a Boolean of faces on
        cut = _cut(orig, _compound(pieces))  # surfaces parametrised differently can fail silently)
        if cut is not None:
            if not _faces_of(cut):
                return None if est is None or est[0] <= 2.0 / max(len(pts), 1) * _area(orig) else est
            exact = _area_centroid(cut)
            if est is not None or exact[0] <= 0.5 * _area(orig) / max(len(pts), 1):
                return exact
            # the Boolean says lost, every sample says covered: trust the samples
            return None
    return est


def _false_holes(res: MidsurfaceResult, geo, solid_of, tol: float) -> list[dict]:
    """Free mid edges with material on both sides at the mid surface: a hole that is not in the
    part, or a crack between mid faces. Probed just beyond the edge, both ways, in its own body.
    Circles on a bore of the solid (holes) are real edges and not probed."""
    out_geo = res.geometry
    a = out_geo.adjacency
    free = np.flatnonzero(np.diff(a.edge_faces.ptr) == 1) + 1
    if not len(free):
        return []
    et = out_geo.edge_table
    bores = _BoreIndex(geo, tol)
    classifiers: dict[int, _Classifier] = {}
    found = []
    for e in free:
        f = int(a.edge_faces.row(int(e))[0])
        t = float(res.thickness.get(f, 0.0))
        if t <= 0 or et.degenerated[e - 1]:
            continue
        if et.type[e - 1] == "circle" and bores.has(et.center[e - 1], et.axis_dir[e - 1], float(et.radius[e - 1])):
            continue
        from OCP.BRep import BRep_Tool

        if BRep_Tool.IsClosed_s(out_geo.shape_of("edge", int(e)), out_geo.shape_of("face", f)):
            continue  # the seam of a closed face (a tube's mid cylinder): not a free edge
        src = res.source.get(f, [])
        body = solid_of.get(int(src[0]), 1) if src else 1
        if body not in classifiers:
            classifiers[body] = _Classifier(geo.shape_of("solid", body) if geo.n_solids > 1 else geo.shape, tol)
        m, tan, _length, _line = _edge_info(out_geo.shape_of("edge", int(e)))
        n = _surface_normal_at(out_geo.shape_of("face", f), m)
        if not (np.isfinite(tan).all() and np.isfinite(n).all()):
            continue
        w = np.cross(tan, n)
        if np.linalg.norm(w) == 0:
            continue
        w /= np.linalg.norm(w)
        c = m + float(res.offset.get(f, 0.0)) * n  # the material's own mid plane (offset regions)
        dlt = max(0.25 * t, 100 * tol)
        cl = classifiers[body]
        if cl.inside(c + dlt * w) and cl.inside(c - dlt * w):
            found.append({"edge": int(e), "face": f, "at": [float(x) for x in m], "thickness": t})
    return found


class _BoreIndex:
    """Cylinder faces of the solid by axis line and radius: is a mid circle on a bore?"""

    def __init__(self, geo, tol: float):
        ft = geo.face_table
        self.tol = tol
        self.rows = []
        for f in range(1, geo.n_faces + 1):
            if ft.type[f - 1] != "cylinder":
                continue
            d = ft.axis_dir[f - 1] / np.linalg.norm(ft.axis_dir[f - 1])
            if d[np.argmax(np.abs(d))] < 0:
                d = -d
            o = ft.axis_origin[f - 1]
            self.rows.append((o - np.dot(o, d) * d, d, float(ft.radius[f - 1])))
        self.tree = None
        if self.rows:
            from scipy.spatial import cKDTree

            self.tree = cKDTree(np.array([r[0] for r in self.rows]))

    def has(self, center, axis, radius: float) -> bool:
        if self.tree is None or not np.isfinite(center).all():
            return False
        d = np.asarray(axis, float) / np.linalg.norm(axis)
        if d[np.argmax(np.abs(d))] < 0:
            d = -d
        foot = center - np.dot(center, d) * d
        for j in self.tree.query_ball_point(foot, r=100 * self.tol):
            o, dd, r = self.rows[j]
            if abs(r - radius) <= 10 * self.tol and abs(float(np.dot(dd, d))) >= 1 - 1e-9:
                return True
        return False


def _check_warnings(res: MidsurfaceResult) -> None:
    ch = res.report.get("checks", {})
    for x in ch.get("lost_area", []):
        a, b = x["pair"]
        res.warnings.append(f"pair {a}/{b}: {x['area']:.4g} ({100 * x['fraction']:.1f} %) of its mid face is missing "
                            f"from the shell near {_fmt(x['at'])} - a corner or a cut-out lost in trimming")
    oc = ch.get("open_corners", [])
    if oc:
        res.warnings.append(f"{len(oc)} corner(s) where two plates come within {max(x['gap'] for x in oc):.3g} of "
                            "each other and do not meet (an open slit: the part is much softer there) at "
                            + ", ".join(_fmt(x["at"]) for x in oc[:4]) + (" ..." if len(oc) > 4 else "")
                            + " - report['checks']['open_corners']")
    fh = ch.get("false_holes", [])
    if fh:
        res.warnings.append(f"{len(fh)} free mid edge(s) with material on both sides (a hole or crack that is not "
                            "in the part, or a mid face sticking out into another plate) at "
                            + ', '.join(_fmt(x['at']) for x in fh[:4])
                            + (" ..." if len(fh) > 4 else "") + " - report['checks']['false_holes']")


def _fmt(p) -> str:
    return "(" + ", ".join(f"{float(x):.4g}" for x in p) + ")"


def _stepped_warning(pairs: list[Pair], warnings: list[str], tol: float) -> None:
    """Parallel, offset mid planes of the same plate (stepped thickness) overlap after extension.
    Only pairs sharing a solid face can be steps of one plate: indexed by face, no all-pairs loop."""
    by_face: dict[int, list[int]] = {}
    for i, p in enumerate(pairs):
        for f in (p.a, p.b):
            by_face.setdefault(f, []).append(i)
    done = set()
    for idx in by_face.values():
        for i in idx:
            for j in idx:
                if j <= i or (i, j) in done:
                    continue
                done.add((i, j))
                p, q = pairs[i], pairs[j]
                if not (p.kind == q.kind == "plane" and abs(p.thickness - q.thickness) > 1e3 * tol):
                    continue
                warnings.append(f"stepped thickness between pairs {p.a}/{p.b} ({p.thickness:.4g}) and "
                                f"{q.a}/{q.b} ({q.thickness:.4g}): offset mid planes overlap near the step "
                                "(steps='ignore'; steps='offset' makes them one plate with offsets)")


def _write_named_step(res: MidsurfaceResult, path):
    """STEP with each mid face named ``t=<thickness>[ off=<offset>]`` (XCAF names on sub-shapes)."""
    from OCP.IFSelect import IFSelect_RetDone
    from OCP.Interface import Interface_Static
    from OCP.STEPCAFControl import STEPCAFControl_Writer
    from OCP.STEPControl import STEPControl_AsIs
    from OCP.TCollection import TCollection_ExtendedString
    from OCP.TDataStd import TDataStd_Name
    from OCP.TDocStd import TDocStd_Document
    from OCP.XCAFDoc import XCAFDoc_DocumentTool

    geo = res.geometry
    doc = TDocStd_Document(TCollection_ExtendedString("XmlOcaf"))
    st = XCAFDoc_DocumentTool.ShapeTool_s(doc.Main())
    lab = st.AddShape(geo.shape, False)
    TDataStd_Name.Set_s(lab, TCollection_ExtendedString(f"{geo.name or 'mid'}"))
    for f in range(1, geo.n_faces + 1):
        t = res.thickness.get(f)
        if t is None:
            continue
        o = res.offset.get(f, 0.0)
        sub = st.AddSubShape(lab, geo.shape_of("face", f))
        if sub is not None and not sub.IsNull():
            TDataStd_Name.Set_s(sub, TCollection_ExtendedString(f"t={t:.6g}" + (f" off={o:.6g}" if o else "")))
    from OCP.STEPCAFControl import STEPCAFControl_Controller

    STEPCAFControl_Controller.Init_s()  # registers the write.stepcaf.* parameters
    Interface_Static.SetCVal_s("write.step.unit", "MM")
    Interface_Static.SetIVal_s("write.stepcaf.subshapes.name", 1)  # names on faces, not only the part
    w = STEPCAFControl_Writer()
    w.SetNameMode(True)
    with _quiet_occ():  # the XCAF writer prints transfer statistics to stdout
        ok = w.Transfer(doc, STEPControl_AsIs) and w.Write(str(path)) == IFSelect_RetDone
    if not ok:
        raise OSError(f"failed to write {path}")
    return path


class _quiet_occ:
    """Silence OCC's messenger (stdout printers) inside the block."""

    def __enter__(self):
        from OCP.Message import Message

        self.m = Message.DefaultMessenger_s()
        self.printers = [p for p in _occ_iter(self.m.Printers())] if hasattr(self.m, "Printers") else []
        for p in self.printers:
            self.m.RemovePrinter(p)
        return self

    def __exit__(self, *exc):
        for p in self.printers:
            self.m.AddPrinter(p)
        return False
