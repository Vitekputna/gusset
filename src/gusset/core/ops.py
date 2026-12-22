"""Geometry operations that produce a new revision plus history maps.

Every function here is pure: ``(geometry, params) -> (new_geometry, maps, extra)``.
:class:`gusset.Model` wraps them, records the :class:`~gusset.core.history.Operation` and
carries patches/sets/attributes forward.
"""

from __future__ import annotations

import os
import time
from dataclasses import dataclass, field

import numpy as np
from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeEdge
from OCP.gp import gp_Ax2, gp_Circ, gp_Dir, gp_Pnt

from .geometry import _occ
from .geometry.shape import Geometry
from .history import HistoryMap
from .select import Selection, fmt_pt

KINDS = ("solid", "face", "edge", "vertex")


class OperationError(RuntimeError):
    pass


def _try_list():
    try:
        from OCP.collections import List_TopoDS_Shape

        return List_TopoDS_Shape
    except ImportError:  # OCP 7.x
        from OCP.TopTools import TopTools_ListOfShape

        return TopTools_ListOfShape


ListOfShape = _try_list()


def _to_list(shapes):
    lst = ListOfShape()
    for s in shapes:
        lst.Append(s)
    return lst


def _shapes(lst) -> list:
    """Python list of an OCC shape list. Iterating an *empty* OCP list costs ~0.3 ms (exception
    path), which made history extraction the bottleneck of every large operation - guard it."""
    return list(_occ.iter_list(lst))


def history_from_algo(algo, old: Geometry, new: Geometry, kinds=KINDS) -> dict[str, HistoryMap]:
    """History maps from any OCC object exposing Modified/Generated/IsDeleted (or IsRemoved)."""
    is_deleted = getattr(algo, "IsDeleted", None) or algo.IsRemoved
    maps = {}
    for kind in kinds:
        hm = HistoryMap(kind, old.count(kind), new.count(kind))
        for i in range(1, old.count(kind) + 1):
            s = old.shape_of(kind, i)
            mod = sorted({new.id_of(kind, m) for m in _shapes(algo.Modified(s))} - {0})
            gen = sorted({new.id_of(kind, m) for m in _shapes(algo.Generated(s))} - {0})
            if not mod:
                same = new.id_of(kind, s)
                if same:
                    mod = [same]
            if mod:
                hm.modified[i] = mod
            if gen:
                hm.generated[i] = gen
            if not mod and not gen:
                hm.deleted.add(i)  # removed, or replaced without traceable history
            elif is_deleted(s) and not mod:
                hm.deleted.add(i)
        maps[kind] = hm
    return maps


# ======================================================================================
# imprints
# ======================================================================================

@dataclass
class ImprintResult:
    geometry: Geometry
    maps: dict[str, HistoryMap]
    created: dict[str, list[int]] = field(default_factory=dict)  # role -> new face ids
    report: dict = field(default_factory=dict)


def _split_with_edges(geo: Geometry, edges) -> tuple[Geometry, dict[str, HistoryMap]]:
    from OCP.BRepAlgoAPI import BRepAlgoAPI_Splitter

    sp = BRepAlgoAPI_Splitter()
    sp.SetArguments(_to_list([geo.shape]))
    sp.SetTools(_to_list(edges))
    sp.SetNonDestructive(True)
    sp.Build()
    if not sp.IsDone():
        raise OperationError("imprint (BRepAlgoAPI_Splitter) failed")
    new = Geometry(sp.Shape(), name=geo.name, length_unit=geo.length_unit)
    return new, history_from_algo(sp, geo, new)


def _face_sample_points(geo: Geometry, f: int) -> np.ndarray:
    a = geo.adjacency
    e = a.face_edges.row(f)
    pts = [geo.face_table.point[f - 1][None], geo.edge_table.midpoint[e - 1],
           geo.vertex_xyz[a.edge_vertices.rows_of(e) - 1]]
    pts = np.vstack(pts)
    return pts[~np.isnan(pts).any(axis=1)]


def _radial(pts: np.ndarray, o: np.ndarray, d: np.ndarray) -> np.ndarray:
    v = pts - o
    return np.linalg.norm(v - np.outer(v @ d, d), axis=1)


def _is_hole(geo: Geometry, h: int) -> bool:
    ft = geo.face_table
    o, d, p, n = ft.axis_origin[h - 1], ft.axis_dir[h - 1], ft.point[h - 1], ft.normal[h - 1]
    v = p - o
    radial = v - np.dot(v, d) * d
    return bool(np.dot(radial, n) < 0)  # material normal points toward the axis


def imprint_washers(geo: Geometry, holes: Selection, outer_radius: float | None = None,
                    ratio: float | None = None, on: Selection | None = None) -> ImprintResult:
    """Imprint concentric circles around holes on their planar rim faces.

    For every cylindrical *hole* face (boss outer faces are rejected), the rim faces are the
    planar faces perpendicular to the axis that bound the hole — directly or through coaxial
    counterbore/countersink faces — and extend beyond the rim circle (blind-hole floors are
    skipped). Each rim gets a circle of ``outer_radius`` (or ``ratio`` x hole radius,
    default 2.0). ``on`` restricts which rim faces are imprinted.
    ``created["washers"]`` are the faces inside the union of washer discs on each rim plane
    (overlapping washers included); ``report["skipped"]`` lists holes/rims that got nothing.
    """
    if holes.kind != "face":
        raise OperationError("imprint_washers needs a face selection of holes")
    if not len(holes):
        raise OperationError("imprint_washers: empty hole selection")
    if outer_radius is None and ratio is None:
        ratio = 2.0
    ft, a = geo.face_table, geo.adjacency
    tol = 1e-6 * geo.size
    tools, plan, skipped = [], [], []
    for h in holes.ids:
        h = int(h)
        if ft.type[h - 1] != "cylinder":
            raise OperationError(f"face {h} is a {ft.type[h - 1]}, not a cylindrical hole")
        if not _is_hole(geo, h):
            raise OperationError(f"face {h} is not a hole (its normal points away from the axis — a boss?)")
        r = ft.radius[h - 1]
        R = outer_radius if outer_radius is not None else ratio * r
        if R <= r:
            raise OperationError(f"washer radius {R} must exceed hole radius {r}")
        o, d = ft.axis_origin[h - 1], ft.axis_dir[h - 1]
        chain, front = {h}, [h]  # hole + coaxial counterbores / countersinks
        while front:
            nxt = []
            for f in front:
                for g_ in a.face_neighbors(f):
                    g_ = int(g_)
                    if g_ in chain or ft.type[g_ - 1] not in ("cylinder", "cone"):
                        continue
                    same_axis = (abs(abs(np.dot(ft.axis_dir[g_ - 1], d)) - 1) < 1e-6
                                 and _radial(ft.axis_origin[g_ - 1][None], o, d)[0] < 1e3 * tol)
                    if same_axis and _is_hole(geo, g_):
                        chain.add(g_)
                        nxt.append(g_)
            front = nxt
        found = False
        for f in chain:
            for e in a.face_edges.row(f):
                e = int(e)
                if geo.edge_table.type[e - 1] != "circle":
                    continue
                rc = geo.edge_table.radius[e - 1]
                for rim in a.edge_faces.row(e):
                    rim = int(rim)
                    if rim in chain or ft.type[rim - 1] != "plane":
                        continue
                    if abs(abs(np.dot(ft.axis_dir[rim - 1], d)) - 1) > 1e-6:
                        continue
                    if on is not None and rim not in on:
                        continue
                    if _radial(_face_sample_points(geo, rim), o, d).max() <= rc + 1e3 * tol:
                        skipped.append({"hole": h, "rim_face": rim, "reason": "hole floor (blind hole)"})
                        continue
                    if R <= rc + 1e3 * tol:
                        skipped.append({"hole": h, "rim_face": rim,
                                        "reason": f"washer radius {R:g} <= rim circle radius {rc:g}"})
                        continue
                    n = ft.axis_dir[rim - 1]
                    c = o + np.dot(ft.point[rim - 1] - o, d) * d  # axis point on the rim plane
                    circ = gp_Circ(gp_Ax2(gp_Pnt(*c), gp_Dir(*d)), float(R))
                    tools.append(BRepBuilderAPI_MakeEdge(circ).Edge())
                    plan.append({"hole": h, "rim_face": rim, "center": c.tolist(), "radius": float(R),
                                 "normal": n.tolist(), "axis": d.tolist()})
                    found = True
        if not found and not any(s["hole"] == h for s in skipped):
            skipped.append({"hole": h, "rim_face": None, "reason": "no planar rim face perpendicular to the axis"})
    if not tools:
        raise OperationError(f"no rim faces to imprint: {skipped}")
    keyset, uniq_tools, uniq_plan = set(), [], []
    for tl_, pl in zip(tools, plan, strict=True):
        key = tuple(round(v / tol) for v in pl["center"]) + (round(pl["radius"] / tol),)
        if key not in keyset:
            keyset.add(key)
            uniq_tools.append(tl_)
            uniq_plan.append(pl)
    new, maps = _split_with_edges(geo, uniq_tools)
    rims = sorted({p["rim_face"] for p in uniq_plan})
    cand = maps["face"].forward(rims)[0]
    nft = new.face_table
    washers = []
    for f in cand:
        f = int(f)
        if nft.type[f - 1] != "plane":
            continue
        pts = _face_sample_points(new, f)
        inside = np.zeros(len(pts), bool)
        for pl in uniq_plan:
            c, n, R, dd = (np.asarray(pl["center"]), np.asarray(pl["normal"]), pl["radius"],
                           np.asarray(pl["axis"]))
            if abs(np.dot(nft.point[f - 1] - c, n)) > 1e3 * tol:
                continue
            inside |= _radial(pts, c, dd) <= R * (1 + 1e-7) + 1e3 * tol
        if inside.all():
            washers.append(f)
    return ImprintResult(new, maps, {"washers": sorted(washers)},
                         {"circles": len(uniq_tools), "plan": uniq_plan, "washer_faces": len(washers),
                          "skipped": skipped})


def _occ_edge(s):
    from .geometry._occ import to_edge

    return to_edge(s)


def face_normal_at(geo: Geometry, faces: Selection, point) -> np.ndarray:
    """Outward normal of the selected face(s) at the point closest to ``point``."""
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeVertex
    from OCP.BRepExtrema import BRepExtrema_DistShapeShape
    from OCP.BRepGProp import BRepGProp_Face
    from OCP.gp import gp_Vec

    best = None
    v = BRepBuilderAPI_MakeVertex(gp_Pnt(*map(float, point))).Vertex()
    for i in faces.ids:
        f = geo.shape_of("face", int(i))
        dss = BRepExtrema_DistShapeShape(v, f)
        if not dss.IsDone() or dss.NbSolution() == 0:
            continue
        if best is None or dss.Value() < best[0]:
            best = (dss.Value(), f, dss)
    if best is None:
        raise OperationError("could not project the point onto the face")
    _, f, dss = best
    try:
        u, w = dss.ParOnFaceS2(1)
    except Exception:  # point projects onto an edge/vertex of the face
        from OCP.BRep import BRep_Tool
        from OCP.GeomAPI import GeomAPI_ProjectPointOnSurf

        pp = dss.PointOnShape2(1)
        proj = GeomAPI_ProjectPointOnSurf(pp, BRep_Tool.Surface_s(f))
        u, w = proj.LowerDistanceParameters()
    p, n = gp_Pnt(), gp_Vec()
    BRepGProp_Face(f).Normal(u, w, p, n)
    arr = np.array([n.X(), n.Y(), n.Z()])
    return arr / np.linalg.norm(arr)


def imprint_pad(geo: Geometry, face: Selection, center, size=None, radius: float | None = None,
                x_dir=None, normal=None) -> ImprintResult:
    """Imprint a rectangular (``size=(w, h)``) or circular (``radius``) pad on faces.

    Planar faces get the outline directly; curved faces get it projected along the face
    normal at ``center``. ``created["pad"]`` lists the faces inside the outline.
    """
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakePolygon
    from OCP.TopAbs import TopAbs_EDGE
    from OCP.TopExp import TopExp_Explorer

    if face.kind != "face" or not len(face):
        raise OperationError("imprint_pad needs a non-empty face selection")
    if (size is None) == (radius is None):
        raise OperationError("give exactly one of size=(w, h) or radius=")
    c = np.asarray(center, float)
    if normal is not None:
        n = np.asarray(normal, float)
        n = n / np.linalg.norm(n)
    else:
        near = [int(i) for i in face.ids if _point_face_distance(geo, int(i), c) <= 1e-6 * geo.size]
        normals = [face_normal_at(geo, geo.select("face", [i]), c) for i in near]
        if len(normals) > 1 and any(np.dot(normals[0], m) < 1 - 1e-6 for m in normals[1:]):
            raise OperationError("pad centre lies on an edge between faces with different normals; "
                                 "pass normal=(nx, ny, nz)")
        n = normals[0] if normals else face_normal_at(geo, face, c)
    if x_dir is None:
        x_dir = np.cross(n, [0, 0, 1]) if abs(n[2]) < 0.9 else np.cross(n, [0, 1, 0])
    xd = np.asarray(x_dir, float)
    xd = xd - np.dot(xd, n) * n
    xd /= np.linalg.norm(xd)
    yd = np.cross(n, xd)
    if radius is not None:
        wire_edges = [BRepBuilderAPI_MakeEdge(gp_Circ(gp_Ax2(gp_Pnt(*c), gp_Dir(*n), gp_Dir(*xd)),
                                                      float(radius))).Edge()]
        extent = radius
    else:
        w, h = (float(s) for s in size)
        pts = [c + sx * w / 2 * xd + sy * h / 2 * yd for sx, sy in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
        poly = BRepBuilderAPI_MakePolygon()
        for p in pts:
            poly.Add(gp_Pnt(*p))
        poly.Close()
        exp = TopExp_Explorer(poly.Wire(), TopAbs_EDGE)
        wire_edges = []
        while exp.More():
            wire_edges.append(exp.Current())
            exp.Next()
        extent = 0.5 * np.hypot(w, h)
    planar = all(geo.face_table.type[i - 1] == "plane" for i in face.ids)
    tools = wire_edges
    if not planar:
        # curved target: intersect the faces with the outline swept along the normal
        from OCP.BRepAlgoAPI import BRepAlgoAPI_Section
        from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeWire, BRepBuilderAPI_Transform
        from OCP.BRepPrimAPI import BRepPrimAPI_MakePrism
        from OCP.gp import gp_Trsf, gp_Vec

        mw = BRepBuilderAPI_MakeWire()
        for e in wire_edges:
            mw.Add(_occ_edge(e))
        d = 2.0 * extent
        tr = gp_Trsf()
        tr.SetTranslation(gp_Vec(*(-d * n)))
        wire = BRepBuilderAPI_Transform(mw.Wire(), tr, True).Shape()
        shell = BRepPrimAPI_MakePrism(wire, gp_Vec(*(2 * d * n))).Shape()
        from OCP.BRep import BRep_Builder
        from OCP.TopoDS import TopoDS_Compound

        comp, bb = TopoDS_Compound(), BRep_Builder()
        bb.MakeCompound(comp)
        for i in face.ids:
            bb.Add(comp, geo.shape_of("face", int(i)))
        sec = BRepAlgoAPI_Section(comp, shell)
        sec.Build()
        if not sec.IsDone():
            raise OperationError("intersection of the pad outline with the face failed")
        exp = TopExp_Explorer(sec.Shape(), TopAbs_EDGE)
        tools = []
        while exp.More():
            tools.append(exp.Current())
            exp.Next()
        if not tools:
            raise OperationError("pad outline does not intersect the selected face(s)")
    new, maps = _split_with_edges(geo, tools)
    imgs = maps["face"].forward(face.ids)[0]
    tol = 1e-6 * geo.size
    pad = []
    nft = new.face_table
    for f in imgs:
        f = int(f)
        pts = _face_sample_points(new, f)
        q = pts - c
        depth = q @ n
        q = q - np.outer(depth, n)
        if radius is not None:
            inside = np.linalg.norm(q, axis=1) <= radius * (1 + 1e-6) + 1e3 * tol
        else:
            inside = (np.abs(q @ xd) <= w / 2 * (1 + 1e-6) + 1e3 * tol) & \
                     (np.abs(q @ yd) <= h / 2 * (1 + 1e-6) + 1e3 * tol)
        front = np.dot(nft.normal[f - 1], n) > 0 and np.all(np.abs(depth) <= extent + 1e3 * tol)
        if inside.all() and front:
            pad.append(f)
    if not pad:
        raise OperationError("pad imprint produced no face inside the outline (outline larger than the "
                             "face, or off the face?)")
    return ImprintResult(new, maps, {"pad": sorted(pad)},
                         {"normal": n.tolist(), "x_dir": xd.tolist(), "extent": float(extent)})


def glue(geo: Geometry, tolerance: float | None = None) -> ImprintResult:
    """Make touching solids share their interface faces (conformal meshes), with history."""
    from OCP.BRepAlgoAPI import BRepAlgoAPI_BuilderAlgo

    if geo.n_solids < 2:
        raise OperationError("glue needs at least two solids")
    algo = BRepAlgoAPI_BuilderAlgo()
    algo.SetArguments(_to_list([geo.shape_of("solid", i) for i in range(1, geo.n_solids + 1)]))
    if tolerance:
        algo.SetFuzzyValue(tolerance)
    algo.SetNonDestructive(True)
    algo.Build()
    if not algo.IsDone():
        raise OperationError("glue (BRepAlgoAPI_BuilderAlgo) failed")
    new = Geometry(algo.Shape(), name=geo.name, length_unit=geo.length_unit)
    maps = history_from_algo(algo, geo, new)
    shared = int(sum(1 for f in range(1, new.n_faces + 1) if len(new.adjacency.face_solids.row(f)) > 1))
    return ImprintResult(new, maps, {}, {"solids": new.n_solids, "shared_faces": shared})


# ======================================================================================
# healing
# ======================================================================================

def heal(geo: Geometry, fix: bool = True, unify: bool = True, sew: bool = False,
         tolerance: float | None = None, keep_edges=()) -> ImprintResult:
    """Optional sewing (+ solid creation), ShapeFix, merging of same-domain faces, with history.

    ``keep_edges`` (edge ids of ``geo``) are never merged away — used to keep imprints and
    patch boundaries intact.
    """
    from OCP.ShapeFix import ShapeFix_Shape
    from OCP.ShapeUpgrade import ShapeUpgrade_UnifySameDomain

    shape = geo.shape
    cur = geo
    maps_total: dict[str, HistoryMap] | None = None
    report = {}

    def chain(step_maps):
        nonlocal maps_total
        if maps_total is None:
            maps_total = step_maps
        else:
            maps_total = {k: maps_total[k].compose(step_maps[k]) for k in KINDS}

    if sew:
        from OCP.BRepBuilderAPI import BRepBuilderAPI_Sewing

        s = BRepBuilderAPI_Sewing(tolerance or 1e-6 * geo.size)
        s.Add(shape)
        s.Perform()
        nxt = Geometry(_close_shells(s.SewedShape()), geo.name, geo.length_unit)

        class _SewHist:
            def Modified(self, sh):  # noqa: N802
                if s.IsModifiedSubShape(sh):
                    return [s.ModifiedSubShape(sh)]
                return [s.Modified(sh)] if s.IsModified(sh) else []

            def Generated(self, sh):  # noqa: N802
                return []

            def IsDeleted(self, sh):  # noqa: N802
                return False

        chain(history_from_algo(_SewHist(), cur, nxt))
        cur, shape = nxt, nxt.shape
        report["sewn_free_edges"] = s.NbFreeEdges()
    if fix:
        sf = ShapeFix_Shape(shape)
        if tolerance:
            sf.SetPrecision(tolerance)
        sf.Perform()
        nxt = Geometry(sf.Shape(), geo.name, geo.length_unit)
        chain(history_from_algo(_ReShapeHistory(sf.Context()), cur, nxt))
        cur, shape = nxt, nxt.shape
    if unify:
        usd = ShapeUpgrade_UnifySameDomain(shape, True, True, True)
        kept = 0
        for e in keep_edges:  # ids on the input geometry: follow them through earlier steps
            imgs = maps_total["edge"].images(int(e)) if maps_total is not None else [int(e)]
            for j in imgs:
                if 1 <= j <= cur.n_edges:
                    usd.KeepShape(cur.shape_of("edge", j))
                    kept += 1
        report["kept_edges"] = kept
        usd.Build()
        nxt = Geometry(usd.Shape(), geo.name, geo.length_unit)
        chain(history_from_algo(usd.History(), cur, nxt))
        cur = nxt
    report.update(faces_before=geo.n_faces, faces_after=cur.n_faces,
                  edges_before=geo.n_edges, edges_after=cur.n_edges)
    if maps_total is None:
        maps_total = {k: HistoryMap.identity(k, geo.count(k)) for k in KINDS}
    return ImprintResult(cur, maps_total, {}, report)


def _close_shells(shape):
    """Turn closed shells produced by sewing into solids (faces keep their identity)."""
    from OCP.BRep import BRep_Builder
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeSolid
    from OCP.BRepCheck import BRepCheck_Analyzer
    from OCP.TopAbs import TopAbs_SHELL, TopAbs_SOLID
    from OCP.TopExp import TopExp_Explorer
    from OCP.TopoDS import TopoDS_Compound

    from .geometry._occ import to_shell

    if TopExp_Explorer(shape, TopAbs_SOLID).More():
        return shape
    exp = TopExp_Explorer(shape, TopAbs_SHELL)
    solids, others = [], []
    while exp.More():
        sh = to_shell(exp.Current())
        exp.Next()
        if sh.Closed():
            ms = BRepBuilderAPI_MakeSolid(sh)
            if ms.IsDone() and BRepCheck_Analyzer(ms.Solid()).IsValid():
                solids.append(ms.Solid())
                continue
        others.append(sh)
    if not solids:
        return shape
    if len(solids) == 1 and not others:
        return solids[0]
    comp, b = TopoDS_Compound(), BRep_Builder()
    b.MakeCompound(comp)
    for x in solids + others:
        b.Add(comp, x)
    return comp


class _ReShapeHistory:
    """Adapter: ShapeBuild_ReShape context -> Modified/Generated/IsDeleted interface."""

    def __init__(self, ctx):
        self.h = ctx.History()

    def Modified(self, s):  # noqa: N802
        return self.h.Modified(s)

    def Generated(self, s):  # noqa: N802
        return self.h.Generated(s)

    def IsDeleted(self, s):  # noqa: N802
        return self.h.IsRemoved(s)


# ======================================================================================
# revision matching (no OCC history available: a new CAD file)
# ======================================================================================

def match_revisions(old: Geometry, new: Geometry, tol: float | None = None,
                    transform=None) -> dict[str, HistoryMap]:
    """Geometric correspondence between two unrelated revisions of a part.

    Solids first (volume, surface area, principal moments, centroid); faces then only match
    within matched solids. Faces: (1) exact — same surface type and parameters (normal /
    axis / radius), area and centroid (confidence 1.0); (2) same *support* surface with a
    changed boundary (confidence 0.8, or 0.6 when the support is shared by several new faces,
    e.g. a split). Unmatched entities are reported deleted. ``transform`` (4x4) maps old
    coordinates into the new revision's frame (for parts moved as a whole).
    """
    # L is an *absolute floor* (CAD/STEP round-off); every comparison also scales with the size of
    # the feature itself, never with the whole part, so small features in big parts don't merge.
    L = tol if tol is not None else 1e-7 * max(old.size, new.size)
    T = None if transform is None else np.asarray(transform, float).reshape(4, 4)
    maps = {"solid": _match_solids(old, new, L, T)}
    maps["face"] = _match_faces(old, new, L, T, maps["solid"])
    for kind in ("edge", "vertex"):
        maps[kind] = _match_simple(old, new, kind, L, T)
    return maps


def _xf_points(P, T):
    if T is None:
        return P
    P = np.asarray(P, float)
    return P @ T[:3, :3].T + T[:3, 3]


def _xf_dirs(D, T):
    return D if T is None else np.asarray(D, float) @ T[:3, :3].T


def _solid_sig(g: Geometry) -> tuple[np.ndarray, np.ndarray]:
    from .select import signatures

    sig = signatures(g, "solid") if g.n_solids else np.empty((0, 7))
    cen = np.array([_centroid(g, i) for i in range(1, g.n_solids + 1)]).reshape(-1, 3)
    return sig, cen


def _match_solids(old: Geometry, new: Geometry, L: float, T) -> HistoryMap:
    hm = HistoryMap("solid", old.n_solids, new.n_solids)
    so, co = _solid_sig(old)
    sn, cn = _solid_sig(new)
    co = _xf_points(co, T)
    used = np.zeros(new.n_solids, bool)
    for i in range(old.n_solids):
        own = max(abs(so[i, 1]), L)  # cube root of volume: the body's own size
        tl = max(L, 1e-6 * own)
        d = np.linalg.norm(cn - co[i], axis=1)
        same = np.all(np.abs(sn[:, 1:] - so[i, 1:]) <= np.maximum(1e-6 * np.abs(so[i, 1:]), L), axis=1)
        same &= sn[:, 3] == so[i, 3]  # identical face count
        ok = same & (d <= tl) & ~used
        if ok.sum() == 1:  # ties are ambiguous: never guess
            j = int(np.flatnonzero(ok)[0])
            used[j] = True
            hm.modified[i + 1] = [j + 1]
            hm.confidence[i + 1] = 1.0
    # changed bodies: unique nearest unmatched body whose bounding boxes overlap -> low confidence
    for i in range(old.n_solids):
        if (i + 1) in hm.modified:
            continue
        free = np.flatnonzero(~used)
        if not len(free):
            hm.deleted.add(i + 1)
            continue
        bo = _xf_bbox(_solid_bbox(old, i + 1), T)
        overlap = [j for j in free if _bbox_overlap(bo, _solid_bbox(new, j + 1), L)]
        if len(overlap) == 1:
            j = overlap[0]
            used[j] = True
            hm.modified[i + 1] = [j + 1]
            hm.confidence[i + 1] = 0.5
        else:
            hm.deleted.add(i + 1)
    return hm


def _solid_bbox(g, i):
    from .geometry.shape import _bbox

    return _bbox(g.shape_of("solid", i))


def _xf_bbox(b, T):
    if T is None:
        return b
    lo, hi = b[:3], b[3:]
    corners = np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])])
    c = _xf_points(corners, T)
    return np.r_[c.min(axis=0), c.max(axis=0)]


def _bbox_overlap(a, b, tol):
    return bool(np.all(a[:3] <= b[3:] + tol) and np.all(b[:3] <= a[3:] + tol))


def _face_solid(g: Geometry) -> list[set[int]]:
    a = g.adjacency
    return [set(a.face_solids.row(f).tolist()) for f in range(1, g.n_faces + 1)]


def _ftol(A, i, L) -> float:
    """Position tolerance for face i: scales with the face's own size, floored by L."""
    r = A.radius[i]
    own = np.sqrt(A.area[i]) if np.isnan(r) else min(np.sqrt(A.area[i]), r)
    return max(L, 1e-6 * own)


def _same_support(A, i, B, j, L, T=None) -> bool:
    """Do old face i and new face j lie on the same underlying surface?"""
    t = A.type[i]
    if B.type[j] != t:
        return False
    tl = _ftol(A, i, L)
    ang = 1e-6
    pi_ = _xf_points(A.point[i][None], T)[0]
    if t == "plane":
        n1, n2 = _xf_dirs(A.axis_dir[i][None], T)[0], B.axis_dir[j]
        return bool(np.dot(n1, n2) > 1 - ang and abs(np.dot(n1, B.point[j] - pi_)) <= tl)
    if t in ("cylinder", "cone", "torus", "sphere"):
        if abs(A.radius[i] - B.radius[j]) > tl:
            return False
        if t == "torus" and abs(A.radius2[i] - B.radius2[j]) > tl:
            return False
        if t == "cone" and abs(A.half_angle[i] - B.half_angle[j]) > 1e-4:
            return False
        o1 = _xf_points(A.axis_origin[i][None], T)[0]
        if t == "sphere":
            return bool(np.linalg.norm(o1 - B.axis_origin[j]) <= tl)
        d1, d2 = _xf_dirs(A.axis_dir[i][None], T)[0], B.axis_dir[j]
        if abs(np.dot(d1, d2)) < 1 - ang:
            return False
        v = B.axis_origin[j] - o1
        if np.linalg.norm(v - np.dot(v, d1) * d1) > tl:
            return False
        if t == "torus":
            return bool(abs(np.dot(v, d1)) <= tl)
        if t == "cone":  # apex must coincide: compare reference circles' apex positions
            return True
        return True
    # free-form: same type, nearly same area and centroid
    c1 = _xf_points(A.centroid[i][None], T)[0]
    return bool(abs(A.area[i] - B.area[j]) <= 0.05 * A.area[i]
                and np.linalg.norm(c1 - B.centroid[j]) <= 0.05 * np.sqrt(A.area[i]))


def _exact_params(A, i, B, j, L, T) -> bool:
    t = A.type[i]
    tl = _ftol(A, i, L)
    if t == "plane":
        return bool(np.dot(_xf_dirs(A.axis_dir[i][None], T)[0], B.axis_dir[j]) > 1 - 1e-6)
    if t in ("cylinder", "cone", "sphere", "torus"):
        if abs(A.radius[i] - B.radius[j]) > tl:
            return False
        if t == "torus" and abs(A.radius2[i] - B.radius2[j]) > tl:
            return False
        if t == "cone" and abs(A.half_angle[i] - B.half_angle[j]) > 1e-4:
            return False
        if t != "sphere":
            if abs(np.dot(_xf_dirs(A.axis_dir[i][None], T)[0], B.axis_dir[j])) < 1 - 1e-6:
                return False
    # oriented normal at the sample point must agree (catches coincident opposite faces)
    n1 = _xf_dirs(A.normal[i][None], T)[0]
    return bool(np.dot(n1, B.normal[j]) > 0.5) if not (np.isnan(n1).any() or np.isnan(B.normal[j]).any()) else True


class _BoxIndex:
    """Which of many bounding boxes can intersect a query box, in about log time: a KD-tree on the
    centres of the ordinary boxes; the few big ones (a plate's own faces, whose size would make every
    radius query return everything) are tested directly."""

    def __init__(self, boxes, ids=None):
        from scipy.spatial import cKDTree

        b = np.asarray(boxes, float).reshape(-1, 6)
        ok = np.isfinite(b).all(axis=1)
        self.b = b
        self.ids = np.arange(len(b)) if ids is None else np.asarray(ids, np.int64)
        c = 0.5 * (b[:, :3] + b[:, 3:])
        h = 0.5 * np.linalg.norm(b[:, 3:] - b[:, :3], axis=1)
        cut = 4.0 * float(np.median(h[ok])) if ok.any() else 0.0
        self.big = np.flatnonzero(ok & (h > cut))
        self.small = np.flatnonzero(ok & (h <= cut))
        self.odd = np.flatnonzero(~ok)  # no finite box: always a candidate
        self.tree = cKDTree(c[self.small]) if len(self.small) else None
        self.smax = float(h[self.small].max()) if len(self.small) else 0.0

    def query(self, box, tol: float = 0.0) -> np.ndarray:
        lo, hi = np.asarray(box[:3], float) - tol, np.asarray(box[3:], float) + tol
        if not (np.isfinite(lo).all() and np.isfinite(hi).all()):
            return self.ids[np.sort(np.concatenate([self.small, self.big, self.odd]))]
        qc, qh = 0.5 * (lo + hi), 0.5 * float(np.linalg.norm(hi - lo))
        near = self.small[self.tree.query_ball_point(qc, qh + self.smax)] if self.tree is not None \
            else np.zeros(0, np.int64)
        cand = np.concatenate([np.asarray(near, np.int64), self.big])
        m = np.all(self.b[cand, :3] <= hi, axis=1) & np.all(self.b[cand, 3:] >= lo, axis=1)
        return self.ids[np.sort(np.concatenate([cand[m], self.odd]))]


def _xf_box(box, T):
    if T is None:
        return np.asarray(box, float)
    lo, hi = np.asarray(box[:3], float), np.asarray(box[3:], float)
    corners = np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])])
    q = _xf_points(corners, T)
    return np.concatenate([q.min(axis=0), q.max(axis=0)])


def _match_faces(old: Geometry, new: Geometry, L: float, T=None, solids: HistoryMap | None = None) -> HistoryMap:
    from scipy.spatial import cKDTree

    A, B = old.face_table, new.face_table
    hm = HistoryMap("face", old.n_faces, new.n_faces)
    used = np.zeros(new.n_faces, bool)
    cA = _xf_points(A.centroid, T)
    fs_old, fs_new = _face_solid(old), _face_solid(new)

    def solid_ok(i, j):
        if solids is None or not fs_old[i]:
            return True
        imgs = {s for s0 in fs_old[i] for s in solids.modified.get(s0, [])}
        return bool(imgs & fs_new[j]) if imgs else False

    # exact matches: same type, centroid and area (KD-tree on the new centroids: linear overall)
    vb = np.flatnonzero(np.isfinite(B.centroid).all(axis=1))
    tree = cKDTree(B.centroid[vb]) if len(vb) else None
    tls = np.array([_ftol(A, i, L) for i in range(old.n_faces)])
    for i in range(old.n_faces):
        if tree is None or not np.isfinite(cA[i]).all():
            continue
        cand = vb[tree.query_ball_point(cA[i], tls[i])] if len(vb) else np.zeros(0, np.int64)
        cand = np.asarray(cand, np.int64)
        if not len(cand):
            continue
        ok = (B.type[cand] == A.type[i]) & (np.abs(B.area[cand] - A.area[i]) <= 1e-6 * A.area[i] + L * L)
        ok &= ~used[cand]
        hits = [int(j) for j in np.sort(cand[ok]) if _exact_params(A, i, B, int(j), L, T) and solid_ok(i, int(j))]
        if len(hits) == 1:  # ties (coincident duplicate faces) are ambiguous: never guess
            used[hits[0]] = True
            hm.modified[i + 1] = [hits[0] + 1]
            hm.confidence[i + 1] = 1.0
    # split / trimmed faces: same surface and overlapping footprints; footprints that overlap have
    # overlapping boxes, so only those candidates are tested
    free_new = np.flatnonzero(~used)
    idx = _BoxIndex(B.bbox[free_new], free_new) if len(free_new) else None
    for i in range(old.n_faces):
        if (i + 1) in hm.modified:
            continue
        tl = _ftol(A, i, L)
        near = idx.query(_xf_box(A.bbox[i], T), 10 * tl) if idx is not None else []
        cand = [int(j) for j in near if _same_support(A, i, B, int(j), L, T) and solid_ok(i, int(j))
                and _footprints_overlap(old, i + 1, new, int(j) + 1, tl, T)]
        if cand:
            hm.modified[i + 1] = [c + 1 for c in cand]
            hm.confidence[i + 1] = 0.8 if len(cand) == 1 else 0.6
        else:
            hm.deleted.add(i + 1)
    return hm


def _point_face_distance(geo: Geometry, fid: int, point) -> float:
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeVertex
    from OCP.BRepExtrema import BRepExtrema_DistShapeShape

    v = BRepBuilderAPI_MakeVertex(gp_Pnt(*map(float, point))).Vertex()
    d = BRepExtrema_DistShapeShape(v, geo.shape_of("face", fid))
    return float(d.Value()) if d.IsDone() else np.inf


def _closest_on_faces(geo: Geometry, fids, point):
    """(distance, closest point) from ``point`` to the faces ``fids``."""
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeVertex
    from OCP.BRepExtrema import BRepExtrema_DistShapeShape

    v = BRepBuilderAPI_MakeVertex(gp_Pnt(*map(float, point))).Vertex()
    best = (np.inf, None)
    for f in fids:
        d = BRepExtrema_DistShapeShape(v, geo.shape_of("face", int(f)))
        if d.IsDone() and d.NbSolution() and d.Value() < best[0]:
            q = d.PointOnShape2(1)
            best = (float(d.Value()), np.array([q.X(), q.Y(), q.Z()]))
    return best


def _footprints_overlap(old: Geometry, i: int, new: Geometry, j: int, tol: float, T=None) -> bool:
    """Same-support faces share area if either one's interior point lies on the other."""
    p_old = _xf_points(old.face_table.point[i - 1][None], T)[0]
    if _point_face_distance(new, j, p_old) <= tol:
        return True
    p_new = new.face_table.point[j - 1]
    if T is not None:
        Ti = np.linalg.inv(T)
        p_new = p_new @ Ti[:3, :3].T + Ti[:3, 3]
    return _point_face_distance(old, i, p_new) <= tol


def _match_simple(old: Geometry, new: Geometry, kind: str, L: float, T=None) -> HistoryMap:
    hm = HistoryMap(kind, old.count(kind), new.count(kind))
    if kind == "vertex":
        a, b = _xf_points(old.vertex_xyz, T), new.vertex_xyz
        ma, mb = np.zeros(len(a)), np.zeros(len(b))
    else:
        a, b = _xf_points(old.edge_table.midpoint, T), new.edge_table.midpoint
        ma, mb = old.edge_table.length, new.edge_table.length
    from scipy.spatial import cKDTree

    used = np.zeros(len(b), bool)
    vb = np.flatnonzero(np.isfinite(b).all(axis=1)) if len(b) else np.zeros(0, np.int64)
    tree = cKDTree(b[vb]) if len(vb) else None
    for i in range(len(a)):
        if np.isnan(a[i]).any() or tree is None:
            hm.deleted.add(i + 1)
            continue
        tl = max(L, 1e-6 * abs(ma[i]))
        cand = np.asarray(vb[tree.query_ball_point(a[i], tl)], np.int64)
        ok = cand[(np.abs(mb[cand] - ma[i]) <= 1e-6 * abs(ma[i]) + L) & ~used[cand]] if len(cand) else cand
        if len(ok) == 1:
            j = int(ok[0])
            used[j] = True
            hm.modified[i + 1] = [j + 1]
            hm.confidence[i + 1] = 1.0
        else:
            hm.deleted.add(i + 1)
    return hm


def _centroid(g: Geometry, i: int) -> np.ndarray:
    from OCP.BRepGProp import BRepGProp
    from OCP.GProp import GProp_GProps

    p = GProp_GProps()
    BRepGProp.VolumeProperties_s(g.shape_of("solid", i), p)
    c = p.CentreOfMass()
    return np.array([c.X(), c.Y(), c.Z()])


# ======================================================================================
# defeaturing, hole fill / resize
# ======================================================================================

def _check_valid(shape, what: str) -> None:
    from OCP.BRepCheck import BRepCheck_Analyzer

    if not BRepCheck_Analyzer(shape).IsValid():
        raise OperationError(f"{what} produced an invalid solid; nothing was changed")


def _face_loops(geo: Geometry, f: int, cache: dict):
    """(outer wire, [wire], {edge id: wire index}, [edge-id set per wire]) of face ``f``, cached."""
    from OCP.BRepTools import BRepTools
    from OCP.TopAbs import TopAbs_EDGE
    from OCP.TopExp import TopExp_Explorer
    from OCP.TopoDS import TopoDS_Iterator

    if f not in cache:
        F = geo.shape_of("face", f)
        wires, sets, e2w = [], [], {}
        it = TopoDS_Iterator(F)
        while it.More():
            w = it.Value()
            ex, we = TopExp_Explorer(w, TopAbs_EDGE), set()
            while ex.More():
                we.add(geo.id_of("edge", ex.Current()))
                ex.Next()
            for e in we:
                e2w[e] = len(wires)
            wires.append(w)
            sets.append(we)
            it.Next()
        cache[f] = (BRepTools.OuterWire_s(F), wires, e2w, sets)
    return cache[f]


def _island_loops(geo: Geometry, ids: list[int], cache: dict | None = None):
    """If the faces ``ids`` meet the rest of the part only along *complete inner loops* of the
    remaining faces (holes, bosses, pockets, counterbores sitting inside one face each), return
    those wires; else None. Removing such a region is purely topological: drop the faces and the
    loops, and every surrounding face is restored to its own surface - exactly what defeaturing
    would produce, in time linear in the number of removed faces."""
    cache = {} if cache is None else cache
    a = geo.adjacency
    S = set(ids)
    boundary: dict[int, int] = {}
    for e in np.unique(a.face_edges.rows_of(np.asarray(ids, np.int64))).tolist():
        fs = a.edge_faces.row(e).tolist()
        out = [f for f in fs if f not in S]
        if not out:
            continue
        if len(fs) != 2:
            return None  # free or non-manifold edge on the boundary
        boundary[e] = out[0]
    if not boundary:
        return None  # a whole shell: not an island
    by_face: dict[int, set[int]] = {}
    for e, f in boundary.items():
        by_face.setdefault(f, set()).add(e)
    loops = []
    for f, es in by_face.items():
        outer, wires, e2w, sets = _face_loops(geo, f, cache)
        for k in sorted({e2w.get(e, -1) for e in es}):
            if k < 0 or not sets[k] <= es:
                return None  # the boundary runs along ordinary face edges (fillet, step, ...)
            if not outer.IsNull() and wires[k].IsSame(outer):
                return None  # the feature is the face's outer boundary
            loops.append(wires[k])
    return loops


def _remove_islands(geo: Geometry, ids: list[int], cache: dict | None = None):
    """Fast linear-time removal (see :func:`_island_loops`); None if not applicable or invalid."""
    from OCP.BRepCheck import BRepCheck_Analyzer
    from OCP.BRepTools import BRepTools_ReShape

    loops = _island_loops(geo, ids, cache)
    if loops is None:
        return None
    rs = BRepTools_ReShape()
    hosts = set()
    for w in loops:
        rs.Remove(w)
    for f in ids:
        rs.Remove(geo.shape_of("face", f))
    S = set(ids)
    for e in np.unique(geo.adjacency.face_edges.rows_of(np.asarray(ids, np.int64))).tolist():
        hosts.update(int(f) for f in geo.adjacency.edge_faces.row(e).tolist() if f not in S)
    try:
        shape = rs.Apply(geo.shape)
    except Exception:  # noqa: BLE001 - OCC refused; the general algorithm decides
        return None
    if shape.IsNull():
        return None
    # the host faces keep their surfaces and lose complete inner loops: closed/oriented shells plus
    # the rebuilt host faces (linear wire checks on big ones) - the whole-solid analyzer is quadratic in
    # the loops left on a host face (fill a third of 4800 holes: 19 s)
    if len(ids) + len(hosts) > 0.5 * geo.n_faces:
        if not BRepCheck_Analyzer(shape).IsValid():
            return None
    elif not _valid_rebuilt(shape, [rs.Value(geo.shape_of("face", f)) for f in sorted(hosts)]):
        return None
    new = Geometry(shape, name=geo.name, length_unit=geo.length_unit)
    if new.n_solids != geo.n_solids:
        return None
    return new, history_from_algo(_ReShapeHistory(rs), geo, new)


def defeature(geo: Geometry, faces: Selection, method: str = "auto", keep_neighbours: bool = True) -> ImprintResult:
    """Remove the given faces and close the gap by extending their neighbours. Fillets, chamfers,
    holes, bosses, pockets and steps go; the request is refused - never half-done - if any face
    cannot be removed or the result is invalid.

    ``method="auto"`` removes *island* features (anything meeting the part only along complete
    inner loops of other faces: holes, counterbores, bosses, pockets) topologically in linear
    time and hands the rest to OCC's ``BRepAlgoAPI_Defeaturing``; ``"occ"`` forces the latter.

    A hole filled here never lengthens another hole that ends in it: closing a bore by extending its
    neighbours would run a riser that ended in a gallery on through the far wall. Such holes then end
    at the filled bore's surface (``keep_neighbours=False``: as OCC has it, for callers that check)."""
    try:
        res = _defeature_plain(geo, faces, method)
    except OccTimeout:
        raise
    except OperationError:
        reb = _fill_by_rebuild(geo, [int(f) for f in faces.ids], method)  # (two drill points that meet)
        if reb is None:
            raise
        return reb
    if keep_neighbours:
        kept = _fill_keeping_neighbours(geo, [int(f) for f in faces.ids], res, method)
        if kept is not None:
            return kept
    return res


def _defeature_plain(geo: Geometry, faces: Selection, method: str = "auto") -> ImprintResult:
    ids = [int(f) for f in faces.ids]
    if not ids:
        raise OperationError("defeature: no faces given")
    if method not in ("auto", "occ"):
        raise ValueError("method must be 'auto' or 'occ'")
    rest = ids
    if method == "auto":
        fast = _fast_islands(geo, ids)
        if fast is not None:
            mid, maps0, rest = fast
            if not rest:
                rep = {"removed_faces": len(ids), "faces": f"{geo.n_faces} -> {mid.n_faces}",
                       "volume_change": float(mid.volume() - geo.volume()), "method": "topological"}
                return ImprintResult(mid, maps0, {}, rep)
            sub = _defeature_plain(mid, Selection(mid, "face", maps0["face"].forward(rest)[0].tolist(), None))
            maps = {k: maps0[k].compose(sub.maps[k]) for k in maps0}
            rep = dict(sub.report, removed_faces=len(ids), faces=f"{geo.n_faces} -> {sub.geometry.n_faces}",
                       volume_change=float(sub.geometry.volume() - geo.volume()),
                       method=_join_methods("topological", sub.report.get("method", "occ")))
            return ImprintResult(sub.geometry, maps, {}, rep)
    if method == "auto":
        fil = _remove_straight_fillets(geo, ids)
        if fil is not None:
            mid, maps0, rest = fil
            if not rest:
                rep = {"removed_faces": len(ids), "faces": f"{geo.n_faces} -> {mid.n_faces}",
                       "volume_change": float(mid.volume() - geo.volume()), "method": "topological"}
                return ImprintResult(mid, maps0, {}, rep)
            sub = _defeature_plain(mid, Selection(mid, "face", maps0["face"].forward(rest)[0].tolist(), None))
            maps = {k: maps0[k].compose(sub.maps[k]) for k in maps0}
            rep = dict(sub.report, removed_faces=len(ids), faces=f"{geo.n_faces} -> {sub.geometry.n_faces}",
                       volume_change=float(sub.geometry.volume() - geo.volume()),
                       method=_join_methods("topological", sub.report.get("method", "occ")))
            return ImprintResult(sub.geometry, maps, {}, rep)
        local = _defeature_detached(geo, ids)
        if local is not None:
            return local
        boxed = _defeature_boxed(geo, ids)
        if boxed is not None:
            return boxed
        between = _defeature_between_regions(geo, ids)
        if between is not None:
            return between
        tiled = _defeature_tiled(geo, ids)
        if tiled is not None:
            return tiled
    return _occ_defeature(geo, ids, capped=method == "auto")


OCC_TIMEOUT = 60.0  # s: floor of the time box around one OCC defeaturing call (None: no box)
OCC_TIME_MAX = 120.0  # s: cap in automatic use - bigger jobs go through the topological / boxed / tiled
# paths; an explicit method="occ" call gets the scaled box uncapped
OCC_TIME_PER_PAIR = 0.01  # s per (face of the part x face removed): legitimate OCC runs measured
# 2.5e-3..3.5e-3 (holes: 106 faces x 100 removed 26 s, 206 x 200 142 s) and 7e-5 (fillets), so the box
# is 3-4x the slowest legitimate run seen, while a looping call is stopped after a minute or two


class OccTimeout(OperationError):
    """OCC's defeaturing did not finish within its time box (it can loop on some blend networks)."""


def _occ_time_box(geo: Geometry, ids: list[int], capped: bool = True) -> float | None:
    if OCC_TIMEOUT is None:
        return None
    box = max(float(OCC_TIMEOUT), OCC_TIME_PER_PAIR * geo.n_faces * len(ids))
    if not capped or OCC_TIME_MAX is None:
        return box
    return min(box, max(float(OCC_TIME_MAX), float(OCC_TIMEOUT)))


def _occ_defeature_run(geo: Geometry, ids: list[int], parallel: bool):
    """(new geometry, history maps) or None when OCC reports failure."""
    from OCP.BRepAlgoAPI import BRepAlgoAPI_Defeaturing

    d = BRepAlgoAPI_Defeaturing()
    d.SetShape(geo.shape)
    for f in ids:
        d.AddFaceToRemove(geo.shape_of("face", f))
    d.SetRunParallel(parallel)
    d.SetToFillHistory(True)
    d.Build()
    if not d.IsDone():
        return None
    new = Geometry(d.Shape(), name=geo.name, length_unit=geo.length_unit)
    return new, history_from_algo(d, geo, new)


def _die_with_parent() -> None:
    """In a forked worker: be killed when the parent dies (Linux), not left spinning in OCC."""
    import signal

    try:
        import ctypes

        libc = ctypes.CDLL(None, use_errno=True)
        libc.prctl(1, int(signal.SIGKILL))  # PR_SET_PDEATHSIG
    except Exception:  # noqa: BLE001 - not Linux: the parent's time box still kills it
        pass


def _occ_defeature_boxed_in_time(geo: Geometry, ids: list[int], timeout: float | None):
    """Run :func:`_occ_defeature_run` in a forked child that is killed after ``timeout`` s (OCC has no
    usable interrupt from Python); the result comes back as BREP text plus history maps. Where fork
    is not available, or no time box is set, it runs in this process."""
    import pickle
    import select
    import signal
    import warnings

    if timeout is None or not hasattr(os, "fork"):
        return _occ_defeature_run(geo, ids, True)
    r, w = os.pipe()
    with warnings.catch_warnings():  # "multi-threaded process, fork() may deadlock": OCC's idle pool
        warnings.simplefilter("ignore", DeprecationWarning)
        pid = os.fork()
    if pid == 0:  # child: serial OCC, results through the pipe, never return into the caller
        try:
            _die_with_parent()
            os.close(r)
            out = _occ_defeature_run(geo, ids, False)
            payload = ("failed",) if out is None else \
                ("ok", out[0].to_brep_string(), out[1], {k: out[0].count(k) for k in KINDS})
            data = pickle.dumps(payload, protocol=pickle.HIGHEST_PROTOCOL)
        except BaseException as exc:  # noqa: BLE001
            data = pickle.dumps(("error", f"{type(exc).__name__}: {exc}"))
        try:
            with os.fdopen(w, "wb") as fh:
                fh.write(data)
        finally:
            os._exit(0)
    os.close(w)
    chunks, t_end = [], time.monotonic() + timeout
    try:
        while True:
            left = t_end - time.monotonic()
            if left <= 0:
                raise OccTimeout(f"OCC's defeaturing did not finish within {timeout:.0f} s on "
                                 f"{_describe_faces(geo, ids)} (it can loop on some connected blend "
                                 "networks); nothing was changed. Remove the blends in smaller groups "
                                 "(each fillet chain on its own) or keep them.")
            ready, _, _ = select.select([r], [], [], min(left, 1.0))
            if ready:
                b = os.read(r, 1 << 20)
                if not b:
                    break
                chunks.append(b)
    except BaseException:
        try:
            os.kill(pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        os.waitpid(pid, 0)
        os.close(r)
        raise
    os.close(r)
    os.waitpid(pid, 0)
    if not chunks:
        raise OperationError("defeature: OCC's worker died without a result; nothing was changed")
    payload = pickle.loads(b"".join(chunks))
    if payload[0] == "failed":
        return None
    if payload[0] == "error":
        raise OperationError(f"defeature: {payload[1]}")
    new = Geometry.from_brep_string(payload[1], name=geo.name, length_unit=geo.length_unit)
    if any(new.count(k) != n for k, n in payload[3].items()):  # entity numbering must survive the trip
        return _occ_defeature_run(geo, ids, True)
    return new, payload[2]


def _occ_defeature(geo: Geometry, ids: list[int], check: bool = True, capped: bool = True) -> ImprintResult:
    box = _occ_time_box(geo, ids, capped)
    out = _occ_defeature_boxed_in_time(geo, ids, box)
    if out is None:
        raise OperationError(f"defeature failed: OCC could not close the gap left by {_describe_faces(geo, ids)}. "
                             f"{_defeature_hint(geo, ids)}")
    new, maps = out
    left = [f for f in ids if f not in maps["face"].deleted]
    if left:
        raise OperationError(f"defeature: {_describe_faces(geo, left)} could not be removed (OCC left them in "
                             f"place). {_defeature_hint(geo, ids)}")
    _check_valid(new.shape, "defeature")
    if new.n_solids != geo.n_solids:
        raise OperationError(f"defeature changed the number of solids ({geo.n_solids} -> {new.n_solids})")
    restored = _restore_boundaries(geo, new, maps)
    if restored is not None:
        new, maps, n_restored = restored
    else:
        n_restored = 0
    rep = {"removed_faces": len(ids), "faces": f"{geo.n_faces} -> {new.n_faces}",
           "volume_change": float(new.volume() - geo.volume()), "method": "occ"}
    if n_restored:
        rep["boundaries_restored"] = n_restored
    return ImprintResult(new, maps, {}, rep)


# ---- straight fillets between planes: topological removal ----------------------------

def _plane_of(geo: Geometry, f: int):
    """(point, unit normal of the underlying plane) or None."""
    if geo.face_table.type[f - 1] != "plane":
        return None
    return np.asarray(geo.face_table.point[f - 1], float), np.asarray(geo.face_table.normal[f - 1], float)


def _line_plane(p0, d, q, n):
    den = float(np.dot(d, n))
    if abs(den) < 1e-12:
        return None
    return p0 + d * float(np.dot(q - p0, n)) / den


def _fillet_plan(geo: Geometry, f: int, tol: float):
    """Removal plan for one straight fillet: cylinder face with two straight edges tangent to planes
    P1, P2 and two arcs on planes square to its axis. None if the fillet is not of that kind."""
    ft, et, a = geo.face_table, geo.edge_table, geo.adjacency
    if ft.type[f - 1] != "cylinder":
        return None
    edges = [int(e) for e in a.face_edges.row(f)]
    if len(edges) != 4 or any(a.edge_is_seam[e - 1] for e in edges):
        return None
    lines = [e for e in edges if et.type[e - 1] == "line"]
    arcs = [e for e in edges if et.type[e - 1] == "circle"]
    if len(lines) != 2 or len(arcs) != 2:
        return None
    ax = np.asarray(ft.axis_dir[f - 1], float)
    ax = ax / np.linalg.norm(ax)

    def other(e):
        fs = [int(x) for x in a.edge_faces.row(e) if int(x) != f]
        return fs[0] if len(fs) == 1 else None

    P = [other(e) for e in lines]
    E = [other(e) for e in arcs]
    if None in P or None in E or len(set(P + E)) != 4:
        return None
    planes = {x: _plane_of(geo, x) for x in P + E}
    if any(v is None for v in planes.values()):
        return None
    for e in lines:  # tangent to P along the straight edges
        if a.edge_angle[e - 1] > 1.0:
            return None
    for x in E:  # end faces square to the axis
        if abs(abs(np.dot(planes[x][1], ax)) - 1) > 1e-9:
            return None
    (q1, n1), (q2, n2) = planes[P[0]], planes[P[1]]
    ld = np.cross(n1, n2)
    if np.linalg.norm(ld) < 1e-9:
        return None
    ld /= np.linalg.norm(ld)
    # a point on the sharp line L = P1 n P2
    A = np.array([n1, n2, ld])
    lp = np.linalg.solve(A, [np.dot(n1, q1), np.dot(n2, q2), np.dot(ld, q1)])
    corners = {x: _line_plane(lp, ld, planes[x][0], planes[x][1]) for x in E}
    if any(c is None for c in corners.values()):
        return None
    # each arc end vertex has exactly one other edge in its end face, lying in P1 or P2 (a line)
    ev = a.edge_vertices
    ext = []  # (edge to extend, vertex that moves, new corner, end face)
    for arc, x in zip(arcs, E, strict=True):
        for v in ev.row(arc).tolist():
            nb = [int(e) for e in a.vertex_edges.row(int(v)) if int(e) not in edges]
            if len(nb) != 1 or et.type[nb[0] - 1] != "line":
                return None
            e = nb[0]
            fs = {int(y) for y in a.edge_faces.row(e)}
            if fs != {x, P[0]} and fs != {x, P[1]}:
                return None
            ext.append((e, int(v), x))
    if len({e for e, _v, _x in ext}) != 4:
        return None
    # an end face loses the fillet's cross-section where the fillet is concave: none of its other
    # boundary loops may come near that corner (the rebuilt faces are then checked on their outer wire)
    mine = np.asarray(sorted(set(edges) | {e for e, _v, _x in ext}))
    for arc, x in zip(arcs, E, strict=True):
        pts = np.vstack([geo.vertex_xyz[np.asarray(ev.row(arc)) - 1], corners[x][None]])
        lo, hi = pts.min(axis=0) - 10 * tol, pts.max(axis=0) + 10 * tol
        fe = a.face_edges.row(x)
        fe = fe[~np.isin(fe, mine)]
        b = et.bbox[fe - 1]  # vectorised prefilter: an end face shared by many ribs has many edges
        near = fe[np.all(b[:, :3] <= hi, axis=1) & np.all(b[:, 3:] >= lo, axis=1)]
        if len(near):
            tri = _triangle_face(pts[0], pts[2], pts[1])  # the region between the arc and the corner
            if any(_closer_than(geo.shape_of("edge", int(e)), tri, 10 * tol) for e in near):
                return None
    return {"face": f, "lines": lines, "arcs": arcs, "P": P, "E": E, "corners": corners, "ext": ext,
            "axis": ax, "line_dir": ld, "radius": float(ft.radius[f - 1])}


def _remove_straight_fillets(geo: Geometry, ids: list[int]):
    """Linear-time removal of straight fillets (see :func:`_fillet_plan`); returns (geometry, maps,
    ids left for OCC) or None. Fillets whose plans touch each other's edges go to OCC."""
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeEdge, BRepBuilderAPI_MakeVertex
    from OCP.BRepTools import BRepTools_ReShape
    from OCP.gp import gp_Pnt

    tol = 1e-6 * max(geo.size, 1.0)
    plans, used, rest = [], set(), []
    for f in ids:
        pl = _fillet_plan(geo, f, tol)
        if pl is None:
            rest.append(f)
            continue
        touched = set(pl["lines"]) | set(pl["arcs"]) | {e for e, _v, _x in pl["ext"]}
        if touched & used:
            rest.append(f)
            continue
        used |= touched
        plans.append(pl)
    if not plans:
        return None
    et = geo.edge_table
    rs = BRepTools_ReShape()
    dv_expected = 0.0
    for pl in plans:
        cs = {x: BRepBuilderAPI_MakeVertex(gp_Pnt(*map(float, c))).Vertex() for x, c in pl["corners"].items()}
        e0, e1 = pl["E"]
        L = BRepBuilderAPI_MakeEdge(cs[e0], cs[e1]).Edge()
        ldir = pl["corners"][e1] - pl["corners"][e0]
        for e in pl["lines"]:  # tangent lines -> the sharp edge, same sense
            from OCP.TopExp import TopExp

            old = _occ.DOWNCAST["edge"](geo.shape_of("edge", e).Oriented(_fwd()))  # stored occurrence may be reversed
            first = TopExp.FirstVertex_s(old, True)
            pf = np.array(_occ_point(first))
            s_ = float(np.dot(pf - pl["corners"][e0], ldir)) / float(np.dot(ldir, ldir))
            rs.Replace(old, L if s_ < 0.5 else L.Reversed())  # keep the edge's sense
        for e, v, x in pl["ext"]:  # extend the end-face edges to the new corners
            from OCP.TopExp import TopExp

            old = _occ.DOWNCAST["edge"](geo.shape_of("edge", e).Oriented(_fwd()))
            fv, lv = TopExp.FirstVertex_s(old, True), TopExp.LastVertex_s(old, True)
            moved_first = geo.id_of("vertex", fv) == v
            keep = lv if moved_first else fv
            ne = BRepBuilderAPI_MakeEdge(cs[x], keep).Edge() if moved_first else \
                BRepBuilderAPI_MakeEdge(keep, cs[x]).Edge()
            # the extended edge must continue the old one (same direction, longer)
            pk = np.array(_occ_point(keep))
            if np.linalg.norm(pl["corners"][x] - pk) < et.length[e - 1] - tol:
                return None
            rs.Replace(old, ne)
        for e in pl["arcs"]:
            rs.Remove(geo.shape_of("edge", e))
        rs.Remove(geo.shape_of("face", pl["face"]))
        # cross-section between the tangent lines and the arc, times the fillet length
        r = pl["radius"]
        p1, p2 = (geo.vertex_xyz[i - 1] for i in geo.adjacency.edge_vertices.row(pl["arcs"][0]))
        c = pl["corners"][pl["E"][0]]
        chord = np.linalg.norm(p1 - p2)
        phi = 2 * np.arcsin(min(1.0, chord / (2 * r)))
        a_cs = r * r * np.tan(phi / 2) - 0.5 * phi * r * r
        length = float(np.linalg.norm(pl["corners"][e1] - pl["corners"][e0]))
        # a rounded outer edge gives its material back; a concave fillet's material goes
        dv_expected += (a_cs if _corner_in_air(geo, pl["face"], c) else -a_cs) * length
    try:
        shape = rs.Apply(geo.shape)
    except Exception:  # noqa: BLE001
        return None
    changed = sorted({x for pl in plans for x in pl["P"] + pl["E"]})
    new = Geometry(shape, name=geo.name, length_unit=geo.length_unit)
    if new.n_solids != geo.n_solids or new.n_faces != geo.n_faces - len(plans):
        return None
    # changed faces only got a new outer boundary (their holes stay well inside, see _fillet_plan):
    # check that boundary - the full analyzer is quadratic in a face's holes
    if not _valid_rebuilt(shape, [_outer_only(rs.Value(geo.shape_of("face", f))) for f in changed]):
        return None
    if abs(new.volume() - geo.volume() - dv_expected) > 1e-6 * max(geo.volume(), 1e-300):
        return None
    maps = history_from_algo(_ReShapeHistory(rs), geo, new)
    return new, maps, rest


def _closer_than(a, b, gap: float) -> bool:
    """Exact: do shapes ``a`` and ``b`` come within ``gap`` of each other? Used after a bounding-box
    prefilter, which is loose on parts in rotated (assembly) coordinates."""
    from OCP.BRepExtrema import BRepExtrema_DistShapeShape

    d = BRepExtrema_DistShapeShape(a, b)
    if not d.IsDone():
        return True  # cannot tell: be conservative
    return d.Value() < gap


def _inside_solid(solid, p) -> bool:
    from OCP.BRepClass3d import BRepClass3d_SolidClassifier
    from OCP.gp import gp_Pnt
    from OCP.TopAbs import TopAbs_IN

    c = BRepClass3d_SolidClassifier(solid, gp_Pnt(*map(float, p)), 1e-9)
    return c.State() == TopAbs_IN


def _triangle_face(p0, p1, p2):
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeFace, BRepBuilderAPI_MakePolygon
    from OCP.gp import gp_Pnt

    poly = BRepBuilderAPI_MakePolygon(*(gp_Pnt(*map(float, q)) for q in (p0, p1, p2)), True)
    return BRepBuilderAPI_MakeFace(poly.Wire(), True).Face()


def _outer_only(face):
    """Copy of ``face`` (same surface) bounded by its outer wire only."""
    from OCP.BRep import BRep_Builder
    from OCP.BRepTools import BRepTools

    f = _occ.DOWNCAST["face"](face)
    nf = f.Oriented(_fwd()).EmptyCopied()
    w = BRepTools.OuterWire_s(f)
    if not w.IsNull():
        rel = next((x for x in _relative_children(f) if x.IsSame(w)), w)
        BRep_Builder().Add(nf, rel)
    return nf


def _fwd():
    from OCP.TopAbs import TopAbs_FORWARD

    return TopAbs_FORWARD


def _occ_point(v):
    from OCP.BRep import BRep_Tool

    p = BRep_Tool.Pnt_s(v)
    return (p.X(), p.Y(), p.Z())


def _corner_in_air(geo: Geometry, f: int, corner) -> bool:
    """The sharp corner lies on the air side of the fillet surface (a rounded convex edge)."""
    ft = geo.face_table
    return bool(np.dot(np.asarray(corner) - ft.point[f - 1], ft.normal[f - 1]) > 0)


def _box_solid(lo, hi, R=None):
    """Box [lo, hi] in the frame whose rows are R (local = R @ global); axis-aligned if R is None."""
    from OCP.BRepPrimAPI import BRepPrimAPI_MakeBox
    from OCP.gp import gp_Ax2, gp_Dir, gp_Pnt

    if R is None:
        return BRepPrimAPI_MakeBox(gp_Pnt(*map(float, lo)), gp_Pnt(*map(float, hi))).Solid()
    p0 = R.T @ np.asarray(lo, float)
    ax = gp_Ax2(gp_Pnt(*map(float, p0)), gp_Dir(*map(float, R[2])), gp_Dir(*map(float, R[0])))
    d = np.asarray(hi, float) - np.asarray(lo, float)
    return BRepPrimAPI_MakeBox(ax, float(d[0]), float(d[1]), float(d[2])).Solid()


def _part_frame(geo: Geometry) -> np.ndarray:
    """Orthonormal frame of the part (rows): the normal of its largest flat face, then the largest
    flat face square to it. Parts in rotated assembly coordinates get boxes aligned with their own
    walls instead of inflated world-axis boxes."""
    ft = geo.face_table
    pl = sorted((f for f in range(1, geo.n_faces + 1) if ft.type[f - 1] == "plane"), key=lambda f: -ft.area[f - 1])
    if not pl:
        return np.eye(3)
    n1 = np.asarray(ft.normal[pl[0] - 1], float)
    n1 /= np.linalg.norm(n1)
    n2 = next((np.asarray(ft.normal[f - 1], float) for f in pl[1:] if abs(np.dot(ft.normal[f - 1], n1)) < 1e-6),
              None)
    if n2 is None:
        n2 = np.cross(n1, [1.0, 0, 0] if abs(n1[0]) < 0.9 else [0, 1.0, 0])
    n2 = n2 - np.dot(n2, n1) * n1
    n2 /= np.linalg.norm(n2)
    return np.vstack([n1, n2, np.cross(n1, n2)])


def _defeature_boxed(geo: Geometry, ids: list[int], min_regions: int = 4):
    """OCC defeaturing cost grows with the size of the whole part, per feature. With many separate
    feature regions (blends around 30 rib ends) each region is cut out with a box, defeatured on its
    own small piece, and the pieces are fused back; the box seams are unified away (original edges
    are kept). Accepted only if valid, with the solid count unchanged and the volume change equal to
    the sum over the pieces; the history comes from geometric matching (removed faces deleted, their
    neighbours matched on their extended surfaces). None -> the caller defeatures the whole part."""

    if geo.n_solids != 1:
        return None
    R, pbb, boxes = _region_boxes(geo, ids)
    merged = True
    while merged:  # overlapping boxes become one
        merged = False
        for i in range(len(boxes)):
            for j in range(i + 1, len(boxes)):
                (l1, h1, r1), (l2, h2, r2) = boxes[i], boxes[j]
                if np.all(l1 <= h2) and np.all(l2 <= h1):
                    boxes[i] = [np.minimum(l1, l2), np.maximum(h1, h2), r1 + r2]
                    del boxes[j]
                    merged = True
                    break
            if merged:
                break
    # worth it with several regions, or when the boxes are a small part of a large part (one blend
    # network on a big casting): OCC then works on the boxes' contents only
    part_vol = float(np.prod(pbb[3:] - pbb[:3]))
    box_vol = sum(float(np.prod(hi - lo)) for lo, hi, _r in boxes)
    # One region only pays off when whole-part OCC is expensive: its cost grows with (faces of the
    # part) x (faces removed), while the box round trip (split, fuse, unify, match) costs a few ms per
    # face of the part. Measured: 967 faces / 140 removed 4.9 s boxed vs 9.4 s OCC; 399 / 140 3.6 vs
    # 3.3; 503-1767 / 48 removed 2.9-8.0 vs 1.9-5.0. So: from 500 faces and 100 removed faces.
    if len(boxes) < min_regions and not (
        part_vol > 0 and box_vol < 0.25 * part_vol and 100 <= len(ids) < 200 and geo.n_faces >= 500
    ):
        return None  # (200 removed faces and more in one network: tiles - one box would hold it all)
    # a box must not swallow the part in any direction (then the "piece" is the whole part)
    for lo, hi, _r in boxes:
        lo[:] = np.maximum(lo, pbb[:3] - 1.0)
        hi[:] = np.minimum(hi, pbb[3:] + 1.0)
    return _defeature_in_boxes(geo, ids, [(lo, hi) for lo, hi, _r in boxes], R, "occ (boxed)")


def _region_boxes(geo: Geometry, ids: list[int], with_margin: bool = True):
    """The part frame, the part's extent in it, and one box [lo, hi, faces] per connected region of
    the faces ``ids`` (its extent plus a margin the neighbours extend into)."""
    from .features import _edge_points

    a, ft = geo.adjacency, geo.face_table
    S = set(ids)
    regions, seen = [], set()
    for f in ids:
        if f in seen:
            continue
        reg, stack = [], [f]
        seen.add(f)
        while stack:
            x = stack.pop()
            reg.append(x)
            for y in a.pair_b[a.pairs_of(x)].tolist():
                if y in S and y not in seen:
                    seen.add(y)
                    stack.append(y)
        regions.append(reg)
    tol = 1e-6 * max(geo.size, 1.0)
    R = _part_frame(geo)
    pts_ = np.vstack([geo.vertex_xyz, geo.edge_table.midpoint, geo.face_table.point]) @ R.T
    pts_ = pts_[np.isfinite(pts_).all(axis=1)]
    pbb = np.r_[pts_.min(axis=0), pts_.max(axis=0)]  # the part's extent in its own frame (not world axes)
    boxes = []
    for reg in regions:
        pts = np.vstack([_edge_points(geo, int(e), 9) for f in reg for e in a.face_edges.row(f)]) @ R.T
        lo, hi = pts.min(axis=0), pts.max(axis=0)
        r = np.nan_to_num(ft.radius[np.asarray(reg) - 1], nan=0.0).max()
        ext = hi - lo
        thin = float(ext[ext > 10 * tol].min()) if np.any(ext > 10 * tol) else 0.0
        # the neighbours are extended by about the blend size: a few radii (or the region's thinnest
        # extent for flat features) around it; the odd factor keeps box planes off the part's grid
        margin = max(4.0 * r, 0.5 * thin, 100 * tol) * 1.0137 if with_margin else 0.0
        boxes.append([lo - margin, hi + margin, list(reg)])
    return R, pbb, boxes


def _gap_tiles(geo: Geometry, ids: list[int], per_tile: int = 60):
    """Tiles for many separate blend regions whose boxes overlap (the floor fillets of an isogrid's
    staggered triangular pockets): cut only where no region reaches - in the gaps between the regions'
    extents along each axis of the part frame (the ribs between rows) - so every tile holds whole
    regions, about ``per_tile`` removed faces each. None when there is no gap to cut in."""
    R, pbb, boxes = _region_boxes(geo, ids, with_margin=False)  # (the regions' own extents)
    if len(boxes) < 8:
        return None
    tol = 1e-6 * max(geo.size, 1.0)
    nf = np.array([len(b[2]) for b in boxes], float)
    want = max(2, int(np.ceil(len(ids) / per_tile)))
    cuts = []
    for ax in range(3):
        iv = sorted((float(b[0][ax]), float(b[1][ax]), k) for k, b in enumerate(boxes))
        gaps = []  # (position, faces below it)
        reach, below = iv[0][1], nf[iv[0][2]]
        for lo, hi, k in iv[1:]:
            if lo > reach + 10 * tol:
                gaps.append((0.5 * (reach + lo), below))
            reach = max(reach, hi)
            below += nf[k]
        cuts.append(gaps)
    # the axes with gaps, the one with most first; tile counts shared out over them
    axes = sorted((ax for ax in range(3) if cuts[ax]), key=lambda ax: -len(cuts[ax]))
    if not axes:
        return None
    per_ax = {ax: 1 for ax in range(3)}
    left = want
    for k, ax in enumerate(axes):
        share = int(round(left ** (1.0 / (len(axes) - k))))
        per_ax[ax] = max(1, min(share, len(cuts[ax]) + 1))
        left = max(1, int(np.ceil(left / per_ax[ax])))
    planes = []
    for ax in range(3):
        m = per_ax[ax]
        gaps = cuts[ax]
        if m <= 1 or not gaps:
            planes.append([pbb[ax] - 1.0, pbb[ax + 3] + 1.0])
            continue
        total = float(nf.sum())
        chosen = []
        for q in range(1, m):  # the gap nearest each equal share of the removed faces
            target = total * q / m
            g_ = min(gaps, key=lambda x: abs(x[1] - target))
            if g_[0] not in chosen:
                chosen.append(g_[0])
        planes.append([pbb[ax] - 1.0, *sorted(chosen), pbb[ax + 3] + 1.0])
    tiles = [(np.array([x0, y0, z0]), np.array([x1, y1, z1]))
             for x0, x1 in zip(planes[0][:-1], planes[0][1:], strict=True)
             for y0, y1 in zip(planes[1][:-1], planes[1][1:], strict=True)
             for z0, z1 in zip(planes[2][:-1], planes[2][1:], strict=True)]
    return (R, tiles) if len(tiles) >= 2 else None


def _defeature_between_regions(geo: Geometry, ids: list[int]):
    """Boxed defeaturing of many separate regions whose boxes overlap, in tiles cut between them."""
    if geo.n_solids != 1 or len(ids) < 100:
        return None
    t = _gap_tiles(geo, ids)
    if t is None:
        return None
    R, tiles = t
    return _defeature_in_boxes(geo, ids, tiles, R, "occ (tiled between regions)")


def _tiles_for(geo: Geometry, ids: list[int], R: np.ndarray, per_tile: int = 60):
    """Tiles (lo, hi in the part frame) covering one large blend network, about ``per_tile`` removed
    faces each. Tile planes sit midway between the network's own vertex coordinates (never through a
    blend's end or corner): they cross straight blend runs transversally, which both sides then
    rebuild the same way."""
    from .features import _edge_points

    a = geo.adjacency
    pts = np.vstack([_edge_points(geo, int(e), 5) for f in ids for e in a.face_edges.row(f)]) @ R.T
    lo, hi = pts.min(axis=0), pts.max(axis=0)
    r = float(np.nan_to_num(geo.face_table.radius[np.asarray(ids) - 1], nan=0.0).max())
    margin = max(4.0 * r, 1e-4 * geo.size) * 1.0137
    n_tiles = max(1, int(np.ceil(len(ids) / per_tile)))
    ext = hi - lo
    flat = ext <= 0.05 * ext.max()  # do not cut across the thin direction
    k = int(np.sum(~flat))
    m = max(1, int(round(n_tiles ** (1.0 / max(k, 1)))))
    cuts = []
    for ax in range(3):
        if flat[ax] or m == 1:
            cuts.append([lo[ax] - margin, hi[ax] + margin])
            continue
        v = np.unique(np.round(pts[:, ax], 6))
        mids = 0.5 * (v[1:] + v[:-1])
        gaps = v[1:] - v[:-1]
        cs = [lo[ax] - margin]
        for q in np.linspace(lo[ax], hi[ax], m + 1)[1:-1]:
            near = np.flatnonzero(np.abs(mids - q) <= 0.5 * ext[ax] / m)
            if len(near):
                cs.append(float(mids[near[np.argmax(gaps[near])]]))  # the widest gap near the ideal cut
        cs.append(hi[ax] + margin)
        cuts.append(sorted(set(cs)))
    return [(np.array([x0, y0, z0]), np.array([x1, y1, z1]))
            for x0, x1 in zip(cuts[0][:-1], cuts[0][1:], strict=True)
            for y0, y1 in zip(cuts[1][:-1], cuts[1][1:], strict=True)
            for z0, z1 in zip(cuts[2][:-1], cuts[2][1:], strict=True)]


def _defeature_tiled(geo: Geometry, ids: list[int]):
    """One large connected blend network (a waffle panel's root fillets: whole-part OCC grows with
    faces x removed faces, 443 s on a 20 x 20 grid) defeatured tile by tile."""
    if geo.n_solids != 1 or len(ids) < 200 or geo.n_faces < 500:
        return None
    R = _part_frame(geo)
    tiles = _tiles_for(geo, ids, R)
    if len(tiles) < 4:
        return None
    return _defeature_in_boxes(geo, ids, tiles, R, "occ (tiled)")


def _defeature_in_boxes(geo: Geometry, ids: list[int], boxes, R, method: str):
    """Split the part with the boxes, defeature each piece that holds (pieces of) removed faces on
    its own, fuse back, unify the box seams; checked by validity, solid count, volume bookkeeping and
    face matching. None -> the caller goes on."""
    import logging

    from OCP.BRepAlgoAPI import BRepAlgoAPI_Fuse, BRepAlgoAPI_Splitter
    from OCP.BRepCheck import BRepCheck_Analyzer
    from OCP.BRepGProp import BRepGProp
    from OCP.GProp import GProp_GProps
    from OCP.ShapeUpgrade import ShapeUpgrade_UnifySameDomain
    from OCP.TopAbs import TopAbs_SOLID

    from .features import _edge_points

    def _why(reason):
        logging.getLogger("gusset.defeature").info("%s: not used (%s)", method, reason)
        return None

    a = geo.adjacency
    S = set(ids)
    tol = 1e-6 * max(geo.size, 1.0)
    tools = [_box_solid(lo, hi, R) for lo, hi in boxes]
    sp = BRepAlgoAPI_Splitter()
    sp.SetArguments(_to_list([geo.shape]))
    sp.SetTools(_to_list(tools))
    sp.SetRunParallel(True)
    sp.Build()
    if not sp.IsDone():
        return _why("splitting failed")
    pieces = _explore(sp.Shape(), TopAbs_SOLID)

    def vol(sh):
        g_ = GProp_GProps()
        BRepGProp.VolumeProperties_s(sh, g_)
        return g_.Mass(), g_.CentreOfMass()

    # which piece carries each (piece of a) removed face - exact, by shape identity
    piece_faces = [_occ.indexed_map(pc, "face") for pc in pieces]
    owned: dict[int, list] = {}
    for f in ids:
        for im in _shapes(sp.Modified(geo.shape_of("face", f))) or [geo.shape_of("face", f)]:
            hit = [k for k, fm_ in enumerate(piece_faces) if fm_.Contains(im)]
            if len(hit) != 1:
                return _why(f"a removed face lies in {len(hit)} pieces")
            owned.setdefault(hit[0], []).append(im)
    if len(owned) == len(pieces) and len(pieces) == 1:
        return _why("one piece")
    dv = 0.0
    new_pieces = {}
    for k, ims in owned.items():
        pc = pieces[k]
        pg = Geometry(pc, name=geo.name, length_unit=geo.length_unit)
        local = sorted({pg.id_of("face", im) for im in ims})
        if not all(local):
            return _why("face lookup in a piece")
        try:
            sub = _occ_defeature(pg, local)
        except OccTimeout:
            raise  # the same features would loop on the whole part too
        except OperationError as exc:
            return _why(f"OCC refused a piece: {str(exc)[:120]}")
        v0, _c = vol(pc)
        v1, _c = vol(sub.geometry.shape)
        dv += v1 - v0
        new_pieces[k] = sub.geometry.shape
    rest = [pc for k, pc in enumerate(pieces) if k not in new_pieces]
    fu = BRepAlgoAPI_Fuse()
    fu.SetArguments(_to_list(rest or [next(iter(new_pieces.values()))]))
    fu.SetTools(_to_list(list(new_pieces.values()) if rest else list(new_pieces.values())[1:]))
    fu.SetRunParallel(True)
    fu.Build()
    if not fu.IsDone():
        return _why("fusing back failed")
    fused = fu.Shape()
    # unify the box seams only: every edge not lying on a box face is kept
    planes = []
    for lo, hi in boxes:
        for ax in range(3):
            for v in (lo[ax], hi[ax]):
                planes.append((ax, float(v), lo, hi))
    usd = ShapeUpgrade_UnifySameDomain(fused, True, True, False)
    fg = Geometry(fused, name=geo.name, length_unit=geo.length_unit)
    for e in range(1, fg.n_edges + 1):
        q = _edge_points(fg, e, 5) @ R.T  # in the box frame
        b = np.r_[q.min(axis=0), q.max(axis=0)]
        on_box = any(abs(b[ax] - v) < 10 * tol and abs(b[ax + 3] - v) < 10 * tol
                     and np.all(b[:3] >= lo - 10 * tol) and np.all(b[3:] <= hi + 10 * tol)
                     for ax, v, lo, hi in planes)
        if not on_box:
            usd.KeepShape(fg.shape_of("edge", e))
    usd.Build()
    shape = usd.Shape()
    if not BRepCheck_Analyzer(shape).IsValid():
        return _why("result not valid")
    new = Geometry(shape, name=geo.name, length_unit=geo.length_unit)
    if new.n_solids != geo.n_solids:
        return _why(f"{new.n_solids} solids")
    if abs(new.volume() - geo.volume() - dv) > 1e-6 * max(geo.volume(), 1e-300):
        return _why("volume bookkeeping")
    maps = match_revisions(geo, new)
    fm = maps["face"]
    for f in ids:  # the removed faces are deleted, whatever matched them
        fm.modified.pop(f, None)
        fm.generated.pop(f, None)
        fm.deleted.add(f)
    for f in {int(b) for x in ids for b in a.pair_b[a.pairs_of(x)].tolist()} - S:
        if fm.modified.get(f) and len(fm.modified[f]) == 1:
            fm.confidence[f] = 1.0  # a neighbour extended over the removed feature: expected
    if any(f not in fm.deleted and not fm.modified.get(f) for f in range(1, geo.n_faces + 1) if f not in S):
        return _why("a face that should survive was not found again")
    rep = {"removed_faces": len(ids), "faces": f"{geo.n_faces} -> {new.n_faces}",
           "volume_change": float(new.volume() - geo.volume()), "method": method,
           "regions": len(owned)}
    return ImprintResult(new, maps, {}, rep)


def _restore_boundaries(old: Geometry, new: Geometry, maps: dict):
    """OCC's defeaturing unifies faces it touched with same-surface neighbours, which swallows
    imprints (washer rings, pads) next to a removed feature. Put those boundaries back: the old edges
    that separated two surviving faces now mapped to one face are imprinted again (Splitter) and each
    old face gets its own piece back. Returns (geometry, maps, n edges) or None if nothing merged."""
    from OCP.BRepAlgoAPI import BRepAlgoAPI_Splitter

    fm = maps["face"]
    by_image: dict[int, list[int]] = {}
    for f in range(1, old.n_faces + 1):
        im = fm.modified.get(f, [])
        if len(im) == 1 and f not in fm.deleted:
            by_image.setdefault(im[0], []).append(f)
    merged = {k: v for k, v in by_image.items() if len(v) > 1}
    if not merged:
        return None
    a = old.adjacency
    edges = set()
    for group in merged.values():
        G = set(group)
        for f in group:
            for k in a.pairs_of(f).tolist():
                if int(a.pair_b[k]) in G:
                    edges.add(int(a.pair_edge[k]))
    if not edges:
        return None
    sp = BRepAlgoAPI_Splitter()
    sp.SetArguments(_to_list([new.shape]))
    sp.SetTools(_to_list([old.shape_of("edge", e) for e in sorted(edges)]))
    sp.Build()
    if not sp.IsDone():
        return None
    new2 = Geometry(sp.Shape(), name=new.name, length_unit=new.length_unit)
    if new2.n_solids != new.n_solids or abs(new2.volume() - new.volume()) > 1e-9 * max(new.volume(), 1e-300):
        return None
    m2 = history_from_algo(sp, new, new2)
    out = {k: maps[k].compose(m2[k]) for k in maps}
    # each old face of a merged group takes the piece of the split face that lies on it
    from .midsurface import _sample_points

    ft2 = new2.face_table
    fo = out["face"]
    tol = 1e-6 * max(old.size, 1.0)
    inner = {}  # a point strictly inside each piece (a ring's centroid lies in its hole)

    def point_of(p):
        if p not in inner:
            pts = _sample_points(new2.shape_of("face", p), 3)
            inner[p] = pts[0] if len(pts) else ft2.centroid[p - 1]
        return inner[p]

    for group in merged.values():
        pieces = sorted({p for f in group for p in fo.modified.get(f, [])})
        on = {f: [p for p in pieces if _point_face_distance(old, f, point_of(p)) <= tol
                  and ft2.area[p - 1] <= old.face_table.area[f - 1] * (1 + 1e-6)] for f in group}
        taken = {p for v in on.values() for p in v}
        for f in group:
            # a face that grew (the one OCC extended) keeps what the others do not claim
            fo.modified[f] = sorted(on[f]) if on[f] else sorted(p for p in pieces if p not in taken)
    return new2, out, len(edges)


def _all_islands(geo: Geometry, cache: dict) -> list[list[int]]:
    """Every island region of the part (see :func:`_island_loops`): flood fill from the far side of
    each inner loop without crossing any inner loop."""
    a = geo.adjacency
    barrier, owner = set(), {}
    for f in range(1, geo.n_faces + 1):
        outer, wires, _e2w, sets = _face_loops(geo, f, cache)
        for w, es in zip(wires, sets, strict=True):
            if outer.IsNull() or not w.IsSame(outer):
                barrier |= es
                for e in es:
                    owner[e] = f
    seen, out = set(), []
    for e in sorted(barrier):
        for seed in a.edge_faces.row(e).tolist():
            if seed == owner[e] or seed in seen:
                continue
            reg, stack = [], [seed]
            seen.add(seed)
            while stack:
                x = stack.pop()
                reg.append(x)
                for k in a.pairs_of(x).tolist():
                    y = int(a.pair_b[k])
                    if int(a.pair_edge[k]) in barrier or y in seen:
                        continue
                    seen.add(y)
                    stack.append(y)
            if len(reg) < geo.n_faces // 2 + 1 and _island_loops(geo, reg, cache) is not None:
                out.append(sorted(reg))
    return out


def _relative_children(shape) -> list:
    """Direct sub-shapes with their orientation relative to ``shape`` (not composed)."""
    from OCP.TopAbs import TopAbs_FORWARD
    from OCP.TopoDS import TopoDS_Iterator

    out, it = [], TopoDS_Iterator(shape.Oriented(TopAbs_FORWARD))
    while it.More():
        out.append(it.Value())
        it.Next()
    return out


def _defeature_detached(geo: Geometry, ids: list[int]) -> ImprintResult | None:
    """OCC defeaturing costs grow with the size of the *whole* part (91 s for 4 corner fillets on a
    plate with 1000 holes). Islands that the request does not touch are taken off first (linear
    time), the small remaining body is defeatured, and the islands are put back on their (possibly
    extended) entry faces. Verified by validity and exact volume bookkeeping; None -> caller falls
    back to defeaturing the whole part."""
    from OCP.BRep import BRep_Builder
    from OCP.BRepTools import BRepTools_ReShape
    from OCP.TopAbs import TopAbs_FACE, TopAbs_FORWARD, TopAbs_SHELL, TopAbs_SOLID

    cache: dict = {}
    S = set(ids)
    a = geo.adjacency
    near = S | {int(b) for f in ids for b in a.pair_b[a.pairs_of(f)].tolist()}
    islands = []
    for reg in _all_islands(geo, cache):
        loops = _island_loops(geo, reg, cache)
        es = set()
        for w in loops:
            for e in _wire_edges(geo, w):
                es.add(e)
        hosts = {f for e in es for f in a.edge_faces.row(e).tolist() if f not in reg}
        if set(reg) & near or hosts & S:
            continue
        islands.append((reg, loops, hosts))
    if not islands or sum(len(r) for r, _, _ in islands) < 8:
        return None  # nothing worth detaching
    # island faces with their orientation relative to their shell
    isl_faces = {f for r, _, _ in islands for f in r}
    shell_of_face, rel_face = {}, {}
    for k, sh in enumerate(_explore(geo.shape, TopAbs_SHELL)):
        for fc in _relative_children(sh):
            fid = geo.id_of("face", fc)
            if fid in isl_faces:
                rel_face[fid] = fc
                shell_of_face[fid] = k
    # loops relative to their (forward) host face
    host_loops: dict[int, list] = {}
    rel_wires: dict[int, dict] = {}  # host -> {edge-id set: wire oriented relative to the forward host}
    for _reg, loops, _hosts in islands:
        for w in loops:
            es = frozenset(_wire_edges(geo, w))
            h = next((f for f in a.edge_faces.row(next(iter(es))).tolist() if f not in isl_faces), None)
            if h is None:
                return None  # a loop with no host face outside the islands: not detachable - general path
            if h not in rel_wires:
                rel_wires[h] = {frozenset(_wire_edges(geo, x)): x
                                for x in _relative_children(geo.shape_of("face", h))}
            if es not in rel_wires[h]:
                return None
            host_loops.setdefault(h, []).append(rel_wires[h][es])
    rs = BRepTools_ReShape()
    for loops in host_loops.values():
        for w in loops:
            rs.Remove(w)
    for f in isl_faces:
        rs.Remove(geo.shape_of("face", f))
    try:
        body = Geometry(rs.Apply(geo.shape), name=geo.name, length_unit=geo.length_unit)
    except Exception:  # noqa: BLE001
        return None
    m1 = history_from_algo(_ReShapeHistory(rs), geo, body)
    try:
        sub = _occ_defeature(body, [body.id_of("face", geo.shape_of("face", f)) for f in ids])
    except OccTimeout:
        raise  # the same features would loop on the whole part too
    except OperationError:
        return None
    C, fmap = sub.geometry, sub.maps["face"]
    # host faces in C
    repl, rev = {}, {}
    for h, loops in host_loops.items():
        hb = rs.Value(geo.shape_of("face", h))
        if hb.IsNull():
            return None
        hb_id = body.id_of("face", hb)
        mods = fmap.modified.get(hb_id, [])
        if not hb_id or hb_id in fmap.deleted or len(mods) != 1:
            return None
        hc = _occ.DOWNCAST["face"](C.shape_of("face", mods[0]))
        # each loop must still lie inside the (possibly extended) host
        from OCP.BRepAdaptor import BRepAdaptor_Curve
        from OCP.BRepClass import BRepClass_FaceClassifier
        from OCP.TopAbs import TopAbs_EDGE, TopAbs_IN

        tol = 1e-6 * max(geo.size, 1.0)
        for w in loops:
            for e in _explore(w, TopAbs_EDGE)[:2]:
                c = BRepAdaptor_Curve(_occ.DOWNCAST["edge"](e))
                q = c.Value(0.5 * (c.FirstParameter() + c.LastParameter()))
                if BRepClass_FaceClassifier(hc, q, tol).State() != TopAbs_IN:
                    return None
        nf = hc.Oriented(TopAbs_FORWARD).EmptyCopied()
        bld = BRep_Builder()
        for w in _relative_children(hc):
            bld.Add(nf, w)
        for w in loops:
            bld.Add(nf, w)
        repl[C.id_of("face", hc)] = nf
        rev[C.id_of("face", hc)] = h
    # rebuild solids: C's shells with the new host faces plus the island faces
    bld = BRep_Builder()
    host_shell = {}
    for k, sh in enumerate(_explore(geo.shape, TopAbs_SHELL)):
        for fc in _relative_children(sh):
            fid = geo.id_of("face", fc)
            if fid in host_loops:
                host_shell[fid] = k
    from OCP.TopoDS import TopoDS_Compound

    out_solids = []
    for so in _explore(C.shape, TopAbs_SOLID):
        nso = so.EmptyCopied()
        for sh in _relative_children(so):
            nsh = sh.EmptyCopied()
            orig_shells = set()
            for fc in _relative_children(sh):
                fid = C.id_of("face", fc)
                if fid in repl:
                    bld.Add(nsh, repl[fid].Oriented(fc.Orientation()))
                    orig_shells.add(host_shell[rev[fid]])
                else:
                    bld.Add(nsh, fc)
            for f, fc in rel_face.items():
                if shell_of_face[f] in orig_shells:
                    bld.Add(nsh, fc)
            nsh.Closed(True)
            bld.Add(nso, nsh)
        out_solids.append(nso.Oriented(so.Orientation()))
    if len(out_solids) == 1 and C.shape.ShapeType() == TopAbs_SOLID:
        shape = out_solids[0]
    else:
        shape = TopoDS_Compound()
        bld.MakeCompound(shape)
        for x in out_solids:
            bld.Add(shape, x)

    # islands come back unchanged and inside their hosts (checked above); only the faces OCC changed
    # get the full analyzer (it is quadratic in the loops of a face)
    changed = [f for f in _explore(C.shape, TopAbs_FACE) if not body.id_of("face", f)]
    if not _valid_rebuilt(shape, changed):
        return None
    new = Geometry(shape, name=geo.name, length_unit=geo.length_unit)
    if new.n_solids != geo.n_solids or new.n_faces != C.n_faces + len(isl_faces):
        return None
    v_geo, v_body, v_c, v_new = geo.volume(), body.volume(), C.volume(), new.volume()
    if abs(v_new - (v_c - (v_body - v_geo))) > 1e-6 * max(abs(v_geo), 1e-300):  # islands unchanged
        return None
    m3 = history_from_algo(_Replaced(repl, C), C, new)
    maps = {k: m1[k].compose(sub.maps[k]).compose(m3[k]) for k in m1}
    for kind, hm in maps.items():  # island entities came back unchanged (same TShape)
        for i in range(1, geo.count(kind) + 1):
            j = new.id_of(kind, geo.shape_of(kind, i))
            if j:
                hm.modified[i] = [j]
                hm.generated.pop(i, None)
                hm.deleted.discard(i)
    rep = {"removed_faces": len(ids), "faces": f"{geo.n_faces} -> {new.n_faces}",
           "volume_change": float(v_new - v_geo), "method": "occ (local)",
           "islands_kept_aside": len(islands)}
    return ImprintResult(new, maps, {}, rep)


class _Replaced:
    """History adapter: faces of ``C`` replaced one-to-one by new faces (other entities unchanged)."""

    def __init__(self, repl: dict, C: Geometry):
        self.by = {}
        for fid, nf in repl.items():
            self.by[fid] = nf
        self.C = C

    def Modified(self, s):  # noqa: N802
        lst = ListOfShape()
        from OCP.TopAbs import TopAbs_FACE

        if s.ShapeType() == TopAbs_FACE:
            fid = self.C.id_of("face", s)
            if fid in self.by:
                lst.Append(self.by[fid])
        return lst

    def Generated(self, s):  # noqa: N802
        return ListOfShape()

    def IsDeleted(self, s):  # noqa: N802
        return False


def _valid_rebuilt(shape, new_faces) -> bool:
    """Validity of a solid rebuilt from existing faces plus ``new_faces``: shells closed and
    consistently oriented (BRepCheck_Shell) and each new face valid on its own. The full analyzer is
    quadratic in the inner loops of a face (a plate with 2500 holes); the geometry of re-used and
    inserted loops is checked by the callers, the volume bookkeeping by both."""
    from OCP.BRepCheck import BRepCheck_Analyzer, BRepCheck_NoError, BRepCheck_Shell
    from OCP.TopAbs import TopAbs_EDGE, TopAbs_SHELL

    for sh in _explore(shape, TopAbs_SHELL):
        if _count(sh, "face") > 3000:  # BRepCheck_Shell.Orientation is quadratic (4800-hole plate: 2 s)
            if not _shell_closed_oriented(sh):
                return False
            continue
        chk = BRepCheck_Shell(_occ.DOWNCAST["shell"](sh))
        if chk.Closed() != BRepCheck_NoError or chk.Orientation() != BRepCheck_NoError:
            return False
    from OCP.ShapeAnalysis import ShapeAnalysis_Wire
    from OCP.TopAbs import TopAbs_WIRE

    for f in new_faces:
        if len(_explore(f, TopAbs_EDGE)) <= 200:
            if not BRepCheck_Analyzer(f).IsValid():
                return False
            continue
        # BRepCheck's wire checks are quadratic in the edges of a face (a stiffened panel's end face has
        # thousands); the edits were checked geometrically, so here: every wire connected and closed
        F = _occ.DOWNCAST["face"](f)
        for w in _explore(F, TopAbs_WIRE):
            sa = ShapeAnalysis_Wire(_occ.DOWNCAST["wire"](w), F, 1e-7)
            if sa.CheckConnected() or sa.CheckClosed():
                return False
    return True


def _count(shape, kind: str) -> int:
    return _occ.indexed_map(shape, kind).Extent()


def _shell_closed_oriented(sh) -> bool:
    """Linear version of BRepCheck_Shell's Closed + Orientation: every edge that is not degenerated
    is used by exactly two faces, once in each direction (a seam twice by its own face)."""
    from OCP.BRep import BRep_Tool
    from OCP.TopAbs import TopAbs_EDGE, TopAbs_FACE, TopAbs_FORWARD, TopAbs_REVERSED
    from OCP.TopExp import TopExp_Explorer

    emap = _occ.indexed_map(sh, "edge")
    n = emap.Extent()
    fwd = np.zeros(n + 1, np.int32)
    rev = np.zeros(n + 1, np.int32)
    deg = np.zeros(n + 1, bool)
    fx = TopExp_Explorer(sh, TopAbs_FACE)
    while fx.More():
        ex = TopExp_Explorer(fx.Current(), TopAbs_EDGE)
        while ex.More():
            e = ex.Current()
            i = emap.FindIndex(e)
            o = e.Orientation()
            if o == TopAbs_FORWARD:
                fwd[i] += 1
            elif o == TopAbs_REVERSED:
                rev[i] += 1
            else:
                return False  # INTERNAL/EXTERNAL edges: leave to the full checker's verdict
            ex.Next()
        fx.Next()
    for i in range(1, n + 1):
        if (fwd[i] != 1 or rev[i] != 1) and BRep_Tool.Degenerated_s(_occ.DOWNCAST["edge"](emap.FindKey(i))):
            deg[i] = True
    bad = ~deg[1:] & ((fwd[1:] != 1) | (rev[1:] != 1))
    return not bool(bad.any())


def _wire_edges(geo: Geometry, w) -> set[int]:
    from OCP.TopAbs import TopAbs_EDGE

    return {geo.id_of("edge", e) for e in _explore(w, TopAbs_EDGE)}


def _explore(shape, kind) -> list:
    from OCP.TopExp import TopExp_Explorer

    out, ex = [], TopExp_Explorer(shape, kind)
    while ex.More():
        out.append(ex.Current())
        ex.Next()
    return out


def _join_methods(*parts: str) -> str:
    """'topological' + 'topological+occ' -> 'topological+occ' (each method once, in order)."""
    return "+".join(dict.fromkeys(x for p in parts for x in p.split("+")))


def _fast_islands(geo: Geometry, ids: list[int]):
    """Split ``ids`` into connected regions; remove every island region topologically in one pass.
    Returns (geometry, maps, ids left for the general algorithm) or None if no region is an island."""
    a = geo.adjacency
    S = set(ids)
    comp, regions = {}, []
    for f in ids:  # connected components of the removal set (across shared edges)
        if f in comp:
            continue
        stack, reg = [f], []
        comp[f] = len(regions)
        while stack:
            x = stack.pop()
            reg.append(x)
            for y in a.pair_b[a.pairs_of(x)].tolist():
                if y in S and y not in comp:
                    comp[y] = len(regions)
                    stack.append(y)
        regions.append(reg)
    cache: dict = {}
    islands = [r for r in regions if _island_loops(geo, r, cache) is not None]
    if not islands:
        return None
    fast = sorted(f for r in islands for f in r)
    res = _remove_islands(geo, fast, cache)
    if res is None:
        return None
    new, maps = res
    return new, maps, sorted(S - set(fast))


def _segment_distance(p0, p1, q0, q1) -> float:
    """Shortest distance between segments p0-p1 and q0-q1."""
    u, v, w = p1 - p0, q1 - q0, p0 - q0
    a, b, c, d, e = u @ u, u @ v, v @ v, u @ w, v @ w
    den = a * c - b * b
    sN, sD = (b * e - c * d, den) if den > 1e-12 * max(a * c, 1e-300) else (0.0, 1.0)
    tN, tD = (a * e - b * d, den) if den > 1e-12 * max(a * c, 1e-300) else (e, c)
    if sN < 0:
        sN, tN, tD = 0.0, e, c
    elif sN > sD:
        sN, tN, tD = sD, e + b, c
    if tN < 0:
        tN = 0.0
        sN, sD = (min(max(-d, 0.0), a), a) if a > 0 else (0.0, 1.0)
    elif tN > tD:
        tN = tD
        sN, sD = (min(max(b - d, 0.0), a), a) if a > 0 else (0.0, 1.0)
    sc = sN / sD if abs(sD) > 1e-300 else 0.0
    tc = tN / tD if abs(tD) > 1e-300 else 0.0
    return float(np.linalg.norm(w + sc * u - tc * v))


def _check_new_bores_apart(geo: Geometry, holes, r: float, notes: list[str]) -> None:
    """The new bores must not run into each other: overlapping or touching ones (no wall left) are
    refused, naming the holes; a wall thinner than a quarter of the new diameter is noted."""
    from scipy.spatial import cKDTree

    mine_faces = {int(f) for h in holes for f in h.faces.ids}
    others = [h for h in geo.features._all_holes() if not ({int(f) for f in h.faces.ids} & mine_faces)]
    allh = list(holes) + others
    rad = [r] * len(holes) + [float(h.params["radius"]) for h in others]  # (a neighbour keeps its bore)
    segs = []
    for h in allh:
        o = np.asarray(h.params["axis_origin"], float)
        d = np.asarray(h.params["axis_dir"], float)
        t0, t1 = h.params["t_range"]
        segs.append((o, o + (t1 - t0) * d))
    if len(segs) < 2:
        return
    mids = np.array([0.5 * (a + b) for a, b in segs])
    half = max(float(np.linalg.norm(b - a)) for a, b in segs) * 0.5
    tol = 1e-6 * max(geo.size, 1.0)
    thin = []

    def at(h):
        return fmt_pt(h.entry_point, geo.size)

    for i, j in sorted(cKDTree(mids).query_pairs(r + max(rad) + 2 * half + 10 * tol)):
        if i >= len(holes) and j >= len(holes):
            continue  # two holes that stay as they are
        dist = _segment_distance(*segs[i], *segs[j])
        if dist <= float(allh[i].params["radius"]) + float(allh[j].params["radius"]) + tol:
            continue  # they meet already (a cross-drilling): the resize does not join them
        wall = dist - rad[i] - rad[j]
        if wall <= tol:
            what = "they would overlap" if wall < -tol else "they would touch: no wall left"
            if j < len(holes):
                raise OperationError(f"resize_holes: the new Ø{2 * r:.4g} bores of the holes at {at(allh[i])} and "
                                     f"{at(allh[j])} would run into each other ({what}; axes {dist:.4g} apart) - "
                                     "nothing was changed")
            raise OperationError(f"resize_holes: the new Ø{2 * r:.4g} bore of the hole at {at(allh[i])} would run "
                                 f"into the neighbouring {allh[j].callout} at {at(allh[j])}, which stays ({what}; "
                                 f"axes {dist:.4g} apart) - nothing was changed")
        if wall < 0.5 * r:
            thin.append(wall)
    if thin:
        notes.append(f"{len(thin)} wall(s) next to the new bores thinner than a quarter of their diameter "
                     f"(thinnest {min(thin):.3g})")


def _seat_faces(h, r_new: float, notes: list[str]) -> list[int]:
    """Faces of a hole's counterbore(s) / countersink - the screw-head seat that resizing the bore
    keeps - or [] when there is none, or when the new bore would be as wide (then it goes, noted)."""
    p = h.params
    if not (p.get("counterbores") or p.get("countersink")) or p.get("grooves"):
        if p.get("entry_chamfer") or p.get("entry_round"):
            notes.append("edge breaks on the bore's rims removed with the old bore")
        return []
    r = float(p["radius"])
    seat: list[int] = []
    widest = np.inf
    breaks = False
    for s_ in p.get("segments") or []:
        k = s_["kind"]
        on_bore = k in ("cone", "torus") and float(s_.get("r_min", s_.get("breaks", r)) or r) <= r * (1 + 1e-6)
        if k == "cylinder" and s_["radius"] > r * (1 + 1e-9) and (s_.get("at_open_end", True) or s_.get("step")):
            seat += s_["faces"]
            widest = min(widest, float(s_["radius"]))
        elif k == "annulus" and s_.get("r_out", 0) > r * (1 + 1e-9):
            seat += s_["faces"]
        elif k == "cone" and s_.get("open") and not s_.get("tip") and s_.get("r_max", 0) > r * (1 + 1e-9) \
                and not (on_bore and _is_break(s_)):  # (an edge break on the bore's own rim is not a seat)
            seat += s_["faces"]
            widest = min(widest, float(s_["r_max"]))
        elif k == "torus" and s_.get("at_open_end", False):
            if s_.get("breaks") is not None and float(s_["breaks"]) <= r * (1 + 1e-6):
                breaks = True  # a round on the bore's rim goes with the bore
            else:
                seat += s_["faces"]
        elif k == "cone" and s_.get("open") and on_bore and _is_break(s_):
            breaks = True
    if breaks:
        notes.append("edge breaks on the bore's own rim removed with the old bore")
    if not seat:
        return []
    if r_new >= widest * (1 - 1e-9):
        what = "counterbore" if p.get("counterbores") else "countersink"
        notes.append(f"{what} removed: the new Ø{2 * r_new:.4g} bore is as wide as it (Ø{2 * widest:.4g})")
        return []
    if p.get("countersink") and not p.get("counterbores"):
        return []  # re-cut with the bore (filling the bore alone would extend the cone past its apex)
    return sorted({int(f) for f in seat})


def _is_break(seg) -> bool:
    """An edge break (small cone at a rim), as hole recognition judges it."""
    from .features import BREAK_RATIO

    return float(seg.get("r_max", 0.0)) - float(seg.get("r_min", 0.0)) <= BREAK_RATIO * float(seg.get("r_min", 0.0))


def _csk_spec(h, r_new: float):
    """The countersink to re-cut with a resized bore: (cone faces, wide-end t from base, inward sign,
    r_max, half angle), or None."""
    p = h.params
    if not p.get("countersink") or p.get("counterbores") or p.get("grooves"):
        return None
    t_lo, t_hi = p["t_range"]
    for s_ in p.get("segments") or []:
        if s_["kind"] == "cone" and s_.get("open") and not s_.get("tip") and s_.get("r_max", 0) > r_new * (1 + 1e-9):
            wide_hi = abs(s_["t1"] - t_hi) <= abs(s_["t0"] - t_lo)
            t_w = (s_["t1"] if wide_hi else s_["t0"]) - t_lo
            return {"faces": list(s_["faces"]), "t": float(t_w), "inward": -1.0 if wide_hi else 1.0,
                    "r_max": float(s_["r_max"]), "half_angle": float(s_["half_angle"])}
    return None


def _csk_tool(sp: dict, r: float):
    """Cone that re-cuts a countersink down to the new bore radius (sticks out of the entry face)."""
    from OCP.BRepPrimAPI import BRepPrimAPI_MakeCone
    from OCP.gp import gp_Ax2, gp_Dir, gp_Pnt

    c = sp["csk"]
    d = np.asarray(sp["d"], float) * c["inward"]
    tan = np.tan(np.radians(c["half_angle"]))
    ext = max(r, 0.05 * sp["span"])
    depth = (c["r_max"] - r) / tan
    p0 = np.asarray(sp["base"], float) + c["t"] * np.asarray(sp["d"], float) - ext * d
    return BRepPrimAPI_MakeCone(gp_Ax2(gp_Pnt(*p0), gp_Dir(*d)), c["r_max"] + ext * tan, r, ext + depth).Shape()


def holes_opening_into(geo: Geometry, holes) -> list:
    """Other holes that open into ``holes`` (a feed hole running into a bore, the pieces of a cross
    drilling): filling one of ``holes`` would change them."""
    mine = {int(f) for h in holes for f in h.faces.ids}
    out = []
    for o in geo.features._all_holes():
        if any(o is h for h in holes):
            continue
        ent = o.params.get("entry")
        if {int(f) for f in (ent.ids if hasattr(ent, "ids") else ent or [])} & mine:
            out.append(o)
    return out


def _check_crossing_bores(geo: Geometry, holes, step1) -> None:
    """Filling the old bores must leave every hole that opens into them as it was: OCC closes a filled
    bore by extending its neighbours, so a hole that ran into it would run on through the far wall."""
    changed = _extended_by_fill(geo, holes, step1)
    if changed:
        raise OperationError("resize_holes: " + "; ".join(
            f"the {o.callout} at {fmt_pt(o.entry_point, geo.size)}" for o in changed[:3])
            + " ends in a bore being resized - re-drilling it would leave that hole too long or not reaching "
            "the new bore; resize those holes in separate steps that do not fill a bore another hole ends in, "
            "or fill_holes (the holes ending in it then end at the filled surface) and cut new ones; nothing "
            "was changed")


def _extended_by_fill(geo: Geometry, holes, step1, others=None) -> list:
    """Holes opening into ``holes`` that ``step1`` (a fill of them) made longer than their own drill."""
    others = holes_opening_into(geo, holes) if others is None else others
    if not others:
        return []
    from .features import _cyl_range

    fm = step1.maps["face"]
    new = step1.geometry
    tol = 1e-6 * max(geo.size, 1.0)
    changed = []
    def line(h):
        d_ = np.asarray(h.params["axis_dir"], float)
        d_ = d_ / np.linalg.norm(d_)
        return d_, np.asarray(h.params["axis_origin"], float)

    for o in others:  # its walls may close over the filled bore (a cross drilling: its pieces on both
        d, p0 = line(o)  # sides join up again), but it must not get longer than the drill it is a piece of
        t0, t1 = o.params["t_range"]  # - a hole that ended in the bore would run on through the far wall
        lo, hi = 0.0, t1 - t0
        for q in others:  # the other pieces of the same drill (same line, same diameter)
            dq, pq = line(q)
            v = pq - p0
            if q is o or abs(abs(float(dq @ d)) - 1) > 1e-9 or np.linalg.norm(v - (v @ d) * d) > tol \
                    or abs(float(q.params["radius"]) - float(o.params["radius"])) > tol:
                continue
            a_, b_ = q.params["t_range"]
            ends = [float((pq - p0) @ d), float((pq + (b_ - a_) * dq - p0) @ d)]
            lo, hi = min(lo, hi, *ends), max(lo, hi, *ends)
        for f in o.faces.ids:
            img = fm.forward([int(f)])[0]
            if not len(img):
                changed.append(o)
                break
            if new.face_table.type[int(img[0]) - 1] != "cylinder":
                continue
            a_, b_ = _cyl_range(new, int(img[0]), d, p0)
            if a_ < min(lo, hi) - tol - 1e-6 * abs(hi) or b_ > max(lo, hi) + tol + 1e-6 * abs(hi):
                changed.append(o)
                break
    return changed


def _fill_keeping_neighbours(geo: Geometry, ids: list[int], res: ImprintResult, method: str):
    """``res`` filled whole holes in ``ids``; if that made a hole ending in one of them longer (OCC extends
    the neighbours of a filled bore), fill only the bores' own void instead: the part plus
    (fill of the bores and those holes) minus (fill of those holes alone) - exactly the bores' cavity,
    whatever their shape. The rest of ``ids`` is then removed as usual. None: nothing to do."""
    from OCP.BRepAlgoAPI import BRepAlgoAPI_Cut, BRepAlgoAPI_Fuse
    from OCP.BRepCheck import BRepCheck_Analyzer
    from OCP.ShapeUpgrade import ShapeUpgrade_UnifySameDomain

    idset = set(ids)
    ft, a = geo.face_table, geo.adjacency
    if not any(ft.type[f - 1] == "cylinder" and any(ft.type[b - 1] == "cylinder" and b not in idset
                                                   for b in a.pair_b[a.pairs_of(f)].tolist()) for f in ids):
        return None  # no removed bore meets a kept one
    holes = geo.features._all_holes()
    whole = [h for h in holes if {int(f) for f in h.faces.ids} <= idset]
    if not whole:
        return None
    others = [o for o in holes_opening_into(geo, whole) if not {int(f) for f in o.faces.ids} <= idset]
    bad = _extended_by_fill(geo, whole, res, others)
    if not bad:
        return None
    hole_f = sorted({int(f) for h in whole for f in h.faces.ids})
    keep_f = sorted({int(f) for o in bad for f in o.faces.ids})
    both = _defeature_plain(geo, Selection(geo, "face", sorted(set(hole_f) | set(keep_f)), None), method)
    alone = _defeature_plain(geo, Selection(geo, "face", keep_f, None), method)
    if _extended_by_fill(geo, bad, alone):
        raise OperationError("filling " + "; ".join(f"the {h.callout}" for h in whole[:3]) + " would lengthen "
                             "holes that end in it, and they end in further holes - fill them together; nothing "
                             "was changed")
    cut = BRepAlgoAPI_Cut(both.geometry.shape, alone.geometry.shape)
    if not cut.IsDone():
        raise OperationError("filling a bore that other holes end in: the cavity could not be built; "
                             "nothing was changed")
    fu = BRepAlgoAPI_Fuse(geo.shape, cut.Shape())
    if not fu.IsDone():
        raise OperationError("filling a bore that other holes end in: the cavity could not be fused; "
                             "nothing was changed")
    fused = Geometry(fu.Shape(), name=geo.name, length_unit=geo.length_unit)
    usd = ShapeUpgrade_UnifySameDomain(fu.Shape(), True, True, False)
    usd.Build()
    new = Geometry(usd.Shape(), name=geo.name, length_unit=geo.length_unit)
    v0, v1, vb = geo.volume(), new.volume(), both.geometry.volume()
    tol = 1e-6 * max(abs(vb), 1e-300)
    if not BRepCheck_Analyzer(new.shape).IsValid() or new.n_solids != geo.n_solids \
            or not v0 - tol <= v1 <= vb + tol:
        raise OperationError("filling a bore that other holes end in gave an invalid result; nothing was changed")
    m1 = history_from_algo(fu, geo, fused)
    m2 = history_from_algo(usd.History(), fused, new)
    maps = {k: m1[k].compose(m2[k]) for k in m1}
    fm = maps["face"]
    for f in hole_f:  # the filled bores' faces are gone, whatever touched them
        fm.modified.pop(f, None)
        fm.generated.pop(f, None)
        fm.deleted.add(f)
    rep = {"removed_faces": len(ids), "faces": f"{geo.n_faces} -> {new.n_faces}", "volume_change": float(v1 - v0),
           "method": "cavity fill", "notes": [f"{len(bad)} hole(s) ending in the filled bore(s) now end at its "
                                              "surface (not run on through the far wall)"]}
    rest = sorted(idset - set(hole_f))
    rest_new = sorted({int(j) for f in rest for j in fm.forward([f])[0]})
    if not rest_new:
        return ImprintResult(new, maps, {}, rep)
    sub_ = _defeature_plain(new, Selection(new, "face", rest_new, None), method)
    maps = {k: maps[k].compose(sub_.maps[k]) for k in maps}
    rep.update(faces=f"{geo.n_faces} -> {sub_.geometry.n_faces}",
               volume_change=float(sub_.geometry.volume() - v0),
               method=_join_methods("cavity fill", sub_.report.get("method", "occ")))
    return ImprintResult(sub_.geometry, maps, {}, rep)


def _bore_hosts(geo: Geometry, h, seat: list[int]) -> list[int]:
    """Faces the remaining bore runs between: its neighbours outside the hole (exit face, seat floor
    or cone)."""
    a = geo.adjacency
    mine = {int(f) for f in h.faces.ids}
    bore = mine - set(seat)
    out = set()
    for f in bore:
        for b in a.pair_b[a.pairs_of(f)].tolist():
            if int(b) not in bore and (int(b) not in mine or int(b) in seat):
                out.add(int(b))
    return sorted(out)


def resize_holes(geo: Geometry, holes, diameter: float, keep_seats: bool = True) -> ImprintResult:
    """Replace the bore of each hole by a plain bore of ``diameter`` on the same axis: through holes
    stay through, blind holes keep their bore depth and bottom (flat or drill point). A counterbore or
    countersink stays (the screw-head seat; only the bore below it changes) unless the new bore is as
    wide - then it goes with a note; entry chamfers/rounds go with the old bore (noted). The bores are
    filled first; the new ones are then inserted topologically where they sit between flat faces
    square to the axis with nothing else nearby (linear time), and cut with a Boolean otherwise -
    refused if that cut touches anything but the hole region. Patches and attributes on the hole carry
    to the new bore; the seat's faces are kept (modified). ``keep_seats=False`` fills counterbores and
    countersinks too: a plain bore of ``diameter`` from end to end (a shell-ready hole)."""
    if not holes:
        raise OperationError("resize_holes: no holes given")
    r = 0.5 * float(diameter)
    notes: list[str] = []
    _check_new_bores_apart(geo, holes, r, notes)
    seats = {id(h): (_seat_faces(h, r, notes) if keep_seats else []) for h in holes}
    if not keep_seats and any(h.params.get("counterbores") or h.params.get("countersink") for h in holes):
        notes.append("counterbores / countersinks filled down to the bore (keep_seats=False)")
    all_faces = sorted({int(f) for h in holes for f in h.faces.ids if int(f) not in seats[id(h)]})
    try:
        step1 = defeature(geo, Selection(geo, "face", all_faces, None), keep_neighbours=False)
    except OccTimeout as exc:
        why = str(exc).split(";")[0]
        raise OccTimeout(f"resize_holes: filling the {len(holes)} old bores took OCC too long ({why}) - resize "
                         "the holes in smaller groups (by region), or fill_holes and cut new ones; nothing was "
                         "changed") from exc
    except OperationError:
        reb = _resize_by_rebuild(geo, holes, r, keep_seats)  # (a bore under a counterdrill's conical floor)
        if reb is None:
            raise
        return reb
    mid = step1.geometry
    _check_crossing_bores(geo, holes, step1)
    specs = [(h, _bore_spec(h, r, notes)) for h in holes]
    for h, sp in specs:
        c = _csk_spec(h, r) if keep_seats else None  # (keep_seats=False: the countersink is filled, not re-cut)
        if c is not None:
            sp["csk"] = c
    hosts = {id(h): step1.maps["face"].forward(
        _bore_hosts(geo, h, seats[id(h)]) if seats[id(h)] else h.params["entry"].ids)[0].tolist() for h in holes}
    fast = _insert_bores(mid, [(h, sp, hosts[id(h)]) for h, sp in specs], r)
    if fast is not None:
        cur, maps2, done = fast
    else:
        cur, maps2, done = mid, {k: HistoryMap.identity(k, mid.count(k)) for k in step1.maps}, set()
    rest = [(h, sp) for h, sp in specs if id(h) not in done]
    maps = {k: step1.maps[k].compose(maps2[k]) for k in step1.maps}
    if rest:
        cut = _cut_bores(cur, rest, {id(h): maps2["face"].forward(hosts[id(h)])[0].tolist() for h, _ in rest}, r)
        new, maps3 = cut
        maps = {k: maps[k].compose(maps3[k]) for k in maps}
    else:
        new = cur
    created = sorted(maps["face"].new_ids_without_origin().tolist())
    # the new bore of each hole is the image of its old bore faces, so patches, sets and attributes
    # on the hole carry over to the resized hole
    fm = maps["face"]
    from scipy.spatial import cKDTree

    cc = new.face_table.centroid[np.asarray(created, np.int64) - 1] if created else np.zeros((0, 3))
    tree = cKDTree(cc) if len(cc) else None
    for h in holes:
        d = np.asarray(h.params["axis_dir"], float)
        o = np.asarray(h.params["axis_origin"], float)
        t0, t1 = h.params["t_range"]
        near = tree.query_ball_point(o + 0.5 * (t1 - t0) * d, r=(t1 - t0) + 4 * r + 1e-6 * new.size) \
            if tree is not None else []
        mine = [created[j] for j in sorted(near) if _coaxial(new, created[j], o, d)]
        csk = next((sp.get("csk") for h_, sp in specs if h_ is h), None)
        cones = [f for f in mine if new.face_table.type[f - 1] == "cone"] if csk else []
        for old_f in csk["faces"] if csk else []:  # the re-cut countersink is the old one
            fm.deleted.discard(int(old_f))
            fm.modified[int(old_f)] = sorted(set(cones))
        mine = [f for f in mine if f not in cones]
        if not h.params.get("through"):  # a blind hole's re-made bottom is its old bottom
            nft = new.face_table
            floors = [created[j] for j in sorted(near) if nft.type[created[j] - 1] == "plane"
                      and abs(float(np.dot(nft.normal[created[j] - 1], d))) > 1 - 1e-6
                      and np.linalg.norm(np.cross(nft.centroid[created[j] - 1] - o, d)) <= r * (1 + 1e-6)]
            tips = [f for f in mine if nft.type[f - 1] == "cone"]
            for s_ in h.params["segments"]:
                if s_["kind"] == "disk" and floors:
                    new_ = floors
                elif s_["kind"] == "cone" and s_.get("tip") and tips:
                    new_ = tips
                else:
                    continue
                for old_f in s_["faces"]:
                    fm.deleted.discard(int(old_f))
                    fm.modified[int(old_f)] = sorted(set(new_))
            mine = [f for f in mine if f not in tips]
        for old_f in (s_["faces"][0] for s_ in h.params["segments"] if s_["kind"] == "cylinder"
                      and abs(s_["radius"] - h.params["radius"]) <= 1e-9 * max(1.0, s_["radius"])):
            fm.deleted.discard(old_f)
            fm.modified[old_f] = sorted(set(fm.modified.get(old_f, [])) | set(mine))
    rep = {"holes": len(holes), "diameter": 2 * r, "faces": f"{geo.n_faces} -> {new.n_faces}",
           "volume_change": float(new.volume() - geo.volume()),
           "method": "topological" if not rest else ("boolean" if not done else "topological+boolean")}
    kept = sum(1 for h, sp in specs if seats[id(h)] or sp.get("csk"))
    if kept:
        rep["seats_kept"] = kept
    if notes:
        rep["notes"] = sorted(set(notes))
    return ImprintResult(new, maps, {"holes": created}, rep)


def _bore_spec(h, r: float, notes: list[str]) -> dict:
    """Where the new bore goes: entry plane(s) along the axis, depth and bottom."""
    p = h.params
    d = np.asarray(p["axis_dir"], float)
    base = np.asarray(p["axis_origin"], float)  # axis point at t_range[0]
    tmin, tmax = p["t_range"]
    span = tmax - tmin
    if p["through"]:
        return {"through": True, "d": d, "base": base, "span": span}
    c0, c1 = p["cyl_range"]
    bottom = p["bottom"]
    if bottom in ("flat", "filleted"):  # keep the floor where it was (a floor chamfer/fillet ends the
        ct = p["closed_t"]                # cylinder short of the floor)
        if p["open_end"] == "max":
            c0 = ct
        else:
            c1 = ct
    if bottom == "other":
        raise OperationError("resize_holes: the hole bottom is not flat, a drill point or a ball end; "
                             "fill the hole and cut the new one instead")
    if bottom == "filleted":
        notes.append("bottom fillet not reproduced (flat bottom at the original floor)")
    if bottom == "ball":
        notes.append("ball end re-made with the new radius: the hole depth changes with it")
    tip = ("ball" if bottom == "ball" else
           next((s_["half_angle"] for s_ in p["segments"] if s_["kind"] == "cone" and s_.get("tip")), None))
    return {"through": False, "d": d, "base": base, "span": span, "c0": c0, "c1": c1, "tip": tip,
            "open_end": p["open_end"]}


def _bore_tool(sp: dict, r: float, entry_t: list[float] | None = None):
    """Tool solid for one new bore. With ``entry_t`` (axial positions of the entry planes) the tool
    starts and ends exactly on them (topological insertion); without, it sticks out (Boolean cut)."""
    d, base, span = sp["d"], sp["base"], sp["span"]
    if sp["through"]:
        if entry_t is not None:
            t0, t1 = min(entry_t), max(entry_t)
            return _tipped(base, d, r, t0, t1, None)
        ext = max(2 * r, 0.05 * span)
        return _tipped(base, d, r, -ext, span + ext, None)
    if sp["open_end"] == "max":  # entry at t_max: bore along -d from the entry
        te = entry_t[0] if entry_t is not None else span
        start = -0.0 if entry_t is not None else -max(2 * r, 0.05 * span)
        return _tipped(base + te * d, -d, r, start, te - sp["c0"], sp["tip"])
    te = entry_t[0] if entry_t is not None else 0.0
    start = 0.0 if entry_t is not None else -max(2 * r, 0.05 * span)
    return _tipped(base + te * d, d, r, start, sp["c1"] - te, sp["tip"])


def _in_face(geo: Geometry, f: int, q, tol: float, cache: dict) -> bool:
    """Is point ``q`` (on the surface of face ``f``) inside the face? OCC's classifier walks every inner
    loop (a host plate with thousands of holes makes resizing quadratic), so: inside the outer wire
    (a face of that wire alone, cached) and inside no inner loop whose box contains ``q`` (those are
    classified exactly, usually none)."""
    from OCP.BRep import BRep_Tool
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeFace
    from OCP.BRepClass import BRepClass_FaceClassifier
    from OCP.BRepTools import BRepTools
    from OCP.TopAbs import TopAbs_FORWARD, TopAbs_IN

    if f not in cache:
        F = _occ.DOWNCAST["face"](geo.shape_of("face", f).Oriented(TopAbs_FORWARD))
        outer = BRepTools.OuterWire_s(F)
        inner = [w for w in _relative_children(F) if not w.IsSame(outer)]
        if outer.IsNull() or len(inner) < 50:
            cache[f] = (F, None, None, None)
        else:
            mk = BRepBuilderAPI_MakeFace(BRep_Tool.Surface_s(F), _occ.DOWNCAST["wire"](outer), True)
            ib = np.array([_bbox_of(w) for w in inner]).reshape(-1, 6)
            cache[f] = (F, mk.Face() if mk.IsDone() else None, inner, ib)
    F, outer_face, inner, ib = cache[f]
    if outer_face is None:
        return BRepClass_FaceClassifier(F, q, tol).State() == TopAbs_IN
    if BRepClass_FaceClassifier(outer_face, q, tol).State() != TopAbs_IN:
        return False
    p = np.array([q.X(), q.Y(), q.Z()])
    cand = np.flatnonzero(np.all(ib[:, :3] - tol <= p, axis=1) & np.all(ib[:, 3:] + tol >= p, axis=1))
    if not len(cand):
        return True
    return BRepClass_FaceClassifier(F, q, tol).State() == TopAbs_IN  # rare: exact, with every loop


def _insert_bores(geo: Geometry, items, rad: float, rtol: float = 1e-7):
    """Topological insertion of new bores (see :func:`resize_holes`). ``items``: (hole, spec, host
    face ids). Returns (geometry, maps, done hole ids) or None when no hole qualifies or the result
    fails the validity / volume checks."""
    from OCP.BRep import BRep_Builder
    from OCP.BRepAdaptor import BRepAdaptor_Curve, BRepAdaptor_Surface
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeWire
    from OCP.BRepGProp import BRepGProp
    from OCP.GProp import GProp_GProps
    from OCP.TopAbs import TopAbs_EDGE, TopAbs_FACE, TopAbs_FORWARD, TopAbs_REVERSED, TopAbs_SHELL

    tol = 1e-6 * max(geo.size, 1.0)
    ft = geo.face_table
    plan = []
    boxes = []
    for h, sp, hosts in items:
        if sp.get("csk"):  # the countersink is re-cut with the bore: Boolean
            continue
        d = sp["d"]
        need = 2 if sp["through"] else 1
        if len(hosts) != need:
            continue
        if any(ft.type[f - 1] != "plane" or abs(abs(np.dot(ft.normal[f - 1], d)) - 1) > 1e-9 for f in hosts):
            continue
        t_planes = [float(np.dot(ft.point[f - 1] - sp["base"], d)) for f in hosts]
        plan.append((h, sp, hosts, t_planes))
    if not plan:
        return None
    built = []
    for h, sp, hosts, tp in plan:
        tool = _bore_tool(sp, rad, tp)
        faces = _explore(tool, TopAbs_FACE)
        caps, holef = {}, []
        for fc in faces:
            ad = BRepAdaptor_Surface(_occ.DOWNCAST["face"](fc), False)
            on = None
            if ad.GetType() == 0:  # GeomAbs_Plane
                c = ad.Plane().Location()
                c = np.array([c.X(), c.Y(), c.Z()])
                for f, t in zip(hosts, tp, strict=True):
                    if abs(np.dot(c - (sp["base"] + t * sp["d"]), sp["d"])) <= 10 * tol:
                        on = f
            if on is not None:
                caps[on] = fc
            else:
                holef.append(fc)
        if set(caps) != set(hosts):
            continue
        g = GProp_GProps()
        BRepGProp.VolumeProperties_s(tool, g)
        bb = _bbox_of(tool)
        built.append((h, hosts, tool, caps, holef, g.Mass(), bb))
        boxes.append(bb)
    if not built:
        return None
    # nothing but the hosts may come near a new bore (bounding boxes), and new bores must not meet
    B = np.array(boxes)
    # anything closer than a small gap goes to the Boolean (which handles touching/tangent cases or
    # refuses them); the hosts themselves are excluded below
    shrink = -max(100 * tol, 1e-3 * rad)
    fb = ft.bbox
    et = geo.edge_table
    a = geo.adjacency
    ok = []
    from scipy.spatial import cKDTree

    cen = 0.5 * (B[:, :3] + B[:, 3:])
    half = 0.5 * np.linalg.norm(B[:, 3:] - B[:, :3], axis=1)
    tree = cKDTree(cen)
    fcen = 0.5 * (fb[:, :3] + fb[:, 3:])
    fhalf = 0.5 * np.linalg.norm(fb[:, 3:] - fb[:, :3], axis=1)
    # faces by size: the few big ones (the plate's own faces) are box-tested directly, the rest through
    # a KD-tree with a radius bounded by the small faces - one host plate face would otherwise make
    # every query return every face (quadratic in the holes)
    cut = max(4.0 * float(np.median(fhalf)) if len(fhalf) else 0.0, float(half.max()))
    big = np.flatnonzero(fhalf > cut)
    small = np.flatnonzero(fhalf <= cut)
    ftree = cKDTree(fcen[small]) if len(small) else None
    smax = float(fhalf[small].max()) if len(small) else 0.0
    gap = -shrink
    in_cache: dict = {}
    for k, (_h, hosts, tool, caps, _hf, _v, bb) in enumerate(built):
        lo, hi = bb[:3] + shrink, bb[3:] - shrink  # grown box
        clash = False
        # bounding boxes first, then the exact distance (boxes are loose on rotated parts)
        near = small[ftree.query_ball_point(cen[k], r=half[k] + smax - shrink)] if ftree is not None \
            else np.zeros(0, np.int64)
        cand = np.concatenate([np.asarray(near, np.int64), big])
        hit = cand[np.all(fb[cand, :3] <= hi, axis=1) & np.all(fb[cand, 3:] >= lo, axis=1)] if len(cand) else cand
        for j in np.sort(hit).tolist():
            f = j + 1
            if f in hosts:
                continue
            if _closer_than(tool, geo.shape_of("face", f), gap) \
                    or _inside_solid(tool, geo.face_table.point[f - 1]):  # wholly inside the bore
                clash = True
                break
        if not clash:
            for j in tree.query_ball_point(cen[k], r=2 * half.max() - shrink):
                if j != k and np.all(B[j, :3] <= hi) and np.all(B[j, 3:] >= lo) \
                        and _closer_than(tool, built[j][2], gap):
                    clash = True
                    break
        if not clash:  # host edges (outer boundary, other holes) must stay clear of the new circle
            for f in hosts:
                fe = a.face_edges.row(f)
                eb = et.bbox[fe - 1]
                near = np.all(eb[:, :3] <= hi, axis=1) & np.all(eb[:, 3:] >= lo, axis=1)
                if any(_closer_than(tool, geo.shape_of("edge", int(e)), gap) for e in fe[near]):
                    clash = True
                    break
        if not clash:
            # no host edge comes near the circle (above), so the circle is inside its host iff a point of
            # it is: one classification per host
            for f in hosts:
                e = _explore(caps[f], TopAbs_EDGE)[0]
                c = BRepAdaptor_Curve(_occ.DOWNCAST["edge"](e))
                q = c.Value(c.FirstParameter())
                if not _in_face(geo, f, q, tol, in_cache):
                    clash = True
                    break
        if not clash:
            ok.append(k)
    if not ok:
        return None
    # new host faces: old wires + the bore circles as inner loops (clockwise about the plane normal)
    new_host, add_faces = {}, {}
    bld = BRep_Builder()
    loops: dict[int, list] = {}
    for k in ok:
        h, hosts, tool, caps, holef, _v, _bb = built[k]
        for f in hosts:
            for e in _explore(caps[f], TopAbs_EDGE):
                ed = _occ.DOWNCAST["edge"](e)
                loops.setdefault(f, []).append(ed)
        add_faces[k] = [fc.Reversed() for fc in holef]
    for f, edges in loops.items():
        F = geo.shape_of("face", f)
        Ff = _occ.DOWNCAST["face"](F.Oriented(TopAbs_FORWARD))
        ns = BRepAdaptor_Surface(Ff, False).Plane().Axis().Direction()
        ns = np.array([ns.X(), ns.Y(), ns.Z()])
        nf = Ff.EmptyCopied()
        for w in _relative_children(F):
            bld.Add(nf, w)
        for ed in edges:
            ax = BRepAdaptor_Curve(_occ.DOWNCAST["edge"](ed.Oriented(TopAbs_FORWARD))).Circle().Axis().Direction()
            ccw = float(np.dot(ns, [ax.X(), ax.Y(), ax.Z()])) > 0
            w = BRepBuilderAPI_MakeWire(_occ.DOWNCAST["edge"](ed.Oriented(TopAbs_REVERSED if ccw else
                                                                          TopAbs_FORWARD))).Wire()
            bld.Add(nf, w)
        new_host[f] = nf
    shell_of = {}
    for si, sh in enumerate(_explore(geo.shape, TopAbs_SHELL)):
        for fc in _relative_children(sh):
            fid = geo.id_of("face", fc)
            if fid in new_host:
                shell_of[fid] = si
    from OCP.TopAbs import TopAbs_SOLID
    from OCP.TopoDS import TopoDS_Compound

    sol = []
    for so in _explore(geo.shape, TopAbs_SOLID):
        nso = so.EmptyCopied()
        for sh in _relative_children(so):
            nsh = sh.EmptyCopied()
            mine = set()
            for fc in _relative_children(sh):
                fid = geo.id_of("face", fc)
                if fid in new_host:
                    bld.Add(nsh, new_host[fid].Oriented(fc.Orientation()))
                    mine.add(fid)
                else:
                    bld.Add(nsh, fc)
            for k in ok:
                if set(built[k][1]) & mine:
                    for fc in add_faces[k]:
                        bld.Add(nsh, fc)
            nsh.Closed(True)
            bld.Add(nso, nsh)
        sol.append(nso.Oriented(so.Orientation()))
    if len(sol) == 1 and geo.shape.ShapeType() == TopAbs_SOLID:
        shape = sol[0]
    else:
        shape = TopoDS_Compound()
        bld.MakeCompound(shape)
        for x in sol:
            bld.Add(shape, x)
    # the geometry of every new loop was checked above (inside its host, clear of all other edges and
    # bores); the analyzer runs on the new faces only (it is quadratic in the loops of a face)
    if not _valid_rebuilt(shape, [fc for k in ok for fc in add_faces[k]]):
        return None
    new = Geometry(shape, name=geo.name, length_unit=geo.length_unit)
    v_tools = sum(built[k][5] for k in ok)
    if abs(new.volume() - (geo.volume() - v_tools)) > rtol * max(geo.volume(), 1e-300) + 1e-9 * v_tools:
        return None
    maps = history_from_algo(_Replaced(new_host, geo), geo, new)
    return new, maps, {id(built[k][0]) for k in ok}


def _bbox_of(shape) -> np.ndarray:
    from .geometry.shape import _bbox

    return _bbox(shape)


def _cut_bores(mid: Geometry, items, entry_hosts: dict, rad: float) -> tuple[Geometry, dict]:
    """Boolean cut of the new bores (general case); refused if anything but the entry faces changes."""
    from OCP.BRepAlgoAPI import BRepAlgoAPI_Cut

    tools = [_bore_tool(sp, rad) for _h, sp in items] + [_csk_tool(sp, rad) for _h, sp in items if sp.get("csk")]
    cut = BRepAlgoAPI_Cut()
    cut.SetArguments(_to_list([mid.shape]))
    cut.SetTools(_to_list(tools))
    cut.SetRunParallel(True)
    cut.Build()
    if not cut.IsDone():
        raise OperationError("resize_holes: cutting the new bores failed")
    new = Geometry(cut.Shape(), name=mid.name, length_unit=mid.length_unit)
    _check_valid(new.shape, "resize_holes")
    maps2 = history_from_algo(cut, mid, new)
    touched = [i for i in range(1, mid.n_faces + 1)
               if i in maps2["face"].deleted or len(maps2["face"].modified.get(i, [])) != 1
               or (maps2["face"].modified.get(i) and not _same_area(mid, i, new, maps2["face"].modified[i][0]))]
    allowed = {int(f) for h, _sp in items for f in entry_hosts[id(h)]}
    bad = [i for i in touched if i not in allowed]
    if bad:
        a = mid.adjacency
        hosts = {int(f) for h, _sp in items for f in entry_hosts[id(h)]}
        hole_of = {int(f): h for h in mid.features.holes() for f in h.faces.ids}
        nb_holes = {id(hole_of[f]): hole_of[f] for f in bad if f in hole_of}
        rest = [f for f in bad if f not in hole_of]
        side = [f for f in rest if any(int(b) in hosts for b in a.pair_b[a.pairs_of(f)].tolist())]
        inner = [f for f in rest if f not in side]
        bits = []
        if nb_holes:
            bits.append("would run into the neighbouring " + "; ".join(
                f"{h.callout} at {fmt_pt(h.entry_point, mid.size)}" for h in nb_holes.values()))
        if side:
            bits.append("breaks out through " + _describe_faces(mid, side))
        if inner:
            bits.append("would cut into " + _describe_faces(mid, inner))
        what = " and ".join(bits)
        raise OperationError(f"resize_holes: the new Ø{2 * rad:.4g} bore {what} - a neighbouring feature or the "
                             "part's edge is in the way; nothing was changed")
    return new, maps2


def _describe_faces(geo: Geometry, ids, n: int = 4) -> str:
    """'face 7 (sphere at (4, 0, 5)), face 9 (plane at ...)' - enough to find them in a viewer."""
    ft = geo.face_table
    parts = []
    for f in list(ids)[:n]:
        parts.append(f"face {int(f)} ({ft.type[int(f) - 1]} at {fmt_pt(ft.centroid[int(f) - 1], geo.size)})")
    more = f" and {len(ids) - n} more" if len(ids) > n else ""
    return ", ".join(parts) + more if parts else "no face"


def _defeature_hint(geo: Geometry, ids) -> str:
    """Why OCC typically refuses: part of a feature is missing from the request (a neighbour of the
    removed faces that belongs to the same blend chain / step), or the neighbours cannot meet."""
    a, S = geo.adjacency, {int(f) for f in ids}
    ft = geo.face_table
    partners = sorted({int(b) for f in S for b, e in zip(a.pair_b[a.pairs_of(f)].tolist(),
                                                           a.pair_edge[a.pairs_of(f)].tolist(), strict=True)
                       if int(b) not in S and a.edge_angle[int(e) - 1] < 1.0 and ft.type[int(b) - 1] != "plane"})
    if partners:
        return (f"Tangent curved neighbours {partners[:6]} look like the rest of the same blend: remove them "
                "together (select the whole feature, e.g. m.features.fillets(...)), or keep the feature.")
    area = float(ft.area[np.asarray(sorted(S)) - 1].sum())
    walls = sorted({int(b) for f in S for b in a.pair_b[a.pairs_of(f)].tolist()
                    if int(b) not in S and ft.area[int(b) - 1] < area})
    if walls:
        return (f"Small neighbours {walls[:6]} look like the walls of the same feature (a step's or pad's side "
                "faces): include them, or keep the feature.")
    return ("The neighbouring faces cannot be extended to meet there; remove the whole feature (all its faces) "
            "or keep it.")


def _tipped(base, d, r, t0, t1, half_angle):
    """Bore of radius r from t0 to t1 along d (from ``base``), with a drill point (cone of the given
    half angle) or, for ``half_angle="ball"``, a ball end beyond t1."""
    from OCP.BRepAlgoAPI import BRepAlgoAPI_Fuse
    from OCP.BRepPrimAPI import BRepPrimAPI_MakeCone, BRepPrimAPI_MakeCylinder, BRepPrimAPI_MakeSphere
    from OCP.gp import gp_Ax2, gp_Dir, gp_Pnt

    d = np.asarray(d, float)
    p0 = np.asarray(base, float) + t0 * d
    cyl = BRepPrimAPI_MakeCylinder(gp_Ax2(gp_Pnt(*p0), gp_Dir(*d)), r, t1 - t0).Shape()
    if half_angle is None:
        return cyl
    p1 = np.asarray(base, float) + t1 * d
    if half_angle == "ball":
        end = BRepPrimAPI_MakeSphere(gp_Pnt(*p1), r).Shape()
    else:
        h = r / np.tan(np.radians(abs(float(half_angle))))
        end = BRepPrimAPI_MakeCone(gp_Ax2(gp_Pnt(*p1), gp_Dir(*d)), r, 0.0, h).Shape()
    return BRepAlgoAPI_Fuse(cyl, end).Shape()


def _coaxial(g: Geometry, f: int, o, d) -> bool:
    ft = g.face_table
    if ft.type[f - 1] not in ("cylinder", "cone"):
        return ft.type[f - 1] == "plane" and abs(abs(np.dot(ft.normal[f - 1], d)) - 1) < 1e-6 and \
            np.linalg.norm(np.cross(ft.centroid[f - 1] - o, d)) < 1e-6 * max(g.size, 1.0)
    dd = ft.axis_dir[f - 1]
    v = ft.axis_origin[f - 1] - o
    return abs(abs(np.dot(dd, d)) - 1) < 1e-9 and np.linalg.norm(v - np.dot(v, d) * d) < 1e-6 * max(g.size, 1.0)


def _same_area(a: Geometry, i: int, b: Geometry, j: int) -> bool:
    x, y = a.face_table.area[i - 1], b.face_table.area[j - 1]
    return abs(x - y) <= 1e-9 * max(abs(x), abs(y), 1.0)


# ======================================================================================
# Holes cut again from their own profile: when OCC cannot fill a hole alone (two drill points that
# meet - a drilled elbow; a bore under a counterdrill's conical floor), fill the holes together and
# cut back those that stay, as drilled
# ======================================================================================

def _hole_tool(h, r_new: float | None = None, seats: bool = True, ext: float | None = None):
    """The hole's void as a solid of revolution, rebuilt from its recognised profile (bore, drill point,
    counterbores, conical floors, countersinks, entry chamfers, undercuts); ``r_new``: the main bore
    re-made at that radius (a cone that meets the bore runs on until it meets the new one), ``seats=False``:
    without its counterbores and countersinks. Open ends stick out by ``ext``. None when the hole has a
    surface this cannot rebuild (a round, a ball end, a freeform break)."""
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeFace, BRepBuilderAPI_MakePolygon
    from OCP.BRepPrimAPI import BRepPrimAPI_MakeRevol
    from OCP.gp import gp_Ax1

    p = h.params
    d = np.asarray(p["axis_dir"], float)
    d = d / np.linalg.norm(d)
    o = np.asarray(p["axis_origin"], float)  # t = 0 at t_range[0]
    tmin = float(p["t_range"][0])
    R0 = float(p["radius"])
    rn = R0 if r_new is None else float(r_new)
    tolr = 1e-6 * max(R0, 1.0)
    lines = []  # (ta, tb, ra, rb): r linear in t over [ta, tb]
    for s_ in p["segments"]:
        k = s_["kind"]
        if k in ("disk", "annulus"):
            continue
        if k == "cylinder":
            r = float(s_["radius"])
            bore = abs(r - R0) <= tolr
            if not seats and not bore and r > R0:
                continue
            r = rn if bore else r
            lines.append((s_["t0"] - tmin, s_["t1"] - tmin, r, r))
        elif k in ("cone", "undercut"):
            rims = s_.get("rims") or {}
            if s_.get("tip"):
                if len(rims) != 1:
                    return None
                (r1, t1_), = rims.items()
                mid_ = 0.5 * (s_["t0"] + s_["t1"])
                sgn = 1.0 if mid_ > t1_ else -1.0
                r1 = rn if abs(r1 - R0) <= tolr else r1
                h_ = r1 / np.tan(np.radians(s_["half_angle"]))
                (ta, ra), (tb, rb) = sorted([(t1_ - tmin, r1), (t1_ + sgn * h_ - tmin, 0.0)])
                lines.append((ta, tb, ra, rb))
                continue
            if len(rims) != 2:
                return None
            (ra, ta), (rb, tb) = sorted(rims.items())
            seat = ra >= R0 - tolr and rb > R0 + tolr
            if not seats and seat:
                continue
            if abs(ra - R0) <= tolr and rb > ra:  # it meets the bore: run on to the axis (the envelope cuts it)
                slope = (tb - ta) / (rb - ra)
                ta, ra = ta - slope * ra, 0.0
            lines.append((ta - tmin, tb - tmin, ra, rb))
        else:
            return None  # a round, a ball end, a foreign floor: not rebuilt
    lines = [(ta, tb, ra, rb) if ta <= tb else (tb, ta, rb, ra) for ta, tb, ra, rb in lines]
    if not lines:
        return None
    eps = 1e-9 * max(p["t_range"][1] - tmin, 1.0)

    def r_at(ln, t):
        ta, tb, ra, rb = ln
        return ra if tb - ta <= eps else ra + (rb - ra) * (t - ta) / (tb - ta)

    T = sorted({x for ln in lines for x in ln[:2]})
    for i, a_ in enumerate(lines):  # where two lines cross inside their common range
        for b_ in lines[i + 1:]:
            lo, hi = max(a_[0], b_[0]), min(a_[1], b_[1])
            if hi - lo <= eps:
                continue
            fa, fb = r_at(a_, lo) - r_at(b_, lo), r_at(a_, hi) - r_at(b_, hi)
            if fa * fb < 0:
                T.append(lo + (hi - lo) * fa / (fa - fb))
    T = sorted(set(T))
    pts: list[tuple[float, float]] = []
    for t0, t1 in zip(T[:-1], T[1:], strict=True):
        if t1 - t0 <= eps:
            continue
        tm = 0.5 * (t0 + t1)
        act = [ln for ln in lines if ln[0] - eps <= tm <= ln[1] + eps]
        if not act:
            return None  # a gap along the axis: not one hole
        best = max(act, key=lambda ln: r_at(ln, tm))
        pts += [(t0, r_at(best, t0)), (t1, r_at(best, t1))]
    if not pts:
        return None
    # open ends stick out of the part (an end at a face of the part, not in another hole and not a floor)
    ext = float(ext if ext is not None else max(2 * R0, 0.05 * (p["t_range"][1] - tmin)))
    ends = _open_ends(h)
    if pts[0][1] > tolr and "min" in ends:
        pts.insert(0, (pts[0][0] - ext, pts[0][1]))
    if pts[-1][1] > tolr and "max" in ends:
        pts.append((pts[-1][0] + ext, pts[-1][1]))
    prof = [(pts[0][0], 0.0)] + pts + [(pts[-1][0], 0.0)]
    clean = []
    for q in prof:
        if not clean or abs(q[0] - clean[-1][0]) > eps or abs(q[1] - clean[-1][1]) > tolr * 1e-3:
            clean.append(q)
    u = np.cross(d, [1.0, 0.0, 0.0] if abs(d[0]) < 0.9 else [0.0, 1.0, 0.0])
    u /= np.linalg.norm(u)
    poly = BRepBuilderAPI_MakePolygon()
    for t, r in clean:
        poly.Add(gp_Pnt(*(o + t * d + r * u)))
    poly.Close()
    face = BRepBuilderAPI_MakeFace(poly.Wire(), True)
    if not face.IsDone():
        return None
    rev = BRepPrimAPI_MakeRevol(face.Face(), gp_Ax1(gp_Pnt(*o), gp_Dir(*d)), 2 * np.pi)
    return rev.Shape() if rev.IsDone() else None


def _open_ends(h) -> set[str]:
    """Ends of a hole that open on a face of the part (not into another hole)."""
    from .features import _opens_into_bore

    p = h.params
    g = h.faces.geometry
    d = np.asarray(p["axis_dir"], float)
    d = d / np.linalg.norm(d)
    o = np.asarray(p["axis_origin"], float)
    span = p["t_range"][1] - p["t_range"][0]
    out = set()
    for F in p["entry"].ids:
        F = int(F)
        if _opens_into_bore(g, F) or g.face_table.type[F - 1] == "cone":
            continue
        t = float(np.dot(np.asarray(g.face_table.centroid[F - 1], float) - o, d))
        out.add("min" if abs(t) <= abs(span - t) else "max")
    return out


def _cut_tools(geo: Geometry, tools, what: str):
    """``geo`` minus ``tools`` (one Boolean), valid and with as many solids: (geometry, maps)."""
    from OCP.BRepAlgoAPI import BRepAlgoAPI_Cut
    from OCP.BRepCheck import BRepCheck_Analyzer

    op = BRepAlgoAPI_Cut()
    op.SetArguments(_to_list([geo.shape]))
    op.SetTools(_to_list(list(tools)))
    op.Build()
    if not op.IsDone():
        raise OperationError(f"{what}: cutting the holes again failed; nothing was changed")
    from OCP.ShapeUpgrade import ShapeUpgrade_UnifySameDomain

    cut = Geometry(op.Shape(), name=geo.name, length_unit=geo.length_unit)
    usd = ShapeUpgrade_UnifySameDomain(op.Shape(), True, True, False)  # (a bore filled and cut again: one face)
    usd.Build()
    new = Geometry(usd.Shape(), name=geo.name, length_unit=geo.length_unit)
    if not BRepCheck_Analyzer(new.shape).IsValid() or new.n_solids != geo.n_solids:
        raise OperationError(f"{what}: cutting the holes again gave an invalid part; nothing was changed")
    m1 = history_from_algo(op, geo, cut)
    m2 = history_from_algo(usd.History(), cut, new)
    return new, {k: m1[k].compose(m2[k]) for k in m1}


def _same_face_again(old: Geometry, f: int, new: Geometry) -> int | None:
    """The face of ``new`` that is old face ``f`` cut again (same kind and surface, at least as large)."""
    from .select import entity_at

    ft, nt = old.face_table, new.face_table
    hit = [int(i) for i in entity_at(new, "face", ft.point[f - 1], 1e-6 * max(old.size, 1.0)).ids]
    for j in hit:
        if nt.type[j - 1] != ft.type[f - 1]:
            continue
        if ft.type[f - 1] == "cylinder" and abs(float(nt.radius[j - 1]) - float(ft.radius[f - 1])) \
                > 1e-6 * max(1.0, float(ft.radius[f - 1])):
            continue
        if ft.type[f - 1] == "cone" and abs(abs(float(nt.half_angle[j - 1])) - abs(float(ft.half_angle[f - 1]))) > 1e-6:
            continue  # (a cone's reference radius depends on where it was built: its angle does not)
        if float(nt.area[j - 1]) >= float(ft.area[f - 1]) * (1 - 1e-4):
            return j
    return None


def _fill_by_rebuild(geo: Geometry, ids: list[int], method: str):
    """Fill the whole holes ``ids`` make up when OCC cannot fill them alone: fill them together with the
    holes they run into, then cut those again from their own profiles, as drilled. Checked: every face of a
    hole cut again is back, the same surface, at least as large. None: not whole holes, or not possible."""
    idset = set(ids)
    holes = geo.features._all_holes()
    whole = [h for h in holes if {int(f) for f in h.faces.ids} <= idset]
    if not whole or {int(f) for h in whole for f in h.faces.ids} != idset:
        return None
    a = geo.adjacency
    near = {int(b) for f in idset for b in a.pair_b[a.pairs_of(f)].tolist()} - idset
    keep = [h for h in holes if h not in whole and {int(f) for f in h.faces.ids} & near]
    if not keep:
        return None
    tools = [_hole_tool(k) for k in keep]
    if any(t is None for t in tools):
        return None
    allf = sorted(idset | {int(f) for k in keep for f in k.faces.ids})
    try:
        both = _defeature_plain(geo, Selection(geo, "face", allf, None), method)
    except OperationError:
        return None
    new, m2 = _cut_tools(both.geometry, tools, "fill_holes")
    maps = {k_: both.maps[k_].compose(m2[k_]) for k_ in both.maps}
    fm = maps["face"]
    for k in keep:  # the holes cut again are the holes they were: their faces carry over
        for f in k.faces.ids:
            j = _same_face_again(geo, int(f), new)
            if j is None:
                return None
            fm.deleted.discard(int(f))
            fm.generated.pop(int(f), None)
            fm.modified[int(f)] = [j]
    rep = {"removed_faces": len(ids), "faces": f"{geo.n_faces} -> {new.n_faces}",
           "volume_change": float(new.volume() - geo.volume()), "method": "rebuild",
           "notes": [f"{len(keep)} hole(s) it runs into filled with it and cut again as drilled "
                     "(OCC could not fill it alone)"]}
    return ImprintResult(new, maps, {}, rep)


def _resize_by_rebuild(geo: Geometry, holes, r: float, keep_seats: bool):
    """Re-drill ``holes`` at radius ``r`` when filling their bores alone fails (a bore under a conical
    counterbore floor): fill the whole holes, then cut each again from its own profile with the new bore
    (and its seats, unless ``keep_seats=False``). None if a hole cannot be rebuilt."""
    tools = [_hole_tool(h, r_new=r, seats=keep_seats) for h in holes]
    if any(t is None for t in tools):
        return None
    faces = sorted({int(f) for h in holes for f in h.faces.ids})
    fill = defeature(geo, Selection(geo, "face", faces, None), keep_neighbours=False)
    new, m2 = _cut_tools(fill.geometry, tools, "resize_holes")
    maps = {k_: fill.maps[k_].compose(m2[k_]) for k_ in fill.maps}
    fm = maps["face"]
    created = sorted(fm.new_ids_without_origin().tolist())
    nt = new.face_table
    for h in holes:
        p = h.params
        d = np.asarray(p["axis_dir"], float)
        d = d / np.linalg.norm(d)
        o = np.asarray(p["axis_origin"], float)
        mine = [j for j in created if _coaxial(new, j, o, d)]
        bore = [j for j in mine if nt.type[j - 1] == "cylinder"
                and abs(float(nt.radius[j - 1]) - r) <= 1e-6 * max(r, 1.0)]
        if not bore:
            raise OperationError(f"resize_holes: the {h.callout} could not be re-drilled; nothing was changed")
        R0 = float(p["radius"])
        for s_ in p["segments"]:
            for f in s_["faces"]:
                f = int(f)
                fm.deleted.discard(f)
                fm.generated.pop(f, None)
                if s_["kind"] == "cylinder" and abs(float(s_["radius"]) - R0) <= 1e-9 * max(1.0, R0):
                    fm.modified[f] = bore
                else:
                    j = _same_face_again(geo, f, new) if keep_seats else None
                    if j is not None:
                        fm.modified[f] = [j]
                    else:
                        fm.deleted.add(f)
    rep = {"holes": len(holes), "diameter": 2 * r, "faces": f"{geo.n_faces} -> {new.n_faces}",
           "volume_change": float(new.volume() - geo.volume()), "method": "rebuild",
           "notes": ["filled and cut again from the hole's own profile (OCC could not fill the bore alone)"]}
    return ImprintResult(new, maps, {"holes": created}, rep)
