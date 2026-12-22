"""Debug viewer (pyvista). Library-first: everything returns a Plotter or writes a screenshot.

>>> show(model.geometry, highlight=holes, screenshot="holes.png")      # doctest: +SKIP
>>> show(model.mesh, color_by="geom_id", screenshot="mesh.png")         # doctest: +SKIP
"""

from __future__ import annotations

import os

import numpy as np

from ..core.fields import require_mesh
from ..core.geometry.shape import Geometry
from ..core.mesh.mesh import Mesh
from ..core.sets import EntitySet

HIGHLIGHT = "#e4572e"
BASE = "#b8c4cc"


def _pv():
    import warnings

    import pyvista as pv

    # vtk's numpy_support still sets ndarray.shape (deprecated in NumPy 2.5); not ours to fix
    warnings.filterwarnings("ignore", category=DeprecationWarning, module="vtkmodules")

    return pv


def geometry_polydata(geo: Geometry):
    """Tessellated B-rep as PolyData with cell data ``face_id``."""
    pv = _pv()
    tess = geo.tessellation()
    faces = np.hstack([np.full((len(tess.triangles), 1), 3), tess.triangles]).ravel()
    poly = pv.PolyData(tess.points, faces)
    poly.cell_data["face_id"] = tess.face_of_triangle
    return poly


def edges_polydata(geo: Geometry, edge_ids=None):
    pv = _pv()
    lines = geo.edge_polylines()
    ids = range(1, len(lines) + 1) if edge_ids is None else edge_ids
    pts, cells, eid = [], [], []
    off = 0
    for i in ids:
        pl = lines[i - 1]
        if len(pl) < 2:
            continue
        pts.append(pl)
        cells.append(np.r_[len(pl), np.arange(off, off + len(pl))])
        eid.append(i)
        off += len(pl)
    if not pts:
        return pv.PolyData()
    poly = pv.PolyData(np.vstack(pts), lines=np.concatenate(cells))
    poly.cell_data["edge_id"] = np.asarray(eid)
    return poly


def show(obj, *, highlight: EntitySet | list[EntitySet] | None = None, color_by: str | None = None,
         field=None, screenshot: str | os.PathLike | None = None, off_screen: bool | None = None,
         show_edges: bool = True, window_size=(1200, 900), labels: bool = False, plotter=None,
         scalar_bar_title: str | None = None, clim=None, mark=None):
    """Show geometry, mesh or model; optionally highlight selections or colour by a field.

    ``highlight`` accepts face/edge/solid selections (geometry) or element/node sets (mesh).
    ``color_by``: ``"face"`` (geometry: one colour per face), ``"geom_id"``/``"geom_dim"``
    (mesh classification). ``field``: a node/element :class:`~gusset.Field` (first component or
    magnitude) for contour plots; ``scalar_bar_title``/``clim`` style it. ``mark``: points
    ``(n, 3)`` drawn as spheres (e.g. the governing location of a margin check).
    """
    pv = _pv()
    if hasattr(obj, "geometry") and hasattr(obj, "mesh"):  # Model
        obj = obj.mesh if obj.mesh is not None and (field is not None or color_by == "geom_id") \
            else (obj.geometry if obj.geometry is not None else obj.mesh)
    if off_screen is None:
        off_screen = screenshot is not None
    p = plotter or pv.Plotter(off_screen=off_screen, window_size=window_size)
    hl = [] if highlight is None else (highlight if isinstance(highlight, list) else [highlight])
    if isinstance(obj, Geometry):
        _add_geometry(p, obj, hl, color_by, show_edges, labels)
    elif isinstance(obj, Mesh):
        _add_mesh(p, obj, hl, color_by, field, show_edges, scalar_bar_title, clim)
    else:
        raise TypeError(f"cannot show {type(obj).__name__}")
    if mark is not None:
        p.add_points(np.atleast_2d(np.asarray(mark, float)), color="magenta", point_size=16,
                     render_points_as_spheres=True)
    p.add_axes()
    if screenshot is not None:
        p.screenshot(str(screenshot))
    elif not off_screen:
        p.show()
    return p


def _add_geometry(p, geo: Geometry, hl, color_by, show_edges, labels):
    poly = geometry_polydata(geo)
    face_hl = np.zeros(poly.n_cells, bool)
    for s in hl:
        if s.kind == "face":
            face_hl |= np.isin(poly.cell_data["face_id"], s.ids)
        elif s.kind == "solid":
            fids = np.unique(np.concatenate([geo.sub_ids("face", "solid", i) for i in s.ids]))
            face_hl |= np.isin(poly.cell_data["face_id"], fids)
    if color_by == "face":
        p.add_mesh(poly, scalars="face_id", cmap="tab20", show_scalar_bar=False)
    else:
        p.add_mesh(poly, color=BASE, smooth_shading=False)
    if face_hl.any():
        p.add_mesh(poly.extract_cells(np.flatnonzero(face_hl)), color=HIGHLIGHT)
    if show_edges:
        p.add_mesh(edges_polydata(geo), color="black", line_width=1.5)
    edge_sets = [s for s in hl if s.kind == "edge"]
    for s in edge_sets:
        p.add_mesh(edges_polydata(geo, s.ids), color=HIGHLIGHT, line_width=5)
    for s in hl:
        if s.kind == "vertex":
            p.add_points(geo.vertex_xyz[s.ids - 1], color=HIGHLIGHT, point_size=14,
                         render_points_as_spheres=True)
    if labels:
        ft = geo.face_table
        p.add_point_labels(ft.point, [str(i) for i in range(1, geo.n_faces + 1)], font_size=10)


def _add_mesh(p, mesh: Mesh, hl, color_by, field, show_edges, scalar_bar_title=None, clim=None):
    # colouring by geometry entity on a volume mesh: show the skin (faces), not the solid id
    skin = color_by in ("geom_id", "geom_dim") and mesh.dim == 3 and any(
        b.dim == 2 and len(b) for b in mesh.blocks)
    grid = mesh.to_pyvista(dim=2 if skin else mesh.dim)
    if field is not None:
        require_mesh(field, mesh, "show")
        name = field.name
        vals = field.values[:, 0] if field.ncomp == 1 else np.linalg.norm(field.values[:, :3], axis=1)
        if field.location.value == "node":
            arr = np.full(mesh.n_nodes, np.nan)
            on = np.isin(field.ids, mesh.node_ids)  # (reference points carry results but are no mesh nodes)
            arr[mesh.node_index(field.ids[on])] = vals[on]
            grid.point_data[name] = arr
        else:
            arr = np.full(grid.n_cells, np.nan)
            pos = np.searchsorted(np.sort(field.ids), grid.cell_data["element_id"])
            order = np.argsort(field.ids)
            pos = np.clip(pos, 0, len(order) - 1)
            hit = field.ids[order][pos] == grid.cell_data["element_id"]
            arr[hit] = vals[order][pos[hit]]
            grid.cell_data[name] = arr
        bar = {"title": scalar_bar_title or name, "vertical": True, "position_x": 0.86, "position_y": 0.1,
               "height": 0.8, "fmt": "%.4g", "title_font_size": 14, "label_font_size": 12}
        p.add_mesh(grid, scalars=name, show_edges=show_edges, cmap="turbo", clim=clim, scalar_bar_args=bar)
    elif color_by in ("geom_id", "geom_dim"):
        p.add_mesh(grid, scalars=color_by, show_edges=show_edges, cmap="tab20")
    else:
        p.add_mesh(grid, color=BASE, show_edges=show_edges)
    for s in hl:
        if s.kind == "element":
            sub = mesh.to_pyvista()
            sub = sub.extract_cells(np.flatnonzero(np.isin(sub.cell_data["element_id"], s.ids)))
            p.add_mesh(sub, color=HIGHLIGHT, show_edges=True)
        elif s.kind == "node":
            p.add_points(mesh.coords(s.ids), color=HIGHLIGHT, point_size=8,
                         render_points_as_spheres=True)


def show_midsurface(mid, *, dropped: bool = False, unpaired: bool = False, screenshot=None,
                    off_screen: bool | None = None, window_size=(1200, 900), plotter=None):
    """A ``MidsurfaceResult``: mid faces coloured by thickness (free edges dark red, junctions
    black); ``dropped=True`` adds the trimmed pieces that were not kept (overhangs, cut-offs) in
    translucent red, ``unpaired=True`` the solid's unpaired faces in translucent grey - what the
    pair editing API (``mid.rerun(pairs=...)``, ``exclude_pairs=``, ``keep_chunky=``) changes."""
    from ..core.geometry.shape import Geometry as _G
    from ..core.midsurface import _compound

    pv = _pv()
    if off_screen is None:
        off_screen = screenshot is not None
    p = plotter or pv.Plotter(off_screen=off_screen, window_size=window_size)
    geo = mid.geometry
    poly = geometry_polydata(geo)
    th = np.array([mid.thickness.get(int(f), np.nan) for f in poly.cell_data["face_id"]])
    poly.cell_data["thickness"] = th
    p.add_mesh(poly, scalars="thickness", cmap="viridis", scalar_bar_args={"title": "thickness"})
    a = geo.adjacency
    val = np.diff(a.edge_faces.ptr)
    free = (np.flatnonzero(val == 1) + 1).tolist()
    junc = (np.flatnonzero(val >= 2) + 1).tolist()
    if junc:
        p.add_mesh(edges_polydata(geo, junc), color="black", line_width=2)
    if free:
        p.add_mesh(edges_polydata(geo, free), color="#7a0019", line_width=2)
    if dropped and mid.dropped:
        dg = _G(_compound([pc for _k, pc in mid.dropped]), name="dropped", length_unit=geo.length_unit)
        p.add_mesh(geometry_polydata(dg), color=HIGHLIGHT, opacity=0.45)
    if unpaired and len(mid.unpaired):
        sp = geometry_polydata(mid.solid)
        keep = np.isin(sp.cell_data["face_id"], mid.unpaired.ids)
        if keep.any():
            p.add_mesh(sp.extract_cells(np.flatnonzero(keep)), color=BASE, opacity=0.3)
    p.add_axes()
    if screenshot is not None:
        p.screenshot(str(screenshot))
    elif not off_screen:
        p.show()
    return p
