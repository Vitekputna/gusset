"""Reference-model library: generated parts (own geometry, safe for a public repo).

Every part is built with build123d, written to STEP once and cached under
``$GUSSET_CACHE`` (default ``~/.cache/gusset/refmodels``). ``meta`` holds facts a test can
check without trusting gusset (face counts by type, hole counts, volumes, NAFEMS targets).

>>> rm = get("bracket")                       # doctest: +SKIP
>>> model.import_cad(rm.path)                 # doctest: +SKIP
"""

from __future__ import annotations

import hashlib
import inspect
import json
import math
import os
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

GEN_VERSION = 2  # bump to invalidate every cached part


@dataclass
class RefModel:
    name: str
    path: Path
    description: str
    meta: dict = field(default_factory=dict)

    @property
    def brep_path(self) -> Path:
        """Same part as OCC BREP (loads ~100x faster than STEP for big parts)."""
        p = self.path.with_suffix(".brep")
        if not p.exists():
            from ..core.geometry.shape import Geometry

            Geometry.from_step(self.path).write_brep(p)
        return p


_REGISTRY: dict[str, tuple[Callable, str]] = {}


def _cache_dir() -> Path:
    d = Path(os.environ.get("GUSSET_CACHE", Path.home() / ".cache" / "gusset")) / "refmodels"
    d.mkdir(parents=True, exist_ok=True)
    return d


_DEPS: dict[str, tuple] = {}


def refmodel(description: str, deps: tuple = ()):
    """Register a part builder. ``deps``: helper functions / data the part is built from - their
    source (or value) is part of the cache key, so editing them rebuilds the part."""
    def deco(fn):
        _REGISTRY[fn.__name__] = (fn, description)
        _DEPS[fn.__name__] = deps
        return fn
    return deco


def _dep_source(d) -> str:
    if callable(d):
        return inspect.getsource(d)
    return json.dumps(d, sort_keys=True, default=str)


def names() -> list[str]:
    return sorted(_REGISTRY)


def get(name: str, **params) -> RefModel:
    """Build (or load from cache) a reference part. ``params`` override the part's defaults."""
    if name not in _REGISTRY:
        raise KeyError(f"unknown reference model {name!r}; available: {names()}")
    fn, desc = _REGISTRY[name]
    key_src = json.dumps({"v": GEN_VERSION, "src": inspect.getsource(fn), "p": params,
                          "deps": [_dep_source(d) for d in _DEPS.get(name, ())]}, sort_keys=True, default=str)
    key = hashlib.sha1(key_src.encode()).hexdigest()[:10]
    stem = name + ("" if not params else "-" + "-".join(f"{k}{v}" for k, v in sorted(params.items())))
    path = _cache_dir() / f"{stem}-{key}.step"
    meta_path = path.with_suffix(".json")
    if path.exists() and meta_path.exists():
        return RefModel(name, path, desc, json.loads(meta_path.read_text()))
    shape, meta = fn(**params)
    from build123d import export_brep, export_step

    export_step(shape, str(path))
    export_brep(shape, str(path.with_suffix(".brep")))
    meta_path.write_text(json.dumps(meta, indent=1))
    return RefModel(name, path, desc, meta)


# ======================================================================================
# Parts. Each returns (build123d shape, meta). Units: millimetres.
# ======================================================================================

@refmodel("L-bracket with bend fillet, 4 base holes, 1 upright hole (revision A/B)")
def bracket(rev: str = "A"):
    import build123d as bd

    MIN = (bd.Align.MIN, bd.Align.MIN, bd.Align.MIN)
    t = 6.0
    base = bd.Box(80, 50, t, align=MIN)
    up = bd.Box(t, 50, 46, align=MIN)
    part = base + up
    r_bend = 5.0 if rev == "A" else 6.0
    bend = [e for e in part.edges().filter_by(bd.Axis.Y)
            if abs(e.center().X - t) < 1e-6 and abs(e.center().Z - t) < 1e-6]
    part = bd.fillet(bend, radius=r_bend)
    holes = [(25, 12), (25, 38), (65, 12), (65, 38)] if rev == "A" else \
            [(28, 12), (28, 38), (68, 12), (68, 38)]
    CMIN = (bd.Align.CENTER, bd.Align.CENTER, bd.Align.MIN)
    for x, y in holes:
        part -= bd.Pos(x, y, 0) * bd.Cylinder(3.3, t, align=CMIN)
    up_holes = [(25, 30)] if rev == "A" else [(15, 30), (35, 30)]
    for y, z in up_holes:
        part -= bd.Pos(0, y, z) * bd.Rot(0, 90, 0) * bd.Cylinder(5, t, align=CMIN)
    meta = {"rev": rev, "base_holes": len(holes), "base_hole_diameter": 6.6,
            "upright_holes": len(up_holes), "upright_hole_diameter": 10.0,
            "bend_radius": r_bend, "thickness": t, "volume": part.volume}
    return part, meta


@refmodel("Plate 120x80x5 with 6 identical d8 holes, 2 d12 holes, one counterbored")
def plate_with_holes():
    import build123d as bd

    C = (bd.Align.CENTER, bd.Align.CENTER, bd.Align.MIN)
    part = bd.Box(120, 80, 5, align=C)
    small = [(x, y) for x in (-30, 0, 30) for y in (-20, 20)]
    for x, y in small:
        part -= bd.Pos(x, y, 0) * bd.Cylinder(4, 5, align=C)
    for x in (-50, 50):
        part -= bd.Pos(x, 0, 0) * bd.Cylinder(6, 5, align=C)
    part -= bd.Pos(50, 0, 3) * bd.Cylinder(9, 2, align=C)  # counterbore on the +x d12 hole
    meta = {"small_holes": len(small), "small_hole_radius": 4.0, "large_holes": 2,
            "large_hole_radius": 6.0, "counterbores": 1, "volume": part.volume,
            "top_z": 5.0, "bottom_z": 0.0}
    return part, meta


def _revolved_profile(points, fillets, plane_rot=True):
    import build123d as bd

    face = bd.Plane.XZ * bd.Polygon(*points, align=None)
    for (x, z), r in fillets:
        v = [v for v in face.vertices() if abs(v.X - x) < 1e-6 and abs(v.Z - z) < 1e-6]
        face = bd.fillet(v, radius=r)
    return bd.revolve(face, bd.Axis.Z, 360)


@refmodel("Convergent-divergent nozzle wall with tangent inner contour and bolted inlet flange (rev A/B)")
def flanged_nozzle(rev: str = "A"):
    import build123d as bd

    throat_r = 25.0 if rev == "A" else 22.0  # rev B: tighter throat fillet
    n_bolts = 6 if rev == "A" else 8  # rev B: more bolts
    inner = _revolved_profile([(0, 0), (30, 0), (30, 20), (12, 65), (40, 150), (0, 150)],
                              [((30, 20), 10.0), ((12, 65), throat_r)])
    outer = _revolved_profile([(0, 0), (34, 0), (34, 20), (16, 65), (44, 150), (0, 150)],
                              [((34, 20), 14.0), ((16, 65), throat_r + 4)])
    C = (bd.Align.CENTER, bd.Align.CENTER, bd.Align.MIN)
    flange = bd.Cylinder(70, 10, align=C) - bd.Cylinder(30, 10, align=C)
    part = (outer + flange) - inner
    for k in range(n_bolts):
        a = 2 * math.pi * (k + 0.5) / n_bolts
        part -= bd.Pos(55 * math.cos(a), 55 * math.sin(a), 0) * bd.Cylinder(4, 10, align=C)
    meta = {"rev": rev, "bolt_holes": n_bolts, "bolt_hole_radius": 4.0, "inlet_radius": 30.0,
            "outlet_z": 150.0, "inner_wall_faces_min": 5, "volume": part.volume}
    return part, meta


@refmodel("Thin plate 200x100x2 with three longitudinal ribs (midsurface candidate, rev A/B)")
def stiffened_panel(rev: str = "A"):
    import build123d as bd

    C = (bd.Align.CENTER, bd.Align.CENTER, bd.Align.MIN)
    rib_y = (-30, 0, 30) if rev == "A" else (-35, 0, 35)  # rev B: outer ribs moved
    rib_h = 15.0 if rev == "A" else 18.0  # rev B: taller ribs
    part = bd.Box(200, 100, 2, align=C)
    for y in rib_y:
        part += bd.Pos(0, y, 2) * bd.Box(200, 2, rib_h, align=C)
    meta = {"rev": rev, "plate_thickness": 2.0, "rib_thickness": 2.0, "rib_height": rib_h,
            "ribs": len(rib_y), "volume": part.volume}
    return part, meta


@refmodel("Square plate with an n x n grid of countersunk holes (performance part, ~2n^2 faces)")
def perforated_plate(n: int = 50):
    import build123d as bd

    pitch = 6.0
    L = n * pitch
    C = (bd.Align.CENTER, bd.Align.CENTER, bd.Align.MIN)
    plate = bd.Box(L, L, 3, align=C)
    profile = bd.Plane.XZ * bd.Polygon((0, 0), (1.5, 0), (1.5, 2.0), (2.5, 3.0), (0, 3.0), align=None)
    tool = bd.revolve(profile, bd.Axis.Z, 360)
    xs = [(-L / 2 + pitch / 2 + i * pitch) for i in range(n)]
    tools = [bd.Pos(x, y, 0) * tool for x in xs for y in xs]
    part = plate - bd.Compound(tools)
    meta = {"holes": n * n, "pitch": pitch, "volume": part.volume}
    return part, meta


def _hole_tool(r, depth, *, tip_angle=None, cb=None, csk=None, chamfer=None):
    """Revolved hole tool along -Z from z=0: bore r x depth, optional drill point (included angle),
    counterbore (radius, depth), countersink (radius, included angle) or entry chamfer (width)."""
    import build123d as bd

    e = 1.0  # tool sticks out above the entry surface for a clean cut
    if cb is not None:
        r_entry, pts = cb[0], [(cb[0], 0.0), (cb[0], -cb[1]), (r, -cb[1])]
    elif csk is not None:
        h = (csk[0] - r) / np.tan(np.radians(csk[1] / 2))
        r_entry, pts = csk[0], [(csk[0], 0.0), (r, -h)]
    elif chamfer is not None:
        r_entry, pts = r + chamfer, [(r + chamfer, 0.0), (r, -chamfer)]
    else:
        r_entry, pts = r, [(r, 0.0)]
    pts = [(0.0, e), (r_entry, e)] + pts + [(r, -depth)]
    if tip_angle is not None:
        pts += [(0.0, -depth - r / np.tan(np.radians(tip_angle / 2)))]
    else:
        pts += [(0.0, -depth)]
    prof = bd.Plane.XZ * bd.Polygon(*pts, align=None)
    return bd.revolve(prof, bd.Axis.Z, 360)


@refmodel("Machined bracket: counterbored, drilled blind (118 deg tip), countersunk, chamfered holes; "
          "fillets, rounds, chamfers, a slot, a boss and a 0.05 mm sliver step (feature-recognition truth)")
def machined_bracket():
    import build123d as bd

    C = (bd.Align.CENTER, bd.Align.CENTER, bd.Align.MIN)
    base = bd.Box(120, 80, 10, align=C)
    wall = bd.Pos(0, 30, 10) * bd.Box(120, 10, 50, align=C)
    part = base + wall
    part = bd.fillet([e for e in part.edges().filter_by(bd.Axis.X)
                      if abs(e.center().Z - 10) < 1e-6 and abs(e.center().Y - 25) < 1e-6], 5)
    part = bd.fillet([e for e in part.edges().filter_by(bd.Axis.Z)
                      if abs(abs(e.center().X) - 60) < 1e-6 and abs(e.center().Y + 40) < 1e-6], 3)
    part = bd.chamfer([e for e in part.edges().filter_by(bd.Axis.X) if abs(e.center().Z - 60) < 1e-6], 1.0)
    boss = bd.Pos(0, -10, 10) * bd.Cylinder(8, 6, align=C)  # convex cylinder: not a hole
    part = part + boss
    # a 0.05 mm step on the base top (CAD artefact -> sliver face)
    part = part + bd.Pos(-15, 5, 10) * bd.Box(12, 8, 0.05, align=C)
    tools = []
    for x, y in ((-45, -25), (45, -25), (-45, 5), (45, 5)):  # M8 counterbored
        tools.append(bd.Pos(x, y, 10) * _hole_tool(4.5, 10.5, cb=(7.5, 5.0)))
    for x in (-15, 15):  # M8 tapping holes: drilled 6.8, 15 deep (through the boss? no: beside it)
        tools.append(bd.Pos(x, -28, 10) * _hole_tool(3.4, 6.0, tip_angle=118.0))
    tools.append(bd.Pos(0, -10, 16) * _hole_tool(4.0, 7.0, chamfer=0.5))  # boss bore, blind, flat
    wall_tool = _hole_tool(6.0, 11.0, csk=(9.0, 90.0))  # countersunk through hole in the wall
    tools.append(bd.Pos(-30, 35, 40) * (bd.Rot(-90, 0, 0) * wall_tool))
    part = part - bd.Compound(tools)
    slot2d = bd.Plane.XZ.offset(-35) * bd.Pos(30, 40) * bd.SlotCenterToCenter(20, 8)
    part = part - bd.extrude(slot2d, 11, both=False)
    meta = {"holes": 8, "through": 5, "blind": 3, "counterbored": 4, "countersunk": 1, "drill_points": 2,
            "fillets": {"concave": [5.0], "convex": [3.0, 3.0]}, "chamfers": 2, "hole_chamfers": 1,
            "slot": True, "boss": True, "sliver_height": 0.05, "volume": part.volume}
    return part, meta


def _quarter_ellipse_ring(a_in, b_in, a_out, b_out):
    import build123d as bd

    outer = bd.Ellipse(a_out, b_out)
    inner = bd.Ellipse(a_in, b_in)
    quad = bd.Rectangle(a_out * 1.5, b_out * 1.5, align=(bd.Align.MIN, bd.Align.MIN))
    return (outer - inner) & quad


@refmodel("NAFEMS LE1 elliptic membrane (quarter, face; thickness 0.1 m for shells)")
def nafems_le1():
    face = _quarter_ellipse_ring(2000, 1000, 3250, 2750)
    meta = {"units": "mm", "thickness": 100.0, "E": 210e3, "nu": 0.3,
            "load": "outer edge normal pressure 10 MPa (tension)",
            "target": {"point_D": [2000, 0, 0], "sigma_yy": 92.7, "unit": "MPa"}}
    return face, meta


@refmodel("NAFEMS LE10 thick elliptic plate (quarter, solid, 600 mm thick)")
def nafems_le10():
    import build123d as bd

    face = _quarter_ellipse_ring(2000, 1000, 3250, 2750)
    part = bd.Pos(0, 0, -300) * bd.extrude(face, 600)
    meta = {"units": "mm", "E": 210e3, "nu": 0.3, "load": "1 MPa pressure on upper face (z=+300)",
            "supports": "x=0 face: ux=0; y=0 face: uy=0; outer curved face mid-plane line: ux=uy=0; "
                        "outer curved face: uz=0 on mid-plane",
            "target": {"point_D": [2000, 0, 300], "sigma_yy": -5.38, "unit": "MPa"},
            "volume": part.volume}
    return part, meta


@refmodel("NAFEMS FV52-type thick square plate 10 m x 10 m x 1 m (free-vibration benchmark)")
def nafems_fv52():
    import build123d as bd

    part = bd.Box(10000, 10000, 1000, align=(bd.Align.CENTER, bd.Align.CENTER, bd.Align.CENTER))
    meta = {"units": "mm", "E": 200e3, "nu": 0.3, "rho": 8000e-12,
            "note": "boundary conditions and reference frequencies to be confirmed against the "
                    "NAFEMS publication before use as a gate", "volume": part.volume}
    return part, meta


# ======================================================================================
# Real-CAD topology: parts built the way sketch-based CAD (Onshape, SolidWorks, FreeCAD) writes
# them to STEP. A rounded rectangle there is extruded from one sketch, so every corner cylinder of a
# body sits in the same frame (x direction = +X) and three of the four quadrants have u0 = pi/2, pi,
# 3pi/2. build123d's fillet gives each cylinder its own frame starting at u = 0, which hid B1/B5 in
# the midsurface (2026-12-10). Corners here are full cylinders unioned/cut with boxes, so each kept
# quarter keeps the full cylinder's parametrisation.
# ======================================================================================

def _rounded_block(L, W, H, R, z0=0.0):
    """L x W x H block (centred in x/y, from z0) with vertical R corners built from full cylinders
    in one frame (the corner faces keep u0 = 0, pi/2, pi, 3pi/2 by quadrant)."""
    import build123d as bd

    C = (bd.Align.CENTER, bd.Align.CENTER, bd.Align.MIN)
    blk = bd.Pos(0, 0, z0) * bd.Box(L - 2 * R, W, H, align=C) + bd.Pos(0, 0, z0) * bd.Box(L, W - 2 * R, H, align=C)
    for sx in (-1, 1):
        for sy in (-1, 1):
            blk = blk + bd.Pos(sx * (0.5 * L - R), sy * (0.5 * W - R), z0) * bd.Cylinder(R, H, align=C)
    return blk


ENCLOSURE = {"L": 124.0, "W": 82.0, "H": 40.0, "t": 3.0, "R": 7.0, "r_top": 3.0, "z_lid": -1.0,
             "t_base": 5.0, "lip": 1.0, "ear": (16.0, 24.0), "ear_hole": 2.5,
             "boss": {"r": 6.0, "h": 6.0, "cb_r": 3.25, "cb_depth": 5.0, "bore_r": 1.6, "inset": 5.5},
             "cutout": (30.0, 12.0),
             "standoffs": [(-40.0, -22.0), (40.0, -22.0), (-40.0, 22.0), (40.0, 22.0), (0.0, 0.0)],
             "standoff": {"r": 4.0, "h": 3.0, "hole_r": 2.0, "hole_depth": 7.0}}


def _enclosure_lid(bosses: bool = True, round_top: bool = True, cutouts: bool = True):
    import build123d as bd

    P = ENCLOSURE
    L, W, H, t, R, z0 = P["L"], P["W"], P["H"], P["t"], P["R"], P["z_lid"]
    C = (bd.Align.CENTER, bd.Align.CENTER, bd.Align.MIN)
    lid = _rounded_block(L, W, H, R, z0) - _rounded_block(L - 2 * t, W - 2 * t, H - t, R - t, z0)
    if round_top:  # R3 round on the outer top edge (cylinders along the sides, tori at the corners)
        top = [e for e in lid.edges() if abs(e.center().Z - (z0 + H)) < 1e-6
               and (abs(abs(e.center().X) - 0.5 * L) < 1.0 or abs(abs(e.center().Y) - 0.5 * W) < 1.0
                    or e.geom_type == bd.GeomType.CIRCLE)]
        lid = bd.fillet(top, P["r_top"])
    if cutouts:  # connector cutouts at the bottom of both end walls
        cw, ch = P["cutout"]
        for sx in (-1, 1):
            lid = lid - bd.Pos(sx * 0.5 * L, 0, z0) * bd.Box(4 * t, cw, ch, align=C)
    if bosses:
        b = P["boss"]
        cx, cy = 0.5 * (L - 2 * t) - b["inset"], 0.5 * (W - 2 * t) - b["inset"]
        ztop = z0 + H
        for sx in (-1, 1):
            for sy in (-1, 1):
                x, y = sx * cx, sy * cy
                lid = lid + bd.Pos(x, y, ztop - t - b["h"]) * bd.Cylinder(b["r"], b["h"], align=C)
                lid = lid - bd.Pos(x, y, ztop - b["cb_depth"]) * bd.Cylinder(b["cb_r"], b["cb_depth"], align=C)
                lid = lid - bd.Pos(x, y, ztop - t - b["h"]) * bd.Cylinder(b["bore_r"], b["h"] + t, align=C)
    return lid


def _enclosure_base(ears: bool = True, lip: bool = True, standoffs: bool = True):
    import build123d as bd

    P = ENCLOSURE
    L, W, t, R, z0, tb = P["L"], P["W"], P["t"], P["R"], P["z_lid"], P["t_base"]
    C = (bd.Align.CENTER, bd.Align.CENTER, bd.Align.MIN)
    base = _rounded_block(L, W, tb, R, z0 - tb)
    if ears:  # mounting ears on both short sides, one hole each
        el, ew = P["ear"]
        for sx in (-1, 1):
            ear = bd.Pos(sx * (0.5 * L + 0.5 * el - R), 0, z0 - tb) * bd.Box(el + R, ew, tb, align=C)
            ear = ear - bd.Pos(sx * (0.5 * L + 0.5 * el), 0, z0 - tb) * bd.Cylinder(P["ear_hole"], tb, align=C)
            base = base + ear
    if lip:  # locating lip inside the lid walls: 1 mm over the cavity outline (6 mm plate there)
        base = base + _rounded_block(L - 2 * t, W - 2 * t, P["lip"], R - t, z0)
    if standoffs:
        s = P["standoff"]
        ztop = z0 + (P["lip"] if lip else 0.0)
        for x, y in P["standoffs"]:
            base = base + bd.Pos(x, y, ztop) * bd.Cylinder(s["r"], s["h"], align=C)
            base = base - bd.Pos(x, y, z0 - tb) * bd.Cylinder(s["hole_r"], s["hole_depth"], align=C)
    return base


def _enclosure_meta(lid, base) -> dict:
    P = ENCLOSURE
    return {"params": {k: v for k, v in P.items()}, "lid_volume": lid.volume if lid is not None else None,
            "base_volume": base.volume if base is not None else None,
            "lid_mid_top_z": P["z_lid"] + P["H"] - 0.5 * P["t"],
            "base_mid_z": P["z_lid"] - 0.5 * P["t_base"],
            "lip_mid_z": P["z_lid"] + 0.5 * (P["lip"] - P["t_base"])}


@refmodel("Electronics enclosure lid (Onshape-like topology): 3 mm walls/top, R7/R4 corners, R3 top round, "
          "end-wall cutouts, 4 counterbored corner bosses", deps=(_rounded_block, _enclosure_lid, ENCLOSURE))
def enclosure_lid(bosses: bool = True, round_top: bool = True, cutouts: bool = True):
    lid = _enclosure_lid(bosses, round_top, cutouts)
    return lid, _enclosure_meta(lid, None)


@refmodel("Electronics enclosure base (Onshape-like topology): 5 mm plate with ears, 1 mm locating lip, "
          "5 standoffs with blind holes from below", deps=(_rounded_block, _enclosure_base, ENCLOSURE))
def enclosure_base(ears: bool = True, lip: bool = True, standoffs: bool = True):
    base = _enclosure_base(ears, lip, standoffs)
    return base, _enclosure_meta(None, base)


@refmodel("Electronics enclosure, lid standing on its base (two touching bodies, 2026-12-10 bug report part)",
          deps=(_rounded_block, _enclosure_lid, _enclosure_base, ENCLOSURE))
def enclosure(bosses: bool = True):
    import build123d as bd

    lid, base = _enclosure_lid(bosses), _enclosure_base()
    return bd.Compound([lid, base]), _enclosure_meta(lid, base)


# ---- midsurface benchmark parts (2026-12-10 development list, improvement 10) --------------------

@refmodel("Molded box with draft: 3 mm walls and top, rounded corners as drafted cones (taper extrusion), "
          "open bottom")
def drafted_box(draft_deg: float = 1.0, L: float = 124.0, W: float = 82.0, H: float = 40.0, t: float = 3.0,
                R: float = 7.0):
    import build123d as bd

    def body(l_, w_, h_, r_):
        return bd.extrude(bd.Plane.XY * (bd.Sketch() + bd.RectangleRounded(l_, w_, r_)), amount=h_, taper=draft_deg)

    part = body(L, W, H, R) - body(L - 2 * t, W - 2 * t, H - t, R - t)
    import math

    return part, {"t_wall": t * math.cos(math.radians(draft_deg)), "t_top": t, "draft_deg": draft_deg}


@refmodel("Ribbed housing: open box with Boolean-built R6/R3 corners and two 2 mm ribs under the top, "
          "joined to the long walls", deps=(_rounded_block,))
def ribbed_housing(L: float = 120.0, W: float = 70.0, H: float = 35.0, t: float = 3.0, R: float = 6.0,
                   t_rib: float = 2.0, rib_depth: float = 15.0):
    import build123d as bd

    C = (bd.Align.CENTER, bd.Align.CENTER, bd.Align.MIN)
    part = _rounded_block(L, W, H, R) - _rounded_block(L - 2 * t, W - 2 * t, H - t, R - t)
    for x in (-L / 6, L / 6):
        part = part + bd.Pos(x, 0, H - t - rib_depth) * bd.Box(t_rib, W - t, rib_depth + 0.5 * t, align=C)
    return part, {"t": t, "t_rib": t_rib, "ribs": 2}


@refmodel("Stepped plate: 4 mm plate with a 2 mm pad over half its length on one side (6 mm there)")
def stepped_plate(L: float = 200.0, W: float = 50.0, t: float = 4.0, pad: float = 2.0):
    import build123d as bd

    MIN = (bd.Align.MIN, bd.Align.CENTER, bd.Align.MIN)
    part = bd.Box(L / 2, W, t, align=MIN) + bd.Pos(L / 2, 0, 0) * bd.Box(L / 2, W, t + pad, align=MIN)
    return part, {"t": t, "t_pad": t + pad, "offset": 0.5 * pad}


@refmodel("Pipe elbow: quarter-torus elbow (2 mm wall) between a straight tube and a 4 mm flange")
def pipe_elbow(R: float = 50.0, ro: float = 20.0, ri: float = 18.0, flange_t: float = 4.0):
    import build123d as bd

    C = (bd.Align.CENTER, bd.Align.CENTER, bd.Align.MIN)
    path = bd.Edge.make_circle(R, bd.Plane.XZ, start_angle=0, end_angle=90)
    pl = bd.Plane(origin=(R, 0, 0), z_dir=(0, 0, 1))
    ring = bd.Face(bd.Wire.make_circle(ro, pl)) - bd.Face(bd.Wire.make_circle(ri, pl))
    elbow = bd.sweep(ring, path=bd.Wire([path]))
    tube = bd.Pos(R, 0, 0) * bd.Rot(180, 0, 0) * (bd.Cylinder(ro, 40, align=C) - bd.Cylinder(ri, 40, align=C))
    flange = bd.Pos(0, 0, R) * bd.Rot(0, 90, 0) * (bd.Box(4 * ro, 4 * ro, flange_t, align=C)
                                                    - bd.Cylinder(ri, flange_t, align=C))
    return elbow + tube + flange, {"t": ro - ri, "t_flange": flange_t}
