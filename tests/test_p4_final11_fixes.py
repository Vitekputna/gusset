"""Fixes for the eleventh P4 final review (7 / 8.5 / 7 / 5.5): each test is the reviewer's case."""
import math
import subprocess
import sys
import time
import warnings

import numpy as np
import pytest

import gusset as gs
from gusset.core import ops

bd = pytest.importorskip("build123d")
C = (bd.Align.CENTER, bd.Align.CENTER, bd.Align.MIN)


def _step(tmp_path, shape, name):
    f = tmp_path / f"{name}.step"
    bd.export_step(shape, str(f))
    return f


def _quiet(fn, *a, **kw):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return fn(*a, **kw)


def _tool(profile, tip=True, top=2.0):
    """Revolved hole tool along -Z from z=0: profile (r, z) from the entry down; 118° point if tip."""
    r0 = profile[0][0]
    pts = [(0.0, top), (r0, top)] + [tuple(map(float, q)) for q in profile]
    r_end, z_end = pts[-1]
    pts.append((0.0, z_end - (r_end / math.tan(math.radians(59)) if tip else 0.0)))
    face = bd.make_face(bd.Polyline(*[(r, 0, z) for r, z in pts], close=True))
    return bd.revolve(face, bd.Axis.Z, 360)


def _place(t, origin, direction):
    """A tool built along -Z, moved to enter at ``origin`` along ``direction``."""
    d = bd.Vector(*direction).normalized()
    z = bd.Vector(0, 0, -1)
    if (d - z).length < 1e-9:
        return t.moved(bd.Location(bd.Vector(*origin)))
    if (d + z).length < 1e-9:
        return t.moved(bd.Location(bd.Vector(*origin)) * bd.Location(bd.Vector(0, 0, 0), (1, 0, 0), 180))
    ax = z.cross(d).normalized()
    ang = math.degrees(math.acos(max(-1, min(1, z.dot(d)))))
    return t.moved(bd.Location(bd.Vector(*origin)) * bd.Location(bd.Vector(0, 0, 0), (ax.X, ax.Y, ax.Z), ang))


def _vol(g):
    return g.volume(rel_tol=1e-9)


# ---- correctness: re-drilling never drills on through a far wall -----------------------------------------

def _tip_into_bore():
    b = bd.Box(80, 60, 40).moved(bd.Location((0, 0, 20)))
    b = b - _place(_tool([(6.5, 0), (6, -0.5), (6, -79.5), (6.5, -80), (6.5, -82)], tip=False), (40, 0, 15), (-1, 0, 0))
    return b - _place(_tool([(3.5, 0), (3, -0.5), (3, -21)]), (10, 0, 40), (0, 0, -1))


def _feed():
    s = bd.Cylinder(20, 80).moved(bd.Location((0, 0, 40)))
    s = s - _place(_tool([(4.5, 0), (4, -0.5), (4, -70)]), (0, 0, 80), (0, 0, -1))
    return s - _place(_tool([(3.0, 0.3), (3.0, 0), (2.5, -0.8), (2.5, -20)], tip=False), (20, 0, 40), (-1, 0, 0))


@pytest.mark.parametrize("part,probe", [(_tip_into_bore, (10, 0, 4)), (_feed, (-19.5, 0, 40))])
def test_removing_edge_breaks_never_drills_through_the_far_wall(tmp_path, part, probe):
    from OCP.BRepClass3d import BRepClass3d_SolidClassifier
    from OCP.gp import gp_Pnt
    from OCP.TopAbs import TopAbs_IN

    m = gs.Model("x")
    m.import_cad(_step(tmp_path, part(), "p"))
    ref = ops.defeature(m.geometry, m.features.chamfers().faces, method="occ")
    _quiet(m.make_mesh_ready, "4 mm")
    assert m.geometry.n_faces == ref.geometry.n_faces
    assert _vol(m.geometry) == pytest.approx(_vol(ref.geometry), rel=1e-9)
    assert BRepClass3d_SolidClassifier(m.geometry.shape, gp_Pnt(*probe), 1e-6).State() == TopAbs_IN


def test_resizing_a_bore_another_hole_ends_in_is_refused_not_drilled_through():
    m = gs.Model("x")
    m.import_cad(_tip_into_bore())
    with pytest.raises(ops.OperationError, match="runs into a bore being resized"):
        m.resize_holes(m.features.holes(diameter="12 mm"), "10 mm")


# ---- the hole chart --------------------------------------------------------------------------------------

def test_a_blind_drilling_across_a_bore_reads_as_drawn():
    b = bd.Box(60, 60, 60).moved(bd.Location((0, 0, 30)))
    b = b - _place(_tool([(3.5, 0), (3, -0.5), (3, -30)]), (0, 30, 40), (0, -1, 0))
    b = b - _place(_tool([(6, 0), (6, -70)], tip=False), (0, 15, 60), (0, 0, -1))
    m = gs.Model("x")
    m.import_cad(b)
    rows = m.features.holes(diameter=6).table(fmt="rows")
    assert rows[0]["callout"] == "Ø6 x 30 DEEP, 118° drill point, C0.5 entry (2 segments)"
    assert len(m.features.holes(diameter=6, max_depth=30)) == 2


def test_radial_holes_in_a_tube_are_one_chart_row_entered_from_outside():
    R = 50.0
    tube = bd.Cylinder(R, 60).moved(bd.Location((0, 0, 30))) - bd.Cylinder(R - 6, 60).moved(bd.Location((0, 0, 30)))
    th = _tool([(3.0, 0.5), (3.0, 0), (2.5, -0.5), (2.5, -12)], tip=False)
    ts = [_place(th, (R * math.cos(a), R * math.sin(a), 20), (-math.cos(a), -math.sin(a), 0))
          for a in (2 * math.pi * k / 25 for k in range(25))]
    m = gs.Model("t")
    m.import_cad(tube - bd.Compound(children=ts))
    rows = m.features.holes(diameter=(4, 7)).table(fmt="rows")
    assert [(r["qty"], r["callout"]) for r in rows] == [(25, "Ø5 THRU, C0.5 entry")]
    for h in m.features.holes(diameter=(4, 7)):
        assert np.hypot(*h.entry_point[:2]) == pytest.approx(R, abs=1e-6)


def test_seats_at_both_ends_spot_faces_on_bosses_and_angled_breaks():
    p = bd.Box(80, 80, 40, align=C) - bd.Cylinder(24, 100)
    p = p - bd.Pos(0, 0, 25) * bd.Cylinder(26, 15, align=C) - bd.Pos(0, 0, 0) * bd.Cylinder(26, 15, align=C)
    (h,) = gs.Model("b").import_cad(p).features.holes()
    assert h.callout == "Ø48 THRU, CBORE Ø52 x 15 DEEP both ends"
    for R in (40.0, 12.0):  # a spot face 1 deep on a round boss (on a small one it runs out of the side)
        b = bd.Cylinder(R, 60, rotation=(90, 0, 0))
        b = b - _place(_tool([(7, 0), (7, -1), (3.4, -1), (3.4, -15)]), (0, 0, R), (0, 0, -1))
        (h,) = gs.Model("s").import_cad(b).features.holes()
        assert h.callout == "Ø6.8 x 15 DEEP, 118° drill point, SPOTFACE Ø14 x 1 DEEP"
        assert np.allclose(h.entry_point, (0, 0, R))
    s = bd.Cylinder(20, 80).moved(bd.Location((0, 0, 40)))
    s = s - _place(_tool([(3.0, 0.3), (3.0, 0), (2.5, -0.8), (2.5, -10)]), (20, 0, 40), (-1, 0, 0))
    (h,) = gs.Model("e").import_cad(s).features.holes()
    assert h.callout == "Ø5 x 10 DEEP, 118° drill point, 0.5 x 32° entry"  # C means 45°


def test_an_inclined_hole_is_deep_from_where_its_axis_enters():
    b = bd.Box(80, 60, 40).moved(bd.Location((0, 0, 20)))
    d = (math.sin(math.radians(30)), 0, -math.cos(math.radians(30)))
    b = b - _place(_tool([(11.5, 8), (3, -0.5), (3, -20)], top=9), (-10, 0, 40), d)
    m = gs.Model("i")
    m.import_cad(b)
    assert [h.callout for h in m.features.holes()] == ["Ø6 x 20 DEEP, 118° drill point, C0.5 entry"]


def test_an_external_circlip_groove_is_found_and_filled():
    s = bd.Cylinder(15, 60) - bd.Pos(0, 0, 10) * (bd.Cylinder(16, 1.3) - bd.Cylinder(14.3, 1.3))
    m = gs.Model("s")
    m.import_cad(s)
    (st,) = m.features.steps("1 mm")
    assert st.callout == "groove Ø28.6 x 1.3 wide (0.7 deep)"
    r = _quiet(m.make_mesh_ready, "4 mm")
    assert "groove" in str(r) and m.geometry.n_faces == 3


# ---- automation: end faces, the replay and the script agree, moved parts, dry runs ------------------------

def test_an_end_face_picked_by_position_or_id_follows_a_longer_part(tmp_path):
    from gusset.core.select import Selection

    a = _step(tmp_path, bd.Box(40, 40, 200).moved(bd.Location((0, 0, 100))), "A")
    b = _step(tmp_path, bd.Box(40, 40, 220).moved(bd.Location((0, 0, 110))), "B")
    for how in ("face_at", "ids"):
        m = gs.Model("s")
        g = m.import_cad(a)
        sel = g.face_at((10, 0, 200))
        m.patches.add("end", sel if how == "face_at" else Selection(g, "face", np.array(sel.ids), None))
        script = m.save_script(tmp_path / f"{how}.py")
        rep = _quiet(m.replace_geometry, str(b))
        assert rep["end"]["status"] == "changed" and "outermost" in rep["end"]["notes"][0]
        assert m.geometry.face_table.centroid[int(m.patches["end"].ids[0]) - 1][2] == pytest.approx(220)
        p = subprocess.run([sys.executable, str(script), str(b)], capture_output=True, text=True)
        assert p.returncode == 0 and "outermost" in p.stderr


def _plate(d_bolt):
    p = bd.Box(120, 60, 20, align=C)
    for x in (-40, 40):
        p = p - bd.Pos(x, 0, 0) * bd.Cylinder(d_bolt / 2, 50) - bd.Pos(x, 0, 15) * bd.Cylinder(9, 10, align=C)
    return p


def test_the_replay_flags_a_seat_whose_area_changed_as_the_script_does(tmp_path):
    m = gs.Model("p")
    m.import_cad(_plate(9))
    m.patches.add("seat", m.geometry.faces.where(normal=(0, 0, 1), z=15))
    script = m.save_script(tmp_path / "prep.py")
    rev = _step(tmp_path, _plate(13), "rev")
    rep = _quiet(m.replace_geometry, str(rev))
    assert rep["seat"]["status"] == "changed" and "area" in rep["seat"]["notes"][0]
    p = subprocess.run([sys.executable, str(script), str(rev)], capture_output=True, text=True)
    assert "patch 'seat': area" in p.stderr


def test_coordinate_queries_follow_a_part_found_moved(tmp_path):
    m = gs.Model("p")
    m.import_cad(_plate(9))
    m.patches.add("seat", m.geometry.faces.where(normal=(0, 0, 1), z=15))
    n = len(m.patches["seat"])
    moved = bd.Pos(300, -50, 20) * bd.Rot(0, 0, 90) * _plate(9)
    script = m.save_script(tmp_path / "prep.py")
    rep = _quiet(m.replace_geometry, moved)
    assert rep["seat"]["status"] == "ok" and len(m.patches["seat"]) == n
    rev = _step(tmp_path, moved, "moved")
    p = subprocess.run([sys.executable, str(script), str(rev)], capture_output=True, text=True)
    assert p.returncode == 0 and "seat" not in p.stderr


def test_a_dry_run_then_the_real_run_costs_one_run():
    p = bd.Box(200, 200, 10, align=C)
    p = p - bd.Compound([bd.Pos(-80 + 20 * i, -80 + 20 * j, 0) * bd.Cylinder(2.5, 30)
                         for i in range(9) for j in range(9)])
    p = bd.chamfer([e for e in p.edges() if e.geom_type == bd.GeomType.CIRCLE], 0.4)
    m = gs.Model("p")
    m.import_cad(p)
    t = time.perf_counter()
    dry = _quiet(m.make_mesh_ready, "6 mm", dry_run=True)
    t1 = time.perf_counter() - t
    t = time.perf_counter()
    real = _quiet(m.make_mesh_ready, "6 mm")
    t2 = time.perf_counter() - t
    assert dry.report["removed"] == real.report["removed"] and t2 < max(0.5 * t1, 0.3)
