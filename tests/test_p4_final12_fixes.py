"""Fixes for the twelfth P4 final review (7 / 7.5 / 6.5 / 7): each test is the reviewer's case."""
import math
import subprocess
import sys
import time
import warnings

import numpy as np
import pytest

import gusset as gs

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


def _run(script, cad, *args):
    return subprocess.run([sys.executable, str(script), str(cad), *args], capture_output=True, text=True)


def _tool(profile, tip=True, top=2.0):
    r0 = profile[0][0]
    pts = [(0.0, top), (r0, top)] + [tuple(map(float, q)) for q in profile]
    r_end, z_end = pts[-1]
    pts.append((0.0, z_end - (r_end / math.tan(math.radians(59)) if tip else 0.0)))
    return bd.revolve(bd.make_face(bd.Polyline(*[(r, 0, z) for r, z in pts], close=True)), bd.Axis.Z, 360)


def _place(t, origin, direction):
    d = bd.Vector(*direction).normalized()
    z = bd.Vector(0, 0, -1)
    if (d - z).length < 1e-9:
        return t.moved(bd.Location(bd.Vector(*origin)))
    if (d + z).length < 1e-9:
        return t.moved(bd.Location(bd.Vector(*origin)) * bd.Location(bd.Vector(0, 0, 0), (1, 0, 0), 180))
    ax = z.cross(d).normalized()
    ang = math.degrees(math.acos(max(-1, min(1, z.dot(d)))))
    return t.moved(bd.Location(bd.Vector(*origin)) * bd.Location(bd.Vector(0, 0, 0), (ax.X, ax.Y, ax.Z), ang))


# ---- automation: picked features are checked, chained moves, crossing drills, placements -----------------

def _plate(cbore=None, t=12):
    p = bd.Box(120, 60, t, align=C)
    for x in (-40, 40):
        p = p - bd.Pos(x, 0, 0) * bd.Cylinder(5, 50)
    if cbore:
        p = p - bd.Pos(40, 0, t - cbore) * bd.Cylinder(9, 50, align=C)
    return p


@pytest.mark.parametrize("rev", ["cbore", "thick"])
def test_a_patch_on_a_picked_feature_is_checked_alike_in_replay_and_script(tmp_path, rev):
    m = gs.Model("p")
    m.import_cad(_step(tmp_path, _plate(), "A"))
    m.patches.add("bolt", m.features.holes(diameter="10 mm").nearest((40, 0, 6)).faces)
    script = m.save_script(tmp_path / "prep.py")
    f = _step(tmp_path, _plate(cbore=6) if rev == "cbore" else _plate(t=24), "B")
    rep = _quiet(m.replace_geometry, str(f))
    assert rep["bolt"]["status"] == "changed" and any("area 377 ->" in n for n in rep["bolt"]["notes"])
    p = _run(script, f)
    assert p.returncode == 0 and "patch 'bolt'" in p.stderr and "area 377 ->" in p.stderr


def _part():
    p = bd.Box(120, 80, 30, align=C)
    return p - bd.Pos(-40, -20, 0) * bd.Cylinder(5, 80) - bd.Pos(30, 15, 0) * bd.Cylinder(8, 80)


def test_coordinate_queries_hold_through_chained_moves(tmp_path):
    m = gs.Model("q")
    m.import_cad(_part())
    m.patches.add("top", m.geometry.faces.where(normal=(0, 0, 1), z=30))
    moved = bd.Pos(200, 50, -50) * bd.Rot(0, 0, 90) * _part()
    assert _quiet(m.replace_geometry, moved)["top"]["status"] == "ok"
    assert _quiet(m.replace_geometry, moved)["top"]["status"] == "ok"  # (the same part again)
    script = m.save_script(tmp_path / "prep.py")
    p = _run(script, _step(tmp_path, moved, "B"))
    assert p.returncode == 0 and "top" not in p.stderr


def _gallery(r_gallery):
    b = bd.Box(100, 60, 50).moved(bd.Location((0, 0, 25)))
    b = b - _place(_tool([(r_gallery, 0), (r_gallery, -80)]), (50, 0, 25), (-1, 0, 0))
    b = b - _place(_tool([(2.5, 0), (2.5, -60)], tip=False), (-20, 0, 55), (0, 0, -1))  # crosses it, Ø5 THRU
    return b - _place(_tool([(3, 0), (3, -45)]), (10, 30, 25), (0, -1, 0))  # crosses it, blind Ø6


def test_a_gallery_other_drills_only_cross_can_be_resized():
    m = gs.Model("g")
    m.import_cad(_gallery(5))
    m.resize_holes(m.features.holes(diameter="10 mm"), "8 mm")
    assert m.geometry.volume() == pytest.approx(_gallery(4).volume, rel=1e-6)


def test_no_placement_found_lists_the_best_ones(tmp_path):
    def housing(L=120):
        p = bd.Box(L, 80, 40, align=C) - bd.Pos(-L / 2 + 30, 0, 0) * bd.Cylinder(20, 100)
        p = p - bd.Pos(L / 2 - 20, 25, 0) * bd.Cylinder(4, 100) - bd.Pos(L / 2 - 20, -25, 0) * bd.Cylinder(4, 100)
        return p + bd.Pos(-L / 2 + 30, 0, 40) * (bd.Cylinder(28, 15, align=C) - bd.Cylinder(20, 15, align=C))

    m = gs.Model("h")
    m.import_cad(housing())
    m.patches.add("seat", m.features.holes(diameter="40 mm").nearest((-30, 0, 20)).faces)
    rev = bd.Pos(100, -40, 30) * bd.Rot(0, 0, 30) * housing(140)
    rep = _quiet(m.replace_geometry, rev, allow_lost=True)
    if rep["seat"]["status"] != "ok":  # (found, or the best placements listed to choose from)
        assert any("transform=" in n for n in rep["seat"]["notes"])


# ---- correctness: voids, crossings in cavities -----------------------------------------------------------

def test_a_plugged_gallery_whose_ports_are_filled_is_not_left_as_a_sealed_void():
    b = bd.Box(120, 60, 50).moved(bd.Location((0, 0, 25)))
    plug = bd.Box(12, 20, 20).moved(bd.Location((54, 0, 25)))
    b = b - (_place(_tool([(5, 0), (5, -100)]), (60, 0, 25), (-1, 0, 0)) - plug)
    for x in (-20, 30):
        b = b - _place(_tool([(3.5, 0), (3, -0.5), (3, -25)], tip=False), (x, 0, 50), (0, 0, -1))
    m = gs.Model("pl")
    m.import_cad(b)
    r = _quiet(m.make_mesh_ready, "24 mm")
    assert any("sealed void" in x["callout"] for x in r.report["removed"])
    assert m.geometry.volume(rel_tol=1e-9) == pytest.approx(120 * 60 * 50, rel=1e-9)


def test_a_cavity_milled_into_a_gallery_takes_its_floor_pieces_and_fills():
    b = bd.Box(100, 60, 70).moved(bd.Location((0, 0, 35)))
    b = b - _place(_tool([(5, 0), (5, -80)]), (50, 0, 35), (-1, 0, 0))
    ref = b
    b = b - _place(_tool([(10, 0), (10, -10), (6, -10), (6, -33)], tip=False), (0, 0, 70), (0, 0, -1))
    m = gs.Model("c")
    m.import_cad(b)
    m.fill_holes(m.features.holes_at([(0, 0, 70)]))
    assert m.geometry.volume(rel_tol=1e-9) == pytest.approx(ref.volume, rel=1e-9)
    assert m.geometry.n_faces == len(ref.faces())


# ---- the hole chart --------------------------------------------------------------------------------------

@pytest.mark.parametrize("ang", [10, 30])
def test_an_inclined_counterbored_hole_is_measured_from_where_its_axis_enters(ang):
    b = bd.Box(80, 60, 40).moved(bd.Location((0, 0, 20)))
    d = (math.sin(math.radians(ang)), 0, -math.cos(math.radians(ang)))
    b = b - _place(_tool([(5, 12), (5, -3), (3, -3), (3, -20)], top=13), (-10, 0, 40), d)
    (h,) = gs.Model("i").import_cad(b).features.holes()
    assert h.callout == "Ø6 x 20 DEEP, 118° drill point, CBORE Ø10 x 3 DEEP"


def test_c1_on_a_small_hole_is_an_edge_break_not_a_countersink():
    p = bd.Box(60, 30, 10, align=C) - bd.Pos(-15, 0, 0) * bd.Cylinder(3, 30) - bd.Pos(15, 0, 0) * bd.Cylinder(4, 30)
    p = bd.chamfer([e for e in p.edges() if e.geom_type == bd.GeomType.CIRCLE and abs(e.center().Z - 10) < 1e-6], 1.0)
    m = gs.Model("c")
    m.import_cad(p)
    assert sorted(h.callout for h in m.features.holes()) == ["Ø6 THRU, C1 entry", "Ø8 THRU, C1 entry"]
    assert len(m.features.mesh_blockers("4 mm")["chamfers"]) == 2


def test_a_spot_face_that_breaks_into_a_neighbouring_counterbore_stays_in_the_callout():
    b = bd.Box(120, 90, 70).moved(bd.Location((0, 0, 35)))
    port = _tool([(15, 0), (15, -0.5), (8, -0.5), (8, -2.5), (6, -2.5), (6, -16.5), (3.5, -16.5), (3.5, -40)],
                 tip=False)
    b = b - _place(port, (-30, 20, 70), (0, 0, -1))
    b = b - _place(_tool([(7.5, 0), (7.5, -9), (4.5, -9), (4.5, -71)], tip=False), (-48, 33, 70), (0, 0, -1))
    m = gs.Model("m")
    m.import_cad(b)
    (h,) = [h for h in m.features.holes() if abs(h.entry_point[0] + 30) < 1]
    assert h.callout == ("Ø7 x 40 DEEP, flat bottom, SPOTFACE Ø30 x 0.5 DEEP, CBORE Ø16 x 2.5 DEEP, "
                         "CBORE Ø12 x 16.5 DEEP")
    assert np.allclose(h.entry_point, (-30, 20, 70))


def test_small_callouts_keyway_grooved_counterbore_and_drillings():
    s = bd.Cylinder(20, 120).moved(bd.Location((0, 0, 60)))
    kw = bd.Pos(0, 25, 60) * bd.Box(12, 20, 38, align=(bd.Align.CENTER,) * 3)
    for z in (79, 41):
        kw = kw + bd.Pos(0, 25, z) * bd.Cylinder(6, 20, rotation=(90, 0, 0))
    assert [x.callout for x in gs.Model("s").import_cad(s - kw).features.slots()] == ["slot 12 x 50 x 5 DEEP"]
    b = bd.Box(60, 60, 50).moved(bd.Location((0, 0, 25)))
    b = b - _place(_tool([(10, 0), (10, -10), (8, -10), (8, -14), (9, -14), (9, -16), (8, -16), (8, -20), (6, -20),
                          (6, -51)], tip=False), (0, 0, 50), (0, 0, -1))
    assert [h.callout for h in gs.Model("v").import_cad(b).features.holes()] == [
        "Ø12 THRU, CBORE Ø20 x 10 DEEP, CBORE Ø16 x 20 DEEP, groove Ø18 x 2 wide"]
    b = bd.Box(60, 60, 40).moved(bd.Location((0, 0, 20)))
    b = b - _place(_tool([(6, 0), (6, -50)], tip=False), (0, 0, 40), (0, 0, -1))
    b = b - _place(_tool([(3, 0), (3, -45)]), (0, 30, 20), (0, -1, 0))
    m = gs.Model("d")
    m.import_cad(b)
    (dr,) = [x for x in m.features.holes().drillings if len(x) == 2]
    m.fill_holes(dr)
    assert [h.diameter for h in m.features.holes()] == [12.0]


# ---- scalability -----------------------------------------------------------------------------------------

def _plate_of(n):
    Lx, Ly = n * 12 + 20, n * 6 + 20
    p = bd.Box(Lx, Ly, 10).moved(bd.Location((0, 0, 5)))
    t = _tool([(2.5, 0), (2, -0.5), (2, -11)], tip=False)
    return p - bd.Compound(children=[_place(t, (-Lx / 2 + 16 + 12 * i, -Ly / 2 + 16 + 12 * j, 10), (0, 0, -1))
                                     for i in range(n) for j in range(n // 2)])


@pytest.mark.slow
def test_hole_recognition_grows_linearly():
    ts = {}
    for n in (20, 40):
        m = gs.Model("p")
        m.import_cad(_plate_of(n))
        assert m.geometry.face_table is not None and m.geometry.adjacency is not None
        t = time.perf_counter()
        assert len(m.features.holes()) == n * n // 2
        ts[n] = time.perf_counter() - t
    assert ts[40] < 6 * ts[20] + 0.5  # 4x the holes (was 8x the time: the run-out search was quadratic)


def test_defeature_of_hole_chamfers_re_drills():
    p = bd.Box(130, 70, 10).moved(bd.Location((0, 0, 5)))
    t = _tool([(2.5, 0), (2, -0.5), (2, -11)], tip=False)
    p = p - bd.Compound(children=[_place(t, (-54 + 12 * i, -24 + 12 * j, 10), (0, 0, -1))
                                 for i in range(10) for j in range(5)])
    m = gs.Model("p")
    m.import_cad(p)
    t0 = time.perf_counter()
    r = m.defeature(m.features.chamfers())
    assert r.report["method"].startswith("topological (re-drilled)") and time.perf_counter() - t0 < 5
