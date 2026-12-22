"""Fixes for the thirteenth P4 final review (7 / 8 / 6 / 7.5): each test is the reviewer's case."""
import math
import subprocess
import sys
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


def _rtool(profile, tip=None, top=3.0):
    pts = [(0.0, top), (profile[0][0], top)] + [(float(r), float(z)) for r, z in profile]
    r_end, z_end = pts[-1]
    pts.append((0.0, z_end - (r_end / math.tan(math.radians(tip / 2)) if tip else 0.0)))
    return bd.revolve(bd.make_face(bd.Polyline(*[(r, 0, z) for r, z in pts], close=True)), bd.Axis.Z, 360)


def _at(t, origin, direction=(0, 0, -1)):
    d = bd.Vector(*direction).normalized()
    z = bd.Vector(0, 0, -1)
    if (d - z).length < 1e-12:
        return t.moved(bd.Location(bd.Vector(*origin)))
    if (d + z).length < 1e-12:
        return t.moved(bd.Location(bd.Vector(*origin)) * bd.Location((0, 0, 0), (1, 0, 0), 180))
    ax = z.cross(d).normalized()
    ang = math.degrees(math.acos(max(-1, min(1, z.dot(d)))))
    return t.moved(bd.Location(bd.Vector(*origin)) * bd.Location((0, 0, 0), (ax.X, ax.Y, ax.Z), ang))


# ---- automation: no guessed placements, extents through moves, the same verdicts ------------------------

def _bays(n):
    """A plate with n lightening holes on a 72 pitch, centred on the datum (one more bay: longer both ways)."""
    L = 72.0 * n + 32
    p = bd.Box(L, 60, 4, align=C)
    for i in range(n):
        p = p - bd.Pos(-36.0 * (n - 1) + 72.0 * i, 0, 0) * bd.Cylinder(15, 10)
    return p


def test_a_part_grown_at_both_ends_is_not_guessed_moved_and_picks_are_not_re_pointed(tmp_path):
    m = gs.Model("f")
    m.import_cad(_step(tmp_path, _bays(4), "A"))
    m.patches.add("lh", m.features.holes(diameter="30 mm").nearest((36, 0, 2)).faces)
    script = m.save_script(tmp_path / "prep.py")
    rev = _step(tmp_path, _bays(5), "B")
    rep = _quiet(m.replace_geometry, str(rev), allow_lost=True)
    assert rep["lh"]["status"] != "ok"  # (was taken as moved by -36 and re-pointed to the hole at x=0, ok)
    ids = np.asarray(m.patches["lh"].ids, int)
    assert not len(ids) or abs(m.geometry.face_table.centroid[ids[0] - 1][0] - 36) < 1
    assert _run(script, rev).returncode == 3


def _two_pockets(d1=30.0):
    p = bd.Box(200, 80, 20, align=C)
    for x in (-50, 50):
        p = p - bd.Pos(x, 0, 4) * bd.Box(90, 70, 20, align=C)
    return p - bd.Pos(-50, 0, -1) * bd.Cylinder(d1 / 2, 10, align=C) - bd.Pos(50, 0, -1) * bd.Cylinder(15, 10, align=C)


def test_a_floor_pick_moved_then_edited_does_not_take_the_next_floor(tmp_path):
    rot = bd.Location((850, -300, 1200)) * bd.Location((0, 0, 0), (1, 0, 0), 90) * bd.Location((0, 0, 0), (0, 0, 1), 30)
    m = gs.Model("f")
    m.import_cad(_two_pockets())
    m.patches.add("floor", m.geometry.face_at((-50, 30, 4)))
    _quiet(m.replace_geometry, _two_pockets().moved(rot))
    script = m.save_script(tmp_path / "prep.py")
    rev = _step(tmp_path, _two_pockets(34).moved(rot), "C")
    rep = _quiet(m.replace_geometry, str(rev))
    assert len(m.patches["floor"]) == 1 and rep["floor"]["status"] == "changed"
    p = _run(script, rev)
    assert p.returncode == 0 and "in 2 pieces" not in p.stderr


def _csk_plate(angle):
    h = (12.4 - 6.6) / 2 / math.tan(math.radians(angle / 2))
    return bd.Box(80, 50, 12, align=C) - _at(_rtool([(6.2, 0), (3.3, -h), (3.3, -13)]), (20, 0, 12))


def test_a_countersink_angle_change_is_judged_alike(tmp_path):
    m = gs.Model("c")
    m.import_cad(_csk_plate(100))
    m.patches.add("csk", m.features.holes().nearest((20, 0, 6)).faces)
    script = m.save_script(tmp_path / "prep.py")
    rev = _step(tmp_path, _csk_plate(90), "B")
    rep = _quiet(m.replace_geometry, str(rev))
    assert rep["csk"]["status"] == "changed" and "no longer selected" in rep["csk"]["notes"][0]
    p = _run(script, rev)
    assert p.returncode == 0 and "patch 'csk'" in p.stderr and "no longer selected" in p.stderr


def _plate6(dx=0.0, d=4.1):
    p = bd.Box(120, 60, 6, align=C)
    pts = [(-40, -15), (-40, 15), (dx, -15), (0, 15), (40, -15), (40, 15)]
    hk = (8.2 - 4.1) / 2 / math.tan(math.radians(50))

    def tool(r):
        return _rtool([(4.1, 0), (r, -hk), (r, -7)])

    return p - bd.Compound(children=[_at(tool((d if i == 2 else 4.1) / 2), (x, y, 6)) for i, (x, y) in enumerate(pts)])


def test_a_keep_pick_that_moved_is_said_by_the_replay_as_by_the_script(tmp_path):
    m = gs.Model("p")
    m.import_cad(_plate6())
    _quiet(m.make_mesh_ready, "12 mm", keep=m.features.holes().nearest((0, -15, 6)))
    with pytest.warns(gs.RevisionWarning, match="operation #1: the hole it was given moved by 2"):
        rep = m.replace_geometry(_plate6(dx=2.0))
    assert rep["(operation #1)"]["status"] == "changed"


# ---- correctness / ease of use ---------------------------------------------------------------------------

def _manifold():
    L, W, H, zg = 110.0, 70.0, 55.0, 30.0
    cut = [_at(_rtool([(6.5, 0), (6, -0.5), (6, -10), (4, -10), (4, -(L - 15))], tip=118), (L / 2, 10, zg), (-1, 0, 0)),
           _at(_rtool([(4.5, 0), (4.5, -8), (3, -8), (3, -W / 2 - 15)], tip=118), (-30, -W / 2, zg), (0, 1, 0))]
    for x in (-30, 10):
        cut.append(_at(_rtool([(9, 0), (9, -1.5), (5.75, -1.5), (5.75, -14), (3, -14), (3, -(H - zg) - 2)], tip=118),
                       (x, 10, H)))
    cut.append(_at(_rtool([(7, 0), (4, -3), (4, -25)], tip=118), (-L / 2, -20, zg), (1, 0, 0)))
    a = math.radians(25)
    cut.append(_at(_rtool([(2.5, 0), (2.5, -((10 + W / 2) / math.cos(a)) - 3)], tip=118),
                   (-30, -W / 2, zg + (10 + W / 2) * math.tan(a)), (0, math.cos(a), -math.sin(a))))
    return bd.Box(L, W, H, align=C) - bd.Compound(children=cut)


def test_a_valve_manifold_prepares_without_a_crash_and_reads_its_side_port():
    m = gs.Model("m")
    m.import_cad(_manifold())
    # (no "exit" break: a drill point - one a cross bore broke into, so the port is drilled 25 deep, not through:
    # round 20, a drill point that meets another hole ends the drilling as drilled)
    assert "Ø8 x 25 DEEP, 118° drill point, CSK Ø14 x 90°" in [h.callout for h in m.features.holes()]
    _quiet(m.make_mesh_ready, "4 mm")
    m2 = gs.Model("m")
    m2.import_cad(_manifold())
    _quiet(m2.defeature, m2.features.chamfers())
    m3 = gs.Model("m")
    m3.import_cad(_manifold())
    _quiet(m3.fill_holes, m3.features.holes(diameter="5 mm"))


def test_a_knife_edge_countersink_is_flagged():
    s = bd.Box(40, 30, 2, align=C) - _at(_rtool([(5.0, 0), (2.05, -(2.95 / math.tan(math.radians(50)))), (2.05, -3)],
                                                tip=118), (0, 0, 2))
    m = gs.Model("k")
    m.import_cad(s)
    assert m.features.summary()["knife_edges"] == 1
    r = _quiet(m.make_mesh_ready, "12 mm")
    assert any("knife edge" in x for x in r.report["attention"])


def test_a_spot_face_on_an_inclined_face_is_listed_and_removed():
    w = bd.Box(80, 60, 30, align=C)
    w = w - bd.Box(200, 100, 60, align=C).moved(bd.Location((0, 0, 20)) * bd.Location((0, 0, 0), (0, 1, 0), -20))
    n = (math.sin(math.radians(20)), 0, math.cos(math.radians(20)))
    z0 = 20 + 10.0 * math.tan(math.radians(20))
    w = w - _at(_rtool([(8, 1), (8, -1), (3, -1), (3, -15)], tip=118, top=8), (10.0, 0, z0), (-n[0], 0, -n[2]))
    m = gs.Model("i")
    m.import_cad(w)
    assert [x.callout for x in m.features.spotfaces("2 mm")] == ["SPOTFACE Ø16 x 1 DEEP (on Ø6)"]
    r = _quiet(m.make_mesh_ready, "8 mm")
    assert any("SPOTFACE" in x["callout"] for x in r.report["removed"])


def test_the_report_lists_drillings_and_an_empty_patch_is_said():
    b = bd.Box(60, 60, 40, align=C)
    b = b - _at(_rtool([(4, 0), (4, -50)]), (0, 0, 40))
    b = b - _at(_rtool([(2, 0), (2, -45)], tip=118), (0, 30, 20), (0, -1, 0))
    m = gs.Model("d")
    m.import_cad(b)
    r = _quiet(m.make_mesh_ready, "20 mm")
    assert any("(2 segments)" in x["callout"] for x in r.report["removed"])
    with pytest.warns(UserWarning, match="selection is empty"):
        m.patches.add("bc", m.geometry.faces.where(type="cylinder", radius=99))


def test_a_mesh_size_on_a_patch_follows_the_patch_in_replay_and_script(tmp_path):
    # (found by the demo: the local size was written as the patch's faces picked by position - lost on a
    # revision that opened the bore up, while the replay re-meshed fine)
    def part(bore):
        return bd.Box(80, 60, 14, align=C) - bd.Cylinder(bore / 2, 40)

    m = gs.Model("b")
    m.import_cad(part(30))
    m.patches.add("bearing", m.features.holes().nearest((0, 0, 7)).faces)
    _quiet(m.mesh_geometry, "6 mm", local={m.patches["bearing"]: "3 mm"})
    script = m.save_script(tmp_path / "prep.py")
    assert "local={m.patches['bearing']: '3 mm'}" in script.read_text()
    rev = _step(tmp_path, part(32), "B")
    assert _quiet(m.replace_geometry, str(rev))["(mesh)"]["status"] == "ok"
    p = _run(script, rev)
    assert p.returncode == 0 and "LOST" not in p.stderr
