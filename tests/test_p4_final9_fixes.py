"""Fixes for the ninth P4 final review (8 / 6.5 / 6 / 8): each test is the reviewer's case."""
import subprocess
import sys
import time
import warnings

import numpy as np
import pytest

import gusset as gs
from gusset.core import ops
from gusset.core.select import Selection

bd = pytest.importorskip("build123d")
C = (bd.Align.CENTER, bd.Align.CENTER, bd.Align.MIN)


def _step(tmp_path, shape, name):
    f = tmp_path / f"{name}.step"
    bd.export_step(shape, str(f))
    return f


# ---- automation: positional patches, patches that stay lost, picks that would latch on bigger faces ----

def _boss(h=10.0, boss=True):
    p = bd.Box(100, 60, 10, align=C) - bd.Pos(-35, 0, 0) * bd.Cylinder(4.5, 40)
    return p + bd.Pos(30, 0, 10) * bd.Box(20, 20, h, align=C) if boss else p


def test_a_face_at_patch_that_empties_is_lost_in_the_script_too(tmp_path):
    m = gs.Model("b")
    m.import_cad(_boss())
    m.patches.add("load", m.geometry.face_at((30, 0, 20)))
    script = tmp_path / "prep.py"
    m.save_script(script)
    f = _step(tmp_path, _boss(boss=False), "no_boss")
    p = subprocess.run([sys.executable, str(script), str(f)], capture_output=True, text=True)
    assert p.returncode == 3 and "patch 'load': now selects nothing" in p.stderr
    with pytest.warns(gs.RevisionLost):
        rep = m.replace_geometry(str(f), allow_lost=True)
    assert rep["load"]["status"] == "lost"


def test_a_patch_lost_on_one_revision_stays_lost(tmp_path):
    m = gs.Model("b")
    m.import_cad(_boss())
    m.patches.add("load", m.geometry.face_at((30, 0, 20)))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m.replace_geometry(_boss(boss=False), allow_lost=True)
        path = m.save(tmp_path / "after.gusset")
    for mm in (m, gs.Model.load(str(path))):
        with pytest.warns(gs.RevisionLost, match="1 lost"):
            rep = mm.replace_geometry(_boss(boss=False), allow_lost=True)
        assert rep["load"]["status"] == "lost" and "earlier revision" in rep["load"]["notes"][0]
    script = tmp_path / "prep.py"
    m.save_script(script)
    p = subprocess.run([sys.executable, str(script), str(_step(tmp_path, _boss(boss=False), "c"))],
                       capture_output=True, text=True)
    assert p.returncode == 3 and "lost on an earlier revision" in p.stderr
    from gusset import batch

    res = batch.run(m, [_step(tmp_path, _boss(boss=False), "d")], tmp_path / "out")
    assert res["reports"][0]["status"] != "ok"


def test_a_pick_does_not_latch_onto_a_much_bigger_face(tmp_path):
    m = gs.Model("b")
    m.import_cad(_boss())
    ft = m.geometry.face_table
    top = [i + 1 for i in range(m.geometry.n_faces) if abs(ft.centroid[i][2] - 20) < 1e-6]
    m.patches.add("load", m.geometry.select("face", top))  # a GUI pick of the boss top
    code = m.to_script()
    f = _step(tmp_path, _boss(boss=False), "no_boss")
    with pytest.warns(gs.RevisionLost):
        rep = m.replace_geometry(str(f), allow_lost=True)
    assert rep["load"]["status"] == "lost"
    ns, argv = {"__name__": "prep"}, sys.argv
    sys.argv = ["prep.py", str(f), "--allow-lost"]
    try:
        with pytest.warns(gs.RevisionLost):
            exec(compile(code, "prep.py", "exec"), ns)
    finally:
        sys.argv = argv
    assert len(ns["m"].patches["load"]) == 0
    with warnings.catch_warnings():  # a lowered boss is still the boss top
        warnings.simplefilter("ignore")
        rep = m.replace_geometry(_boss(h=6.0))
    assert rep["load"]["status"] == "lost"  # (it was lost on the revision before: stays so)


def test_a_feature_the_size_rule_left_is_reported_when_a_revision_removes_it(tmp_path):
    def part(d):
        return bd.Box(100, 60, 10, align=C) - bd.Pos(-30, 0, 0) * bd.Cylinder(d / 2, 40) - \
            bd.Pos(30, 0, 0) * bd.Cylinder(4.5, 40)

    m = gs.Model("r")
    m.import_cad(part(4.5))
    m.make_mesh_ready("8 mm")  # holes under Ø4 go: the Ø4.5 stays
    script = tmp_path / "prep.py"
    m.save_script(script)
    f = _step(tmp_path, part(3.9), "d39")
    with pytest.warns(gs.RevisionWarning, match="left in place"):
        m.replace_geometry(str(f))
    p = subprocess.run([sys.executable, str(script), str(f)], capture_output=True, text=True)
    assert p.returncode == 0 and "left in place" in p.stderr


# ---- scalability: hole edge breaks by re-drilling --------------------------------------------------------

def _chamfered_plate(n=4, protect_floor=False):
    p = bd.Box(20 * n, 20 * n, 6, align=C)
    xy = [(-10 * (n - 1) + 20 * i, -10 * (n - 1) + 20 * j) for i in range(n) for j in range(n)]
    p = p - bd.Compound([bd.Pos(x, y, 0) * bd.Cylinder(2.5, 20) for x, y in xy])
    p = p - bd.Compound([bd.Pos(x, y, 4) * bd.Cylinder(4.5, 5, align=C) for x, y in xy[: len(xy) // 2]])
    e = [x for x in p.edges() if x.geom_type == bd.GeomType.CIRCLE and abs(x.radius - 2.5) < 1e-6]
    return bd.chamfer(e, 0.4)


@pytest.mark.parametrize("protect", [False, True])
def test_hole_edge_breaks_are_removed_by_re_drilling_as_occ_would(protect):
    m = gs.Model("a")
    m.import_cad(_chamfered_plate())
    ch = m.features.chamfers()
    keep = set()
    if protect:  # a break that must stay: its hole goes to OCC, the rest are re-drilled
        fl = [c for c in ch if abs(c.location[2] - 4) < 0.5]
        m.patches.add("floor", fl[0].faces)
        keep = {int(f) for f in fl[0].faces.ids}
    ids = [int(f) for f in ch.faces.ids if int(f) not in keep]
    ref = ops.defeature(m.geometry, Selection(m.geometry, "face", ids, None), method="occ")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = m.make_mesh_ready("6 mm")
    assert r.report["method"].startswith("topological (re-drilled)")
    assert m.geometry.n_faces == ref.geometry.n_faces
    assert m.geometry.volume() == pytest.approx(ref.geometry.volume(), rel=1e-12)


@pytest.mark.slow
def test_four_hundred_chamfered_holes_are_prepared_in_seconds():
    m = gs.Model("a")
    m.import_cad(_chamfered_plate(n=20))
    t = time.perf_counter()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = m.make_mesh_ready("6 mm")
    assert time.perf_counter() - t < 20 and len(r.report["removed"]) == 800  # (was 83 s with OCC)


def test_resize_treats_bore_rim_breaks_the_same_on_plain_and_counterbored_holes():
    m = gs.Model("a")
    m.import_cad(_chamfered_plate(n=2))
    with pytest.warns(UserWarning, match="edge breaks on the bore"):
        r = m.resize_holes(m.features.holes(), "4 mm")
    assert r.report["method"] == "topological"
    assert sorted({h.callout for h in m.features.holes()}) == ["Ø4 THRU", "Ø4 THRU, CBORE Ø9 x 2 DEEP"]



@pytest.mark.parametrize("tip", [False, True])
def test_a_blind_holes_floor_keeps_its_patch_when_its_rim_break_is_re_drilled(tip):
    p = bd.Box(40, 40, 20, align=C) - bd.Pos(0, 0, 13) * bd.Cylinder(3, 7, align=C)
    if tip:  # a 118° drill point
        h = 3 / np.tan(np.radians(59))
        p = p - bd.Pos(0, 0, 13 - h) * bd.Cone(0, 3, h, align=C)
    e = [x for x in p.edges() if x.geom_type == bd.GeomType.CIRCLE and abs(x.center().Z - 20) < 1e-6]
    m = gs.Model("a")
    m.import_cad(bd.chamfer(e, 0.5))
    (h,) = m.features.holes()
    want = "cone" if tip else "plane"
    floor = [int(f) for f in h.faces.ids if m.geometry.face_table.type[int(f) - 1] == want
             and m.geometry.face_table.centroid[int(f) - 1][2] < 14]
    m.patches.add("floor", Selection(m.geometry, "face", floor, None))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = m.make_mesh_ready("2 mm")
    assert r.report["method"].startswith("topological (re-drilled)")
    ft = m.geometry.face_table
    got = [int(f) for f in m.patches["floor"].ids]
    assert got and all(ft.type[f - 1] == want and ft.centroid[f - 1][2] < 14 for f in got)


# ---- correctness / ease of use -------------------------------------------------------------------------

@pytest.mark.parametrize("mouth,expect", [
    ("none", "Ø6 x 10 DEEP, flat bottom"),
    ("C0.5", "Ø6 x 10 DEEP, flat bottom, C0.5 entry"),
    ("R1", "Ø6 x 10 DEEP, flat bottom, R1 entry"),
    ("CSK12", "Ø6 x 10 DEEP, flat bottom, CSK Ø12 x 90°")])
def test_blind_hole_depth_is_from_the_entry_plane(mouth, expect):
    p = bd.Box(40, 40, 20, align=C) - bd.Pos(0, 0, 10) * bd.Cylinder(3, 10, align=C)
    if mouth == "CSK12":
        p = p - bd.Pos(0, 0, 17) * bd.Cone(3, 6, 3, align=C)
    elif mouth != "none":
        e = [x for x in p.edges() if x.geom_type == bd.GeomType.CIRCLE and abs(x.center().Z - 20) < 1e-6]
        p = bd.chamfer(e, 0.5) if mouth == "C0.5" else bd.fillet(e, 1.0)
    assert [h.callout for h in gs.Model("b").import_cad(p).features.holes()] == [expect]


def test_a_counterbore_depth_counts_its_rim_chamfer():
    p = bd.Box(40, 40, 20, align=C) - bd.Cylinder(3, 60) - bd.Pos(0, 0, 16) * bd.Cylinder(5.5, 10, align=C)
    e = [x for x in p.edges() if x.geom_type == bd.GeomType.CIRCLE and abs(x.radius - 5.5) < 1e-6
         and abs(x.center().Z - 20) < 1e-6]
    (h,) = gs.Model("c").import_cad(bd.chamfer(e, 1.0)).features.holes()
    assert "CBORE Ø11 x 4 DEEP" in h.callout


def test_an_arc_slot_is_a_slot_not_two_fillets():
    plate = bd.Box(100, 100, 10, align=C)
    arc = bd.extrude(bd.SlotArc(bd.CenterArc((0, 0), 20, 30, 60), 6), 30)
    m = gs.Model("k")
    m.import_cad(plate - bd.Pos(0, 0, -5) * arc)
    assert [s.callout for s in m.features.slots()] == ["arc slot 6 wide, R20 x 60° THRU"]
    assert len(m.features.fillets()) == 0
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m.make_mesh_ready("14 mm")
    assert m.geometry.n_faces == 6 and m.geometry.volume() == pytest.approx(100 * 100 * 10)


def test_messages_carry_no_round_off():
    from gusset.core.select import fmt_pt

    assert fmt_pt((-15, 1.837e-15, 10), 100) == "(-15, 0, 10)"
    p = bd.Box(40, 20, 10, align=C) - bd.Pos(-6, 0, 0) * bd.Cylinder(2, 30) - bd.Pos(6, 0, 0) * bd.Cylinder(2, 30)
    m = gs.Model("r")
    m.import_cad(bd.Rot(0, 0, 90) * p)
    with pytest.raises(ops.OperationError) as e:
        m.resize_holes(m.features.holes(), "12 mm")
    assert "e-1" not in str(e.value) and "-0," not in str(e.value)
    assert np.isfinite(m.geometry.volume())
