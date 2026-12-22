"""Fixes for the seventh P4 final review (7.5 / 7 / 5 / 8): each test is the reviewer's case."""
import subprocess
import sys
import warnings

import numpy as np
import pytest

import gusset as gs

bd = pytest.importorskip("build123d")
C = (bd.Align.CENTER, bd.Align.CENTER, bd.Align.MIN)
CC = (bd.Align.CENTER,) * 3
MOVE = bd.Pos(-120, 340, -55) * bd.Rot(65, -20, 140)


def _run_script(code, path, *flags):
    ns, argv = {"__name__": "prep"}, sys.argv
    sys.argv = ["prep.py", str(path), *flags]
    try:
        exec(compile(code, "prep.py", "exec"), ns)
    finally:
        sys.argv = argv
    return ns["m"]


def _step(tmp_path, shape, name):
    f = tmp_path / f"{name}.step"
    bd.export_step(shape, str(f))
    return f


def _housing(pin_d=2.5):
    p = bd.Box(120, 80, 20, align=C)
    for x in (-40, 40):
        p = p - bd.Pos(x, 25, 0) * bd.Cylinder(pin_d / 2, 60)  # load-carrying pin holes
    for x, y in ((-40, -25), (40, -25)):
        p = p - bd.Pos(x, y, 0) * bd.Cylinder(4.5, 60)
    return p


# ---- automation: query-defined patches are checked in scripts ------------------------------------------

def test_a_script_reports_an_emptied_protecting_patch_and_stops(tmp_path):
    m = gs.Model("h")
    m.import_cad(_housing())
    m.patches.add("pins", m.features.holes(diameter="2.5 mm").faces)  # a query, not a pick
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = m.make_mesh_ready("6 mm")  # the Ø2.5 pins would go: the patch keeps them
    assert any("pins" in k[2] for k in r.report["kept"]) if isinstance(r.report["kept"][0], tuple) else True
    script = tmp_path / "prep.py"
    m.save_script(script)
    code = script.read_text()
    assert "LOG.expect(\"patch 'pins'\"" in code and "LOG.protecting(m, ['pins'])" in code
    f = _step(tmp_path, _housing(pin_d=2.4), "pin24")
    with pytest.raises(gs.core.model.RevisionError, match="pins"), pytest.warns(gs.RevisionLost):
        _run_script(code, f)
    p = subprocess.run([sys.executable, str(script), str(f)], capture_output=True, text=True)
    assert p.returncode == 3 and "now selects nothing" in p.stderr
    with pytest.raises(gs.core.model.RevisionError):  # the replay refuses the same way
        m.replace_geometry(str(f))


def test_a_script_warns_when_a_query_patch_changes(tmp_path):
    m = gs.Model("h")
    m.import_cad(_housing())
    m.patches.add("bolts", m.features.holes(diameter="9 mm").faces)
    code = m.to_script()
    one_more = _housing() - bd.Pos(0, -25, 0) * bd.Cylinder(4.5, 60)
    with pytest.warns(gs.RevisionWarning, match=r"patch 'bolts': 2 -> 3 face"):
        _run_script(code, _step(tmp_path, one_more, "three"))


def test_a_query_that_just_misses_gives_the_nearest_size():
    g = gs.Model("h").import_cad(_housing(pin_d=2.4))
    with pytest.warns(UserWarning, match="nearest is Ø2.4"):
        assert not g.features.holes(diameter="2.5 mm")


# ---- automation: chained revisions after a moved one ----------------------------------------------------

def _tmount(L=120):
    p = bd.Box(L, 80, 10, align=C) + bd.Pos(-L / 2 + 6, 0, 10) * bd.Box(12, 80, 50, align=C)
    for x, y in ((20, -25), (20, 25), (45, 0)):
        p = p - bd.Pos(x, y, 0) * bd.Cylinder(4.5, 60)
    for y in (-20, 20):
        p = p - bd.Pos(-L / 2, y, 40) * bd.Rot(0, 90, 0) * bd.Cylinder(3.3, 60)
    return p


def _tmodel():
    m = gs.Model("t")
    m.import_cad(_tmount())
    m.patches.add("bolt", m.features.holes(diameter="9 mm").nearest((45, 0, 5)).faces)
    m.patches.add("side", m.features.holes(diameter="6.6 mm").nearest((-55, 20, 40)).faces)
    ft = m.geometry.face_table
    m.patches.add("back", m.geometry.select("face", [i + 1 for i in range(m.geometry.n_faces)
                                                     if ft.type[i] == "plane" and abs(ft.centroid[i][0] + 60) < 1e-6]))
    return m


def test_replays_chain_after_a_moved_revision(tmp_path):
    moved = _step(tmp_path, MOVE * _tmount(), "moved")
    longer = _step(tmp_path, MOVE * _tmount(L=140), "moved_longer")
    back = _step(tmp_path, _tmount(), "back")
    m = _tmodel()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for f in (moved, moved, longer, back):
            rep = m.replace_geometry(str(f), allow_lost=True)
            assert all(v["status"] != "lost" for v in rep.values()), (f.name, rep)
    m2 = _tmodel()
    m2.replace_geometry(str(moved))
    path = m2.save(tmp_path / "after_moved.gusset")
    m3 = gs.Model.load(str(path))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        rep = m3.replace_geometry(str(longer))
    assert rep["bolt"]["status"] == "ok" and rep["side"]["status"] in ("ok", "changed")
    code = m2.to_script()  # written after the moved replay: starts from the moved part
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ms = _run_script(code, back)
    assert {n: len(ms.patches[n]) for n in ms.patches} == {n: len(m.patches[n]) for n in m.patches}


def test_a_flat_plate_moved_and_made_longer_is_found(tmp_path):
    def plate(ext=0.0):
        p = bd.Pos(ext / 2, 0, 0) * bd.Box(200 + ext, 100, 8, align=C)
        for x, y, d in ((-70, 25, 8), (40, -30, 8), (75, 20, 6)):
            p = p - bd.Pos(x, y, 0) * bd.Cylinder(d / 2, 50, align=CC)
        return p

    m = gs.Model("p")
    m.import_cad(plate())
    m.patches.add("h1", m.features.holes(diameter="8 mm").nearest((40, -30, 4)).faces)
    m.patches.add("h3", m.features.holes(diameter="6 mm").nearest((75, 20, 4)).faces)
    code = m.to_script()
    f = _step(tmp_path, MOVE * plate(ext=30), "longer")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        rep = m.replace_geometry(str(f))
        ms = _run_script(code, f)
    assert rep["h1"]["status"] in ("ok", "changed") and rep["h3"]["status"] in ("ok", "changed")  # (partial fit)
    v = (MOVE * bd.Pos(40, -30, 4)).position
    for mm in (m, ms):
        c = mm.geometry.face_table.centroid[np.asarray(mm.patches["h1"].ids, int) - 1].mean(axis=0)
        assert np.linalg.norm(c - [v.X, v.Y, v.Z]) < 1e-3


def test_a_batch_replay_of_the_same_file_is_ok(tmp_path):
    from gusset import batch

    m = _tmodel()
    ft = m.geometry.face_table
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m.make_mesh_ready("12 mm")  # changes the 'back' patch's area (the side holes go)
    same = _step(tmp_path, _tmount(), "same")
    res = batch.run(m, [same], tmp_path / "out")
    (row,) = res["reports"]
    assert ft is not None and row["status"] == "ok", row.get("problems")


# ---- scalability: many separate regions whose boxes overlap ---------------------------------------------

def _isogrid(rows=4, cols=8):
    a = 50.0
    h = a * np.sqrt(3) / 2
    sp = (a / (2 * np.sqrt(3)) - 1.5) * 2 * np.sqrt(3)
    tri = bd.extrude(bd.RegularPolygon(sp / np.sqrt(3), 3), 20)
    tri = tri.fillet(4, [e for e in tri.edges() if abs(e.tangent_at(0.5).Z) > 0.99])
    tri = tri.fillet(1.5, [e for e in tri.edges() if abs(e.center().Z) < 1e-6])
    W, H = cols * a / 2 + a / 2 + 10, rows * h + 10
    p = bd.Pos(W / 2 - a / 2 - 5, H / 2 - 5, 0) * bd.Box(W, H, 12, align=C)
    tools = []
    for j in range(rows):
        for i in range(cols):
            up = (i + j) % 2 == 0
            at = bd.Pos(i * a / 2, j * h + (h / 3 if up else 2 * h / 3), 2)
            tools.append(at * bd.Rot(0, 0, 90 if up else -90) * tri)
    return p - bd.Compound(tools)


@pytest.mark.slow
def test_isogrid_pocket_fillets_are_tiled_between_the_pockets():
    from gusset.core import ops

    g = gs.Model("i").import_cad(_isogrid())
    F = g.features.fillets(max_radius="2 mm")
    r = ops.defeature(g, F.faces)
    assert r.report["method"] == "occ (tiled between regions)"
    ref = ops.defeature(g, F.faces, method="occ")
    assert r.geometry.n_faces == ref.geometry.n_faces
    assert r.geometry.volume() == pytest.approx(ref.geometry.volume(), rel=1e-9)


# ---- correctness / ease of use -------------------------------------------------------------------------

@pytest.mark.parametrize("ang", [15, 30, 45])
def test_an_inclined_holes_chart_entry_is_where_its_axis_meets_the_face(ang):
    p = bd.Box(80, 60, 20, align=C) - bd.Pos(0, 0, 10) * bd.Rot(ang, 0, 0) * bd.Cylinder(5, 100)
    (h,) = gs.Model("i").import_cad(p).features.holes()
    y = -10 * np.tan(np.radians(ang))  # the axis through (0, 0, 10) meets z = 20 here
    assert np.allclose(h.entry_point, [0, y, 20], atol=1e-6)


def test_the_summary_is_the_same_for_a_rotated_part():
    p = bd.Box(240, 160, 4, align=C) - bd.Compound(
        [bd.Pos(-100 + 20 * i, -60 + 20 * j, 0) * bd.Cylinder(1.5, 20, align=CC) for i in range(11) for j in range(7)])
    s0 = gs.Model("a").import_cad(_tmount()).features.summary()
    s1 = gs.Model("b").import_cad(bd.Pos(50, 60, 70) * bd.Rot(30, 40, 50) * _tmount()).features.summary()
    assert s0 == s1
    assert gs.Model("c").import_cad(p).features.summary() == \
        gs.Model("d").import_cad(bd.Rot(30, 40, 50) * p).features.summary()


def test_open_slots_at_an_angle_and_partial_bores_are_named():
    pl = bd.Box(160, 100, 6, align=C)
    notch = bd.Pos(-80, 0, -1) * bd.Rot(0, 0, 30) * bd.extrude(bd.SlotCenterToCenter(20, 4), 10)
    g = gs.Model("u").import_cad(pl - notch)
    assert [s.callout for s in g.features.slots()] == ["slot 4 x 12 open THRU"]
    key = pl - bd.Pos(20, 0, -1) * bd.extrude(bd.SlotCenterToCenter(12, 4), 10) - bd.Pos(26, 0, 0) * bd.Cylinder(3, 30)
    assert [n.callout.split(" R")[0] for n in gs.Model("k").import_cad(key).features.notches()] == ["partial bore"]


def test_a_thin_pads_height_is_exact():
    p = bd.Box(100, 60, 10, align=C) + bd.Pos(20, 0, 10) * bd.Box(30, 20, 0.3, align=C)
    (s,) = gs.Model("s").import_cad(p).features.steps("1 mm")
    assert s.callout == "height 0.3"


def test_a_range_given_for_one_length_is_a_clear_error():
    g = gs.Model("x").import_cad(bd.Box(10, 10, 10))
    with pytest.raises(TypeError, match="takes one length"):
        g.features.fillets(max_radius=("3 mm", "5 mm"))


def test_countersinks_are_seats_not_chamfers_and_edge_breaks_at_both_ends_are_called_out():
    h = 2.7
    p = bd.Box(60, 40, 10, align=C) - bd.Cylinder(3.3, 40) - bd.Pos(0, 0, 10 - h) * bd.Cone(3.3, 6, h, align=C)
    F = gs.Model("c").import_cad(p).features
    assert len(F.holes(countersink=True)) == 1 and len(F.chamfers()) == 0
    assert len(F.mesh_blockers("6 mm")["chamfers"]) == 0
    q = bd.Box(60, 40, 10, align=C) - bd.Cylinder(3.3, 40)
    q = bd.chamfer([e for e in q.edges() if e.geom_type == bd.GeomType.CIRCLE], 0.5)
    assert [x.callout for x in gs.Model("e").import_cad(q).features.holes()] == ["Ø6.6 THRU, C0.5 both ends"]
    s = bd.Box(60, 40, 10, align=C) - bd.Cylinder(4.5, 40) - bd.Pos(0, 0, 9.5) * bd.Cylinder(8, 5, align=C)
    assert [x.callout for x in gs.Model("s").import_cad(s).features.holes()] == ["Ø9 THRU, SPOTFACE Ø16 x 0.5 DEEP"]


def test_overlapping_solids_are_reported_as_an_overlap():
    m = gs.Model("a")
    m.import_cad(bd.Compound([bd.Box(100, 60, 6, align=C), bd.Pos(0, 0, 5.5) * bd.Box(30, 20, 10, align=C)]))
    with pytest.warns(UserWarning, match=r"overlap - that volume is meshed"):
        m.mesh_geometry("10 mm")


def test_a_hole_chart_has_no_minus_zero_or_round_off():
    p = bd.Box(60, 40, 10, align=C) - bd.Pos(0, 0, 0) * bd.Cylinder(3, 40)
    t = gs.Model("c").import_cad(bd.Rot(0, 0, 90) * p).features.holes().table()
    assert "-0" not in t.replace("-Z", "") and "e-" not in t
