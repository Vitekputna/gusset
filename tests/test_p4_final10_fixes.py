"""Fixes for the tenth P4 final review (7.5 / 8.5 / 7 / 7.5): each test is the reviewer's case."""
import math
import subprocess
import sys
import warnings

import numpy as np
import pytest

import gusset as gs
from gusset.core import ops
from gusset.core.features import match_feature

bd = pytest.importorskip("build123d")
C = (bd.Align.CENTER, bd.Align.CENTER, bd.Align.MIN)


def _step(tmp_path, shape, name):
    f = tmp_path / f"{name}.step"
    bd.export_step(shape, str(f))
    return f


def _run(script, cad, *args):
    return subprocess.run([sys.executable, str(script), str(cad), *args], capture_output=True, text=True)


def _quiet(fn, *a, **kw):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return fn(*a, **kw)


def _drill(d, depth, ztop=0.0, cham=0.0, tip=True):
    """Blind drill pointing -Z from ztop: bore, 118° point, optional 45° entry chamfer (leg)."""
    r = d / 2
    pts = [(0, ztop + 1.0), (r + cham + 1.0, ztop + 1.0)]
    pts += [(r + cham + 1.0, ztop), (r + cham, ztop), (r, ztop - cham)] if cham else [(r + 1.0, ztop), (r, ztop)]
    pts += [(r, ztop - depth), (0, ztop - depth - (r / math.tan(math.radians(59)) if tip else 0.0))]
    with bd.BuildPart() as bp:
        with bd.BuildSketch(bd.Plane.XZ):
            with bd.BuildLine():
                bd.Polyline(*pts, close=True)
            bd.make_face()
        bd.revolve(axis=bd.Axis.Z)
    return bp.part


def _bracket(t=10, rib_l=45, r_rib=3.0, r_out=10.0):
    """L-bracket: base, upright wall, inner fillet R6, a gusset rib with root fillets, base rounds."""
    L, W, h, tw, rib_t = 120, 60, 70, 10, 8
    p = bd.Box(L, W, t, align=(bd.Align.MIN, bd.Align.CENTER, bd.Align.MIN)) + \
        bd.Box(tw, W, h, align=(bd.Align.MIN, bd.Align.CENTER, bd.Align.MIN))
    p = bd.fillet([x for x in p.edges() if abs(x.center().X - tw) < 1e-6 and abs(x.center().Z - t) < 1e-6], 6.0)
    with bd.BuildPart() as rb:
        with bd.BuildSketch(bd.Plane.XZ.offset(rib_t / 2)):
            bd.Polygon((tw - 1, t - 1), (tw + rib_l, t - 1), (tw - 1, t + rib_l * 0.9), align=None)
        bd.extrude(amount=rib_t)
    p = p + rb.part
    e = [x for x in p.edges() if abs(x.center().Z - t) < 1e-6 and x.center().X > tw + 6.5
         and abs(abs(x.center().Y) - rib_t / 2) < 1e-6]
    p = bd.fillet(e, r_rib)
    p = bd.fillet([x for x in p.edges() if abs(x.tangent_at(0.5).Z) > 0.99 and abs(x.center().X - L) < 1e-6], r_out)
    for y in (-15, 15):
        p = p - bd.Pos(L - 20, y, -1) * bd.Cylinder(4.5, t + 2, align=C)
    return p


# ---- automation: what an operation does to patches, survivors of the size rule ------------------------

def test_a_script_stops_when_an_operation_empties_a_patch_the_recorded_run_kept(tmp_path):
    m = gs.Model("br")
    m.import_cad(_step(tmp_path, _bracket(), "A"))
    m.patches.add("rounds", m.features.fillets(max_radius="12 mm", concave=False).faces)
    _quiet(m.defeature, m.features.fillets(max_radius="3.5 mm"))
    assert len(m.patches["rounds"]) == 2
    script = m.save_script(tmp_path / "prep.py")
    assert "LOG.after(r1, 'defeature', {})" in script.read_text()
    rev = _step(tmp_path, _bracket(r_out=3.0), "B")  # the rounds now fall under the defeature query
    p = _run(script, rev)
    assert p.returncode == 3 and "patch 'rounds': emptied by defeature on this revision" in p.stderr
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        rep = m.replace_geometry(str(rev))
    assert rep["rounds"]["status"] == "lost"  # (as the replay judges it)
    assert _run(script, tmp_path / "A.step").returncode == 0


def _plate(d_left, rf=7.0):
    p = bd.Box(120, 60, 12, align=C)
    p = bd.fillet([e for e in p.edges() if abs(e.tangent_at(0.5).Z) > 0.99], rf)
    p = p - bd.Pos(-30, 0, -1) * bd.Cylinder(d_left / 2, 14, align=C)
    return p - bd.Pos(30, 0, -1) * bd.Cylinder(4.5, 14, align=C)


def test_features_the_size_rule_kept_well_above_the_limit_are_reported_when_a_revision_removes_them(tmp_path):
    m = gs.Model("r")
    m.import_cad(_plate(6.6))
    r = m.make_mesh_ready("8 mm")  # limit Ø4 / R4: the Ø6.6 hole (1.65x) and R7 rounds stay
    assert "removed" not in str(r)
    script = m.save_script(tmp_path / "prep.py")
    rev = _step(tmp_path, _plate(3.3, rf=2.0), "rev")
    with pytest.warns(gs.RevisionWarning, match="5 feature.s. removed now that the recorded run left in place"):
        m.replace_geometry(str(rev))
    p = _run(script, rev)
    assert p.returncode == 0 and "Ø3.3 THRU at (-30, 0, 6)" in p.stderr and "R2 convex" in p.stderr


def test_many_survivors_are_packed_in_the_script(tmp_path):
    xy = [(-50 + 10 * i, -20 + 10 * j) for i in range(11) for j in range(5)]

    def part(small=()):
        p = bd.Box(120, 60, 8, align=C)
        for k, (x, y) in enumerate(xy):
            p = p - bd.Pos(x, y, -1) * bd.Cylinder(1.5 if k in small else 3.3, 10, align=C)
        return p

    m = gs.Model("p")
    m.import_cad(part())
    m.make_mesh_ready("8 mm")
    text = m.save_script(tmp_path / "prep.py").read_text()
    assert "gs.unpack_rows(" in text and "was_left=left1" in text and len(text) < 20000
    p = _run(tmp_path / "prep.py", _step(tmp_path, part(small={7}), "rev"))
    assert p.returncode == 0 and "1 feature(s) removed now that the recorded run left in place" in p.stderr


# ---- recognition: curved entries, stepped bores, depths, filters -----------------------------------------

def _shaft():
    s = bd.Cylinder(30, 120)
    s = s - bd.Pos(30, 0, 20) * bd.Rot(0, 90, 0) * _drill(6.8, 10, cham=0.5)  # radial blind, from the surface
    s = s - bd.Pos(0, 0, -25) * bd.Rot(90, 0, 0) * bd.Cylinder(3, 80)       # cross-drilled through
    es = [e for e in s.edges() if -30 < e.center().Z < -20 and abs(abs(e.center().Y) - 29.8) < 0.5]
    return bd.chamfer(es, 0.5)


def test_edge_breaks_on_curved_entries_are_read_and_removed(tmp_path):
    m = gs.Model("s")
    m.import_cad(_step(tmp_path, _shaft(), "shaft"))
    calls = sorted(h.callout for h in m.features.holes())
    assert calls[1] == "Ø6.8 x 10 DEEP, 118° drill point, C0.5 entry"  # (was 9.5 deep, a 90° drill point)
    assert calls[0].startswith("Ø6 THRU, C0.5") and calls[0].endswith(" both ends")
    cross = m.features.holes(diameter="6 mm")[0]
    assert np.allclose(cross.entry_point, (0, 30, -25), atol=1e-6)  # on the shaft's skin
    ch = m.features.chamfers()
    assert len(ch) == 3
    ref = ops.defeature(m.geometry, ch.faces, method="occ")
    r = _quiet(m.make_mesh_ready, "4 mm")
    assert r.report["method"].startswith("topological (re-drilled)") and len(r.report["removed"]) == 3
    assert m.geometry.n_faces == ref.geometry.n_faces
    assert m.geometry.volume(1e-9) == pytest.approx(ref.geometry.volume(1e-9), rel=1e-9)  # (adaptive: exact)


def test_stepped_bores_are_counterbore_steps_and_depths_are_from_the_entry_plane():
    blk = bd.Box(160, 40, 50, align=C)
    blk = blk - bd.Pos(-60, 0, 0) * _drill(8, 25, 50) - bd.Pos(-60, 0, 45) * bd.Cylinder(7, 6, align=C)
    blk = blk - bd.Pos(-20, 0, 0) * _drill(8, 25, 50) - bd.Pos(-20, 0, 35) * bd.Cylinder(6, 16, align=C) \
        - bd.Pos(-20, 0, 45) * bd.Cylinder(10, 6, align=C)
    tool = bd.Cylinder(8, 11, align=C)
    tool = bd.fillet([e for e in tool.edges() if abs(e.center().Z) < 1e-6], 1.0)
    blk = blk - bd.Pos(20, 0, 40) * tool
    blk = blk - bd.Pos(60, 0, -1) * bd.Cylinder(4, 52, align=C) - bd.Pos(60, 0, 20) * bd.Cylinder(6, 2, align=C)
    calls = sorted(h.callout for h in gs.Model("s").import_cad(blk).features.holes())
    assert calls == ["Ø16 x 10 DEEP, filleted bottom",
                     "Ø8 THRU, groove Ø12 x 2 wide",
                     "Ø8 x 25 DEEP, 118° drill point, CBORE Ø14 x 5 DEEP",
                     "Ø8 x 25 DEEP, 118° drill point, CBORE Ø20 x 5 DEEP, CBORE Ø12 x 15 DEEP"]


def test_max_depth_filters_on_the_charted_depth_and_the_hint_names_the_filter():
    p = bd.Box(60, 40, 30, align=C)
    for x in (-15, 15):
        p = p - bd.Pos(x, 0, 0) * _drill(5, 12, 30, cham=0.5)
    m = gs.Model("h")
    m.import_cad(p)
    assert {h.callout for h in m.features.holes()} == {"Ø5 x 12 DEEP, 118° drill point, C0.5 entry"}
    assert len(m.features.holes(diameter="5 mm", max_depth="12 mm")) == 2
    with pytest.warns(UserWarning, match=r"2 such hole\(s\), but none with max_depth=11"):
        assert not m.features.holes(diameter="5 mm", max_depth="11 mm")


def test_a_feed_hole_enters_on_the_outer_face():
    blk = bd.Box(120, 80, 50, align=C)
    blk = blk - bd.Pos(0, 20, 0) * _drill(6, 30, 50)
    blk = blk - bd.Pos(-61, 20, 25) * bd.Rot(0, 90, 0) * bd.Cylinder(3, 61, align=C)
    (feed,) = gs.Model("mf").import_cad(blk).features.holes(through=True)
    assert np.allclose(feed.entry_point, (-60, 20, 25)) and np.allclose(feed.axis, (1, 0, 0))


def test_slot_entry_points_are_on_the_open_face():
    p = bd.Box(80, 40, 20, align=C) - bd.Pos(0, 0, 10) * bd.extrude(bd.SlotOverall(30, 8), 11)
    (s,) = gs.Model("s").import_cad(p).features.slots()
    assert np.allclose(s.entry_point, (0, 0, 20))


# ---- picks: positional, grown chains, reasons, STEP tori, placement ------------------------------------

def _holed(hx):
    return bd.Box(100, 60, 10, align=C) - bd.Pos(hx, 0, -1) * bd.Cylinder(5, 12, align=C)


def test_a_positional_pick_takes_only_the_kind_of_face_it_was(tmp_path):
    m = gs.Model("p")
    m.import_cad(_holed(0))
    m.patches.add("press", m.geometry.face_at((5.2, 0, 10)))  # plate top, 0.2 from the hole rim
    script = m.save_script(tmp_path / "prep.py")
    assert "like=[('plane', (0, 0, 1)" in script.read_text()
    rev = _step(tmp_path, _holed(0.4), "rev")  # the hole moved under the point
    rep = _quiet(m.replace_geometry, str(rev))
    ft = m.geometry.face_table
    assert rep["press"]["status"] == "ok" and [ft.type[i - 1] for i in m.patches["press"].ids] == ["plane"]
    p = _run(script, rev)
    assert p.returncode == 0 and "selected that were not before" not in p.stderr


def test_a_fillet_chain_that_grows_is_still_the_picked_one(tmp_path):
    m = gs.Model("br")
    m.import_cad(_step(tmp_path, _bracket(), "A"))
    m.patches.add("rib", m.features.fillets(max_radius=3.5, concave=True).nearest((40, 4, 12)).faces)
    n0 = len(m.patches["rib"])
    script = m.save_script(tmp_path / "prep.py")
    rev = _step(tmp_path, _bracket(rib_l=65), "B")  # the rib 20 longer: the chain's middle moves 6.4
    p = _run(script, rev)
    assert p.returncode == 0 and "still runs over its recorded faces" in p.stderr
    rep = _quiet(m.replace_geometry, str(rev))
    assert rep["rib"]["status"] in ("ok", "changed") and len(m.patches["rib"]) == n0


def test_a_feature_gone_says_why_not_that_none_is_left(tmp_path):
    m = gs.Model("br")
    m.import_cad(_bracket(r_rib=4.0))
    f, why = match_feature(m.geometry, "fillets", {"max_radius": 3.5, "concave": True}, (60, 0, 40), 3.0, None, 3.0)
    assert f is None and "the nearest fillet is" in why and "none passes the filter" in why


def test_a_spindle_torus_written_to_step_is_a_torus_again(tmp_path):
    shape = _bracket(r_rib=4.0)
    g0 = gs.Model("a").import_cad(shape)
    m1 = gs.Model("b")
    m1.import_cad(_step(tmp_path, shape, "rib4"))
    assert "revolution" not in set(m1.geometry.face_table.type)
    assert sorted(f.callout for f in m1.features.fillets()) == sorted(f.callout for f in g0.features.fillets())
    r = _quiet(m1.make_mesh_ready, "10 mm", fillets="4.5 mm")
    assert not r.report.get("refused")


def test_an_unmoved_part_with_a_thicker_base_is_not_reported_as_moved(tmp_path):
    m = gs.Model("br")
    m.import_cad(_step(tmp_path, _bracket(), "A"))
    m.patches.add("bolts", m.features.holes(diameter="9 mm").faces)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        m.replace_geometry(str(_step(tmp_path, _bracket(t=12), "B")))
    assert not [x for x in w if "looks moved" in str(x.message)]


# ---- report ---------------------------------------------------------------------------------------------

def test_log_after_judges_an_operation_against_the_recorded_run():
    class R:
        report = {"patches_affected": {"top": {"lost": 1, "of": 2, "left": 1}}}

    log = gs.RevisionLog(exit=False)
    with pytest.warns(gs.RevisionWarning, match="loses 1 of 2 face.s. to fill_holes on this revision"):
        log.after(R(), "fill_holes", {})
    log.after(R(), "fill_holes", {"top": [1, 1]})  # as recorded: nothing to say
    assert len(log.issues) == 1 and not log.lost
    log.finish(exit=False)
