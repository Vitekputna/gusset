"""Fixes for the sixth P4 final review (7.5 / 8 / 6 / 7): each test is the reviewer's case."""
import subprocess
import sys
import warnings

import numpy as np
import pytest

import gusset as gs
from gusset.core.geometry import Geometry

bd = pytest.importorskip("build123d")
C = (bd.Align.CENTER, bd.Align.CENTER, bd.Align.MIN)
MOVE = bd.Pos(250, -400, 120) * bd.Rot(20, 35, -110)


def _cbore(x, y, ztop, d, D, depth):
    return bd.Pos(x, y, ztop - 100) * bd.Cylinder(d / 2, 200) + bd.Pos(x, y, ztop - depth) * bd.Cylinder(
        D / 2, depth + 50, align=C)


def _csk(d, D, ang=90):
    h = (D - d) / 2 / np.tan(np.radians(ang / 2))
    return (bd.Pos(0, 0, -100) * bd.Cylinder(d / 2, 200) + bd.Pos(0, 0, -h) * bd.Cone(d / 2, D / 2, h, align=C)
            + bd.Cylinder(D / 2, 10, align=C))


def _bracket(L=120, t=8, groove=False, holes=((10, -25), (10, 25), (45, -25), (45, 25))):
    """L-bracket: base with counterbored holes, a flange at -L/2 with countersunk holes (axis X)."""
    p = bd.Box(L, 80, t, align=C) + bd.Pos(-L / 2 + 5, 0, t) * bd.Box(10, 80, 60, align=C)
    for x, y in holes:
        p = p - _cbore(x, y, t, 9, 15, 3)
    for y in (-20, 20):
        p = p - bd.Pos(-L / 2 + 10, y, t + 35) * bd.Rot(0, 90, 0) * _csk(6.6, 12)
    if groove:
        p = p - bd.Pos(-L / 2, 0, t + 12) * bd.Box(2, 90, 2, align=(bd.Align.CENTER,) * 3)
    return p - bd.Pos(28, 0, 0) * bd.Cylinder(1.5, 100)


def _run_script(code, path, *flags):
    ns, argv = {}, sys.argv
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


def _outer_face_model():
    m = gs.Model("r1")
    m.import_cad(_bracket())
    ft = m.geometry.face_table
    outer = [i + 1 for i in range(m.geometry.n_faces) if ft.type[i] == "plane" and abs(ft.centroid[i][0] + 60) < 1e-6]
    m.patches.add("load", m.geometry.select("face", outer))  # a GUI pick of the flange's outer face
    return m


def _face(m_, name):
    (i,) = m_.patches[name].ids
    ft = m_.geometry.face_table
    return ft.centroid[int(i) - 1], ft.normal[int(i) - 1], ft.area[int(i) - 1]


# ---- scripts: the face at the recorded point must be the picked kind of face --------------------------

def test_a_script_does_not_take_another_face_that_is_now_at_the_recorded_point(tmp_path):
    m = _outer_face_model()
    code = m.to_script()
    f = _step(tmp_path, _bracket(L=140), "longer")  # outer face -60 -> -70; the inner face is now at -60
    with pytest.warns(gs.RevisionWarning, match="outermost face"):
        ms = _run_script(code, f)
    c, n, _a = _face(ms, "load")
    assert c[0] == pytest.approx(-70) and n[0] == pytest.approx(-1)
    rep = m.replace_geometry(str(f))
    assert rep["load"]["status"] == "changed" and _face(m, "load")[0][0] == pytest.approx(-70)


def test_select_at_skips_a_face_of_another_kind_at_the_point():
    from gusset.core.select import face_signature

    g = gs.Model("x").import_cad(bd.Box(20, 10, 10))
    top = [i + 1 for i in range(g.n_faces) if g.face_table.normal[i][2] > 0.5]
    sig = list(face_signature(g, top[0]))
    sig[1] = (0.0, 0.0, -1.0)  # recorded facing down: the face there now faces up
    with pytest.warns(gs.RevisionLost, match="facing"):
        sel = g.select_at("face", [(0, 0, 5)], like=[tuple(sig)])
    assert len(sel) == 0


def test_a_picked_face_split_by_the_revision_is_taken_whole_and_warned(tmp_path):
    m = _outer_face_model()
    code = m.to_script()
    f = _step(tmp_path, _bracket(groove=True), "groove")
    with pytest.warns(gs.RevisionWarning, match="in 2 pieces"):
        ms = _run_script(code, f)
    assert len(ms.patches["load"]) == 2
    m.replace_geometry(str(f))
    assert sorted(ms.patches["load"].ids.tolist()) == sorted(m.patches["load"].ids.tolist())


# ---- resize_holes keeps the screw-head seat ------------------------------------------------------------

def test_resizing_counterbored_and_countersunk_holes_keeps_the_seats():
    m = gs.Model("br")
    m.import_cad(_bracket())
    m.patches.add("bolt_head", m.features.holes(diameter="9 mm").faces)
    V0 = m.geometry.volume()
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # nothing removed that needs a warning
        r = m.resize_holes(m.features.holes(diameter="9 mm"), "8 mm")
    assert m.geometry.volume() - V0 == pytest.approx(4 * np.pi / 4 * (81 - 64) * 5, rel=1e-9)
    assert {h.callout for h in m.features.holes(diameter="8 mm")} == {"Ø8 THRU, CBORE Ø15 x 3 DEEP"}
    assert r.report["seats_kept"] == 4 and len(m.patches["bolt_head"]) == 12
    V0 = m.geometry.volume()
    m.resize_holes(m.features.holes(countersink=True), "6 mm")

    def frustum(R, r_, h):
        return np.pi * h / 3 * (R * R + R * r_ + r_ * r_)

    old = frustum(6, 3.3, 2.7) + np.pi * 3.3 ** 2 * 7.3
    new = frustum(6, 3.0, 3.0) + np.pi * 3.0 ** 2 * 7.0
    assert m.geometry.volume() - V0 == pytest.approx(2 * (old - new), rel=1e-9)
    assert [h.callout for h in m.features.holes(countersink=True)] == ["Ø6 THRU, CSK Ø12 x 90°"] * 2


def test_a_bore_as_wide_as_its_counterbore_removes_it_with_a_warning():
    m = gs.Model("br")
    m.import_cad(_bracket())
    with pytest.warns(UserWarning, match="counterbore removed"):
        m.resize_holes(m.features.holes(diameter="9 mm"), "16 mm")
    assert {h.callout for h in m.features.holes(diameter="16 mm")} == {"Ø16 THRU"}


# ---- automation: moved and longer, warnings, exit status -----------------------------------------------

def test_a_bracket_moved_and_made_longer_is_found_by_replay_and_script(tmp_path):
    m = gs.Model("r3")
    m.import_cad(_bracket())
    m.patches.add("bolt", m.features.holes(diameter="9 mm").nearest((45, 25, 8)).faces)
    m.patches.add("csk", m.features.holes(countersink=True).nearest((-50, 20, 43)).faces)
    code = m.to_script()
    f = _step(tmp_path, MOVE * _bracket(L=125), "moved_longer")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        rep = m.replace_geometry(str(f))
        ms = _run_script(code, f)
    # placed through a partial fit (moved *and* longer): found, and marked to check (ADR item 112)
    assert rep["bolt"]["status"] == "changed" and rep["csk"]["status"] in ("ok", "changed")
    assert any("partial fit" in n or "check it is where" in n for n in rep["bolt"]["notes"])
    assert any("moved rigidly" in i for i in rep["bolt"]["info"])
    v = (MOVE * bd.Pos(45, 25, 4)).position
    for mm in (m, ms):
        c = mm.geometry.face_table.centroid[np.asarray(mm.patches["bolt"].ids, int) - 1]
        assert np.min(np.linalg.norm(c - [v.X, v.Y, v.Z], axis=1)) < 8


def test_replace_geometry_warns_when_rows_are_lost_or_changed():
    m = gs.Model("p")
    m.import_cad(_bracket())
    m.patches.add("bolt", m.features.holes(diameter="9 mm").nearest((45, 25, 8)).faces)
    with pytest.warns(gs.RevisionLost, match=r"1 lost \(bolt\)"):
        m.replace_geometry(_bracket(holes=((10, -25), (10, 25), (45, -25))))


def test_a_script_ends_with_status_3_when_a_pick_is_lost(tmp_path):
    m = gs.Model("p")
    m.import_cad(_bracket())
    m.patches.add("bolt", m.features.holes(diameter="9 mm").nearest((45, 25, 8)).faces)
    script = tmp_path / "prep.py"
    m.save_script(script)
    gone = _step(tmp_path, _bracket(holes=((10, -25), (10, 25), (45, -25))), "gone")
    same = _step(tmp_path, _bracket(), "same")
    r = subprocess.run([sys.executable, str(script), str(gone)], capture_output=True, text=True)
    assert r.returncode == 3 and "LOST" in r.stderr and "--allow-lost" in r.stderr
    r = subprocess.run([sys.executable, str(script), str(gone), "--allow-lost"], capture_output=True, text=True)
    assert r.returncode == 0
    r = subprocess.run([sys.executable, str(script), str(same)], capture_output=True, text=True)
    assert r.returncode == 0 and "revision:" not in r.stderr


# ---- ease of use ---------------------------------------------------------------------------------------

def test_a_feature_list_can_key_local_mesh_sizes():
    m = gs.Model("p")
    m.import_cad(_bracket())
    mesh = m.mesh_geometry("15 mm", local={m.features.holes(diameter="9 mm"): "3 mm"})
    assert mesh.n_nodes > 0


def test_solids_a_micrometre_apart_are_flagged_and_glue_closes_the_gap():
    plate = bd.Box(200, 120, 6, align=C)
    block = bd.Pos(0, 0, 6.001) * bd.Box(40, 30, 20, align=C)
    m = gs.Model("asm")
    m.import_cad(bd.Compound([plate, block]))
    with pytest.warns(UserWarning, match=r"0.001 apart"):
        m.mesh_geometry("10 mm")
    m.glue(tolerance="0.01 mm")
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        m.mesh_geometry("10 mm")


def test_callouts_of_a_model_in_metres_are_in_millimetres():
    p = bd.Box(0.1, 0.06, 0.008, align=C) - bd.Cylinder(0.0045, 0.1) - bd.Pos(0, 0, 0.005) * bd.Cylinder(
        0.0075, 0.01, align=C)
    m = gs.Model("si", units="SI")
    m.import_cad(Geometry(p.wrapped, length_unit="m"))
    assert [h.callout for h in m.features.holes()] == ["Ø9 THRU, CBORE Ø15 x 3 DEEP (mm)"]


def test_the_summary_does_not_count_hole_edges_or_a_plates_own_thickness():
    p = bd.Box(240, 160, 4, align=C) - bd.Compound(
        [bd.Pos(-114 + 12 * i, -74 + 12 * j, 0) * bd.Cylinder(1.5, 20) for i in range(20) for j in range(13)])
    s = gs.Model("h").import_cad(p).features.summary()
    assert s["holes"] == 260
    assert [v for k, v in s.items() if k.startswith(("short_edges", "slivers"))] == [0, 0]


# ---- recognition: open slots (U-notches) and stepped slots ---------------------------------------------

def test_an_open_u_notch_is_a_slot_and_is_removed_by_make_mesh_ready():
    pl = bd.Box(160, 100, 20, align=C) - bd.Pos(-80, 25, -1) * bd.extrude(bd.SlotCenterToCenter(20, 8), 30)
    m = gs.Model("u")
    m.import_cad(pl)
    assert [s.callout for s in m.features.slots()] == ["slot 8 x 14 open THRU"]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m.make_mesh_ready("20 mm")
    assert m.geometry.n_faces == 6 and m.geometry.volume() == pytest.approx(160 * 100 * 20)


def test_a_counterbored_slot_has_its_depth():
    es = bd.Box(100, 60, 12, align=C) - bd.Pos(0, 0, -1) * bd.extrude(bd.SlotCenterToCenter(20, 9), 20) \
        - bd.Pos(0, 0, 8) * bd.extrude(bd.SlotCenterToCenter(20, 15), 10)
    calls = sorted(s.callout for s in gs.Model("s").import_cad(es).features.slots())
    assert calls == ["slot 15 x 35 x 4 DEEP", "slot 9 x 29 THRU"]
