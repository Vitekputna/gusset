"""Fixes for the eighth P4 final review (8 / 8 / 6.5 / 7.5): each test is the reviewer's case."""
import subprocess
import sys
import warnings

import numpy as np
import pytest

import gusset as gs
from gusset.core.model import RevisionError
from gusset.core.ops import OperationError

bd = pytest.importorskip("build123d")
C = (bd.Align.CENTER, bd.Align.CENTER, bd.Align.MIN)
CC = (bd.Align.CENTER,) * 3
MOVE = bd.Pos(250, -400, 120) * bd.Rot(20, 35, -110)


def _step(tmp_path, shape, name):
    f = tmp_path / f"{name}.step"
    bd.export_step(shape, str(f))
    return f


# ---- correctness: resized bores must stay apart ---------------------------------------------------------

def _twin(pitch=10.0, d=8.0):
    p = bd.Box(80, 60, 20, align=C)
    return p - bd.Pos(-pitch / 2, 0, 0) * bd.Cylinder(d / 2, 50) - bd.Pos(pitch / 2, 0, 0) * bd.Cylinder(d / 2, 50)


@pytest.mark.parametrize("which,dia,what", [("both", 12, "into each other .they would overlap"),
                                             ("both", 10, "touch: no wall left"),
                                             ("one", 12, "into the neighbouring Ø8 THRU")])
def test_resized_bores_that_would_run_into_each_other_are_refused(which, dia, what):
    m = gs.Model("r")
    m.import_cad(_twin())
    V = m.geometry.volume()
    sel = m.features.holes() if which == "both" else m.features.holes().nearest((5, 0, 10))
    with pytest.raises(OperationError, match=what):
        m.resize_holes(sel, dia)
    assert m.geometry.volume() == V and len(m.features.holes()) == 2


def test_a_cross_drilled_hole_can_still_be_resized():
    p = bd.Box(60, 40, 30, align=C) - bd.Cylinder(4, 80) - bd.Pos(0, 0, 15) * bd.Rot(0, 90, 0) * bd.Cylinder(3, 80)
    m = gs.Model("x")
    m.import_cad(p)
    m.resize_holes(m.features.holes(diameter="6 mm"), "5 mm")
    assert any(abs(h.diameter - 5) < 1e-6 for h in m.features.holes())


# ---- automation: what the recorded run kept is never removed silently -----------------------------------

def _housing(pins=((-40, 25, 2.5), (40, 25, 2.5)), vent=(0, 0, 2.0)):
    p = bd.Box(120, 80, 20, align=C)
    for x, y, d in pins:
        p = p - bd.Pos(x, y, 0) * bd.Cylinder(d / 2, 60)
    for x, y in ((-40, -25), (40, -25)):
        p = p - bd.Pos(x, y, 0) * bd.Cylinder(4.5, 60)
    if vent:
        p = p - bd.Pos(vent[0], vent[1], 0) * bd.Cylinder(vent[2] / 2, 60)
    return p


def _pinned():
    m = gs.Model("h")
    m.import_cad(_housing())
    m.patches.add("pins", m.features.holes(diameter="2.5 mm").faces)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m.make_mesh_ready("6 mm")  # the pins stay (patch), the Ø2 vent goes
    return m


@pytest.mark.parametrize("rev", ["one_pin_2.4", "pin_and_vent_swap"])
def test_a_kept_feature_its_patch_no_longer_covers_stops_replay_and_script(tmp_path, rev):
    m = _pinned()
    script = tmp_path / "prep.py"
    m.save_script(script)
    new = _housing(pins=((-40, 25, 2.5), (40, 25, 2.4)), vent=(0, 0, 2.5 if "vent" in rev else 2.0))
    f = _step(tmp_path, new, rev)
    with pytest.raises(RevisionError, match="kept would be removed"):
        m.replace_geometry(str(f))
    p = subprocess.run([sys.executable, str(script), str(f)], capture_output=True, text=True)
    assert p.returncode == 3 and "kept would be removed" in p.stderr
    p = subprocess.run([sys.executable, str(script), str(f), "--allow-lost"], capture_output=True, text=True)
    assert p.returncode == 0, p.stderr[-400:]
    with pytest.warns(gs.RevisionLost):
        m.replace_geometry(str(f), allow_lost=True)


def test_a_query_patch_that_moved_onto_another_feature_is_reported_by_the_script(tmp_path):
    m = _pinned()
    script = tmp_path / "prep.py"
    m.save_script(script)
    f = _step(tmp_path, _housing(pins=((-40, 25, 2.5), (20, 25, 2.5))), "moved_pin")
    p = subprocess.run([sys.executable, str(script), str(f)], capture_output=True, text=True)
    assert p.returncode == 0 and "1 recorded face(s) no longer selected" in p.stderr
    with pytest.warns(gs.RevisionWarning, match="1 changed"):
        m.replace_geometry(str(f))


def test_a_lost_keep_pick_stops_the_replay_and_the_script(tmp_path):
    def part(sx=30.0):
        return bd.Box(140, 80, 10, align=C) - bd.Pos(sx, 0, 0) * bd.Cylinder(1.5, 40) - \
            bd.Pos(-55, 25, 0) * bd.Cylinder(4.5, 40)

    m = gs.Model("k")
    m.import_cad(part())
    m.make_mesh_ready("8 mm", keep=m.features.holes().nearest((30, 0, 5)))
    script = tmp_path / "prep.py"
    m.save_script(script)
    f = _step(tmp_path, part(sx=35.0), "sensor_moved5")
    with pytest.raises(RevisionError, match="keep="):
        m.replace_geometry(str(f))
    p = subprocess.run([sys.executable, str(script), str(f)], capture_output=True, text=True)
    assert p.returncode == 3 and "keep=" in p.stderr


# ---- automation: moved parts with two edits ------------------------------------------------------------

def _tmount(L=120, bolt=9.0):
    p = bd.Box(L, 80, 10, align=C) + bd.Pos(-L / 2 + 6, 0, 10) * bd.Box(12, 80, 50, align=C)
    for x, y in ((20, -25), (20, 25)):
        p = p - bd.Pos(x, y, 0) * bd.Cylinder(bolt / 2, 60)
    p = p - bd.Pos(45, 0, 0) * bd.Cylinder(4, 60)
    for y in (-20, 20):
        p = p - bd.Pos(-L / 2, y, 40) * bd.Rot(0, 90, 0) * bd.Cylinder(3.3, 60)
    return p


def test_a_part_moved_made_longer_and_redrilled_is_placed():
    m = gs.Model("t")
    m.import_cad(_tmount())
    m.patches.add("side", m.features.holes(diameter="6.6 mm").nearest((-55, 20, 40)).faces)
    m.patches.add("vent", m.features.holes(diameter="8 mm").faces)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        rep = m.replace_geometry(MOVE * _tmount(L=140, bolt=10))
    assert any("moved rigidly" in i for i in rep["vent"]["info"])
    assert rep["vent"]["status"] in ("ok", "changed") and rep["side"]["status"] in ("ok", "changed")
    v = (MOVE * bd.Pos(45, 0, 5)).position
    c = m.geometry.face_table.centroid[np.asarray(m.patches["vent"].ids, int) - 1].mean(axis=0)
    assert np.linalg.norm(c - [v.X, v.Y, v.Z]) < 1e-6


# ---- ease of use ---------------------------------------------------------------------------------------

def _broken(top, bottom, kind="C"):
    p = bd.Box(60, 40, 10, align=C) - bd.Cylinder(4, 40)
    for z, size in ((10, top), (0, bottom)):
        e = [x for x in p.edges() if x.geom_type == bd.GeomType.CIRCLE and abs(x.center().Z - z) < 1e-6]
        p = bd.chamfer(e, size) if kind == "C" else bd.fillet(e, size)
    return [h.callout for h in gs.Model("e").import_cad(p).features.holes()]


def test_unequal_edge_breaks_are_called_out_per_end():
    assert _broken(0.5, 0.8) == ["Ø8 THRU, C0.5 entry, C0.8 exit"]
    assert _broken(0.5, 0.5) == ["Ø8 THRU, C0.5 both ends"]
    assert _broken(0.8, 0.5, "R") == ["Ø8 THRU, R0.8 entry, R0.5 exit"]


def test_a_shallow_spotface_is_a_mesh_blocker_and_is_removed():
    s = bd.Box(60, 40, 10, align=C) - bd.Cylinder(4.5, 40) - bd.Pos(0, 0, 9.5) * bd.Cylinder(8, 5, align=C)
    m = gs.Model("s")
    m.import_cad(s)
    assert [x.callout for x in m.features.mesh_blockers("6 mm")["spotfaces"]] == ["SPOTFACE Ø16 x 0.5 DEEP (on Ø9)"]
    r = m.make_mesh_ready("6 mm")
    assert [h.callout for h in m.features.holes()] == ["Ø9 THRU"]
    assert m.geometry.volume() == pytest.approx(60 * 40 * 10 - np.pi * 4.5 ** 2 * 10, rel=1e-9)
    assert "removed 1: SPOTFACE" in str(r)


def test_an_operation_result_prints_readably():
    p = bd.Box(100, 60, 10, align=C) - bd.Compound([bd.Pos(x, 0, 0) * bd.Cylinder(1, 30) for x in (-30, 0, 30)])
    m = gs.Model("x")
    m.import_cad(p)
    text = str(m.make_mesh_ready("6 mm"))
    assert text.startswith("make_mesh_ready: faces 9 -> 6") and "removed 3: 3x Ø2 THRU" in text
    assert repr(m.make_mesh_ready("6 mm", dry_run=True)).startswith("<OpResult make_mesh_ready dry run")


# ---- scalability: pocket corners (tori) no longer slow the tables --------------------------------------

def test_torus_boxes_contain_the_exact_box_and_the_part_box_is_tight():
    from gusset.core.geometry.shape import _bbox

    pk = bd.Box(36, 36, 17, align=C)
    pk = pk.fillet(4, [e for e in pk.edges() if abs(e.tangent_at(0.5).Z) > 0.99])
    pk = pk.fillet(1.0, [e for e in pk.edges() if abs(e.center().Z) < 1e-6])
    p = bd.Box(84, 84, 14.5, align=C) - bd.Compound([bd.Pos(x, y, 2.5) * pk for x in (-20, 20) for y in (-20, 20)])
    g = gs.Model("w").import_cad(bd.Rot(20, 35, 50) * p)
    ft = g.face_table
    tori = [i for i in range(1, g.n_faces + 1) if ft.type[i - 1] == "torus"]
    assert tori
    for i in tori:
        ex = _bbox(g.shape_of("face", i))
        assert np.all(ft.bbox[i - 1][:3] <= ex[:3] + 1e-7) and np.all(ft.bbox[i - 1][3:] >= ex[3:] - 1e-7)
        assert np.max(np.abs(ft.bbox[i - 1] - ex)) < 0.01
    assert np.allclose(g.bounding_box(), _bbox(g.shape), atol=0.01)
