"""Fixes for the P4 verification (9.5 / 9 / 9.5 / 9.5): the reviewer's last acceptance tests."""
import sys
import time
import warnings

import numpy as np
import pytest

import gusset as gs
from gusset.core import ops
from gusset.core.features import match_feature

bd = pytest.importorskip("build123d")
C = (bd.Align.CENTER, bd.Align.CENTER, bd.Align.MIN)


def _plate(holes):
    """300 x 300 x 5 plate with through holes [(x, r), ...] on the y = 0 line."""
    p = bd.Box(300, 300, 5, align=C)
    for x, r in holes:
        p -= bd.Pos(x, 0, 0) * bd.Cylinder(r, 20)
    return p


ROW = [(-20, 3), (-10, 3), (0, 3), (10, 3), (20, 3)]


# ---- moved vs gone: one rule, the recorded feature's own size -------------------------------------

def test_a_d6_hole_moved_3mm_is_changed_and_the_note_quotes_its_size():
    m = gs.Model("e")
    m.import_cad(_plate(ROW))
    m.patches.add("end_bolt", m.features.holes().nearest((20, 0, 2.5)).faces)
    rep = m.replace_geometry(_plate(ROW[:4] + [(23.1, 3)]))
    assert rep["end_bolt"]["status"] != "lost"
    assert any("moved by 3.1" in i for i in rep["end_bolt"]["info"])


def test_gone_is_judged_by_the_recorded_hole_not_by_a_big_neighbour():
    # the recorded Ø6 is deleted; the nearest hole left is a Ø16 12 mm away. Judged by the neighbour's
    # size (old rule) it would be "the same hole, moved"; judged by the recorded Ø6 it is gone.
    m = gs.Model("e")
    m.import_cad(_plate([(-20, 3), (-10, 3), (0, 3), (20, 3), (32, 8)]))
    m.patches.add("end_bolt", m.features.holes(diameter="6 mm").nearest((20, 0, 2.5)).faces)
    rep = m.replace_geometry(_plate([(-20, 3), (-10, 3), (0, 3), (32, 8)]), allow_lost=True)
    assert rep["end_bolt"]["status"] == "lost"
    assert "Ø6" in " ".join(rep["end_bolt"].get("notes", []) + rep["end_bolt"].get("info", []))


def test_match_feature_limits():
    g = gs.Model("m").import_cad(_plate(ROW[:4] + [(23.1, 3)]))
    f, d = match_feature(g, "holes", {}, (20, 0, 2.5), recorded_size=3.0)
    assert f is not None and d == pytest.approx(3.1, abs=1e-6)
    f, why = match_feature(g, "holes", {}, (20, 0, 2.5), recorded_size=1.0)  # a Ø2 cannot move 3.1 mm
    assert f is None and "Ø2" in why
    f, why = match_feature(g, "holes", {}, (5, 0, 2.5), recorded_size=10.0)  # halfway between two
    assert f is None and "ambiguous" in why
    f, why = match_feature(g, "holes", {}, (20, 0, 2.5), max_shift=1.0)
    assert f is None and "max_shift" in why


# ---- picked holes: the generated script and the revision replay do the same thing -----------------

def _run_script(code, path):
    ns, argv = {}, sys.argv
    sys.argv = ["prep.py", str(path)]
    try:
        exec(compile(code, "prep.py", "exec"), ns)
    finally:
        sys.argv = argv
    return ns["m"]


def test_script_and_replay_agree_on_a_deleted_picked_hole(tmp_path):
    src, rev = tmp_path / "a.step", tmp_path / "b.step"
    bd.export_step(_plate(ROW), str(src))
    bd.export_step(_plate(ROW[:4]), str(rev))  # the picked end hole is gone, the other picked one stays
    m = gs.Model("p")
    g = m.import_cad(str(src))
    H = m.features.holes()
    picked = [H.nearest((0, 0, 2.5)), H.nearest((20, 0, 2.5))]
    m.fill_holes(g.select("face", sorted(int(f) for h in picked for f in h.faces.ids)))
    code = m.to_script(str(src))
    assert "holes_at(X([(" in code and "sizes=[3, 3]" in code
    with pytest.warns(UserWarning, match="gone"):
        m.replace_geometry(str(rev), allow_lost=True)
    replayed = len(m.features.holes())
    with pytest.warns(UserWarning, match="gone"):
        scripted = len(_run_script(code, rev).features.holes())
    assert replayed == scripted == 3  # 4 holes on the revision, the one picked hole left is filled


def test_holes_at_sizes_and_missing():
    g = gs.Model("h").import_cad(_plate(ROW[:4] + [(22, 3)]))
    assert len(g.features.holes_at([(20, 0, 2.5), (0, 0, 2.5)], sizes=[3, 3])) == 2
    with pytest.warns(UserWarning, match="gone"):
        assert len(g.features.holes_at([(20, 0, 2.5)], sizes=[0.5])) == 0
    with pytest.raises(ValueError, match="gone"):
        g.features.holes_at([(60, 0, 2.5)], missing="raise")
    with pytest.raises(ValueError, match="missing must be"):
        g.features.holes_at([(20, 0, 2.5)], missing="skip")


# ---- the hole count matches the chart -------------------------------------------------------------

def test_drillings_and_the_chart_count_the_same():
    blk = bd.Box(40, 40, 20, align=C) - bd.Pos(0, 0, 10) * bd.Cylinder(4, 40)
    blk -= bd.Pos(0, 0, 10) * (bd.Rot(0, 90, 0) * bd.Cylinder(3, 60))
    H = gs.Model("c").import_cad(blk).features.holes()
    rows = H.table("rows")
    assert len(H) == 3 and len(H.drillings) == 2 == sum(r["qty"] for r in rows)
    assert "3 segments in 2 drillings" in repr(H)


# ---- a connected blend network on a big part: boxed, not whole-part OCC ---------------------------

def _grid_on_ribbed_plate(size, pitch):
    p = bd.Box(size, size, 3, align=C)
    xs = [x for x in np.arange(-size / 2 + 10, size / 2 - 9, pitch) if abs(x) > 60]
    p += bd.Compound([bd.Pos(float(x), 0, 3) * bd.Box(2, size, 10, align=C) for x in xs])
    p += bd.Compound([bd.Pos(x, 0, 3) * bd.Box(2, 100, 12, align=C) for x in (-40, -20, 0, 20, 40)]
                     + [bd.Pos(0, y, 3) * bd.Box(100, 2, 12, align=C) for y in (-40, -20, 0, 20, 40)])
    edges = [e for e in p.edges() if abs(e.center().Z - 3) < 1e-6
             and abs(e.center().X) <= 51 and abs(e.center().Y) <= 51]
    return bd.fillet(edges, 1.0)


@pytest.mark.slow
def test_one_blend_network_on_a_big_part_is_cut_out_and_matches_occ():
    g = gs.Model("net").import_cad(_grid_on_ribbed_plate(1800, 10))
    assert g.n_faces >= 500
    F = g.features.fillets(max_radius=1.5)
    t = time.perf_counter()
    r = ops.defeature(g, F.faces)
    t_box = time.perf_counter() - t
    t = time.perf_counter()
    ref = ops.defeature(g, F.faces, method="occ")
    t_occ = time.perf_counter() - t
    assert r.report["method"] == "occ (boxed)"
    assert r.geometry.n_faces == ref.geometry.n_faces
    assert r.geometry.volume() == pytest.approx(ref.geometry.volume(), rel=1e-6)
    assert t_box < t_occ


def test_a_small_part_keeps_whole_part_occ_for_one_region():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        g = gs.Model("net").import_cad(_grid_on_ribbed_plate(300, 20))
    assert g.n_faces < 500
    r = ops.defeature(g, g.features.fillets(max_radius=1.5).faces)
    assert r.report["method"] == "occ"


# ---- automation: an unattended batch always ends ---------------------------------------------------

def test_batch_has_a_default_per_part_timeout(tmp_path, monkeypatch):
    from gusset import batch

    def _hang(m):  # a local function travels by value to the worker
        time.sleep(120)

    bd.export_step(_plate(ROW[:1]), str(tmp_path / "part.step"))
    monkeypatch.setattr(batch, "AUTO_TIMEOUT", 4.0)
    s = batch.run(_hang, [tmp_path / "part.step"], tmp_path / "o", save=False)  # no timeout= given
    assert s["reports"][0]["status"] == "timeout" and s["failed"]
    with pytest.raises(ValueError, match="timeout must be"):
        batch.run(_hang, [tmp_path / "part.step"], tmp_path / "o2", timeout="never")
