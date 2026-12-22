import numpy as np
import pytest

import gusset as gs
from gusset.core.history import HistoryMap
from gusset.core.ops import match_revisions


@pytest.fixture()
def bracket_model(ref):
    m = gs.Model("bracket")
    geo = m.import_cad(ref("bracket").path)
    f = geo.faces
    m.patches.add("bolts", f.where(type="cylinder", radius=3.3))
    m.patches.add("pin", f.where(type="cylinder", radius=5.0, axis=(1, 0, 0)))
    m.patches.add("bend", f.where(type="cylinder", axis=(0, 1, 0)))
    m.patches.add("support", geo.face_at((40, 25, 0)))
    m.patches.add("back", geo.face_at((0, 25, 10)))
    return m


def test_check_reports_unassigned_overlap_empty(bracket_model):
    m = bracket_model
    rep = m.patches.check()
    assert not rep.ok and len(rep.unassigned) == m.geometry.n_faces - 8
    m.patches.add("free", m.patches.unassigned())
    assert m.patches.check().ok
    m.patches.add("dup", m.geometry.face_at((40, 25, 0)))
    rep = m.patches.check()
    assert list(rep.overlaps.values())[0] == ["support", "dup"]
    m.patches.remove("dup")
    m.patches.add("nothing", m.geometry.faces.where(type="torus"))
    assert m.patches.check().empty == ["nothing"]


def test_move_and_stale_selection(bracket_model):
    m = bracket_model
    m.patches.add("free", m.patches.unassigned())
    top = m.geometry.face_at((40, 25, 6))
    m.patches.add("top", top, move=True)
    assert m.patches.check().ok
    old_sel = m.patches["bolts"]
    m.imprint_washers(old_sel, outer_radius="6 mm")
    with pytest.raises(ValueError, match="older geometry revision"):
        m.patches.add("x", old_sel)


def test_washers_imprint(bracket_model, ref):
    m = bracket_model
    m.patches.add("free", m.patches.unassigned())
    n0 = m.geometry.n_faces
    res = m.imprint_washers(m.patches["bolts"], outer_radius="6 mm")
    assert len(res.washers) == 8  # 4 through-holes x top and bottom
    assert m.geometry.n_faces == n0 + 8
    assert m.geometry.volume() == pytest.approx(ref("bracket").meta["volume"], rel=1e-9)
    ft = m.geometry.face_table
    np.testing.assert_allclose(ft.area[res.washers.ids - 1], np.pi * (6**2 - 3.3**2), rtol=1e-6)
    # patches carried through history: split faces stay in their patch, nothing unassigned
    assert m.patches.check().ok
    assert len(m.patches["support"]) == 5  # bottom face split into plate + 4 annuli
    m.patches.add("washers", res.washers, move=True)
    assert m.patches.check().ok and len(m.patches["support"]) == 1
    op = m.history[-1]
    assert op.name == "imprint_washers" and op.maps["face"].n_new == m.geometry.n_faces


def test_pad_imprint_planar_and_curved(ref):
    m = gs.Model()
    geo = m.import_cad(ref("plate_with_holes").path)
    top = geo.face_at((10, 30, 5))
    res = m.imprint_pad(top, center=(10, 30, 5), size=("10 mm", "6 mm"))
    assert len(res.pad) == 1
    assert m.geometry.face_table.area[res.pad.one() - 1] == pytest.approx(60.0, rel=1e-6)
    m2 = gs.Model()
    g2 = m2.import_cad(ref("flanged_nozzle").path)
    outer = g2.faces.where(type="cylinder", radius=34.0)
    res2 = m2.imprint_pad(outer, center=(0, 34, 13.6), radius="3 mm")  # clear of seam and flange
    assert len(res2.pad) == 1
    a = m2.geometry.face_table.area[res2.pad.one() - 1]
    assert a == pytest.approx(np.pi * 9, rel=0.02)
    assert m2.geometry.volume() == pytest.approx(g2.volume(), rel=1e-4)  # GProp integration noise


def test_attributes_follow_history(bracket_model):
    m = bracket_model
    m.attributes.set("thickness", m.patches["support"], 6.0)
    m.imprint_washers(m.patches["bolts"], outer_radius="6 mm")
    vals = m.attributes.values("thickness")
    assert len(vals) == 5 and set(vals.values()) == {6.0}


def test_heal_unifies_coplanar_faces():
    import build123d as bd

    MIN = (bd.Align.MIN,) * 3
    part = bd.Box(10, 10, 5, align=MIN) + bd.Pos(10, 0, 0) * bd.Box(10, 10, 5, align=MIN)
    m = gs.Model()
    m.import_cad(bd.Compound([part]))
    n0 = m.geometry.n_faces
    m.patches.add("all", m.geometry.faces)
    res = m.heal()
    assert m.geometry.n_faces <= n0
    assert res.report["faces_after"] == m.geometry.n_faces
    assert len(m.patches["all"]) == m.geometry.n_faces and m.patches.check().ok


def test_revision_change_flags_never_drops(bracket_model, ref):
    m = bracket_model
    m.patches.add("free", m.patches.unassigned())
    res = m.imprint_washers(m.patches["bolts"], outer_radius="6 mm")
    m.patches.add("washers", res.washers, move=True)
    before = {k: len(v) for k, v in m.patches.items()}
    rep = m.replace_geometry(ref("bracket", rev="B").path)
    # every patch is still there; changed ones are flagged with notes
    assert set(rep) == set(before)
    assert rep["support"]["status"] == "ok"
    assert rep["back"]["status"] == "changed" and "area" in rep["back"]["notes"][0]  # (a picked face that lost area)
    assert rep["bolts"]["status"] == "changed"  # holes moved
    assert rep["pin"]["status"] == "changed" and len(m.patches["pin"]) == 2  # second hole
    assert rep["bend"]["status"] == "changed"  # R5 -> R6
    for name, info in rep.items():
        if info["status"] != "ok":
            assert info["notes"], name
    assert rep["washers"]["status"] == "changed"  # they moved with the holes
    check = m.patches.check()
    assert not check.overlaps and set(check.flagged) == {"bolts", "pin", "bend", "washers", "back"}
    assert len(m.patches["washers"]) == 8
    m.patches.acknowledge()
    assert m.patches.check().ok


def test_revision_same_file_is_clean(bracket_model, ref):
    m = bracket_model
    m.patches.add("free", m.patches.unassigned())
    rep = m.replace_geometry(ref("bracket").path)
    assert all(v["status"] == "ok" for v in rep.values())
    assert m.patches.check().ok


def test_picked_patch_lost_is_flagged(ref):
    m = gs.Model()
    geo = m.import_cad(ref("bracket").path)
    pin = geo.faces.where(type="cylinder", radius=5.0, axis=(1, 0, 0))
    m.patches.add("picked", geo.select("face", pin.ids))  # explicit ids, no recipe
    rep = m.replace_geometry(ref("bracket", rev="B").path)
    assert rep["picked"]["status"] == "lost" and rep["picked"]["notes"]


def test_match_revisions_identity(ref):
    a = gs.Geometry.from_step(ref("flanged_nozzle").path)
    b = gs.Geometry.from_step(ref("flanged_nozzle").path)
    maps = match_revisions(a, b)
    assert maps["face"].modified == {i: [i] for i in range(1, a.n_faces + 1)}


def test_history_map_compose_and_json():
    a = HistoryMap("face", 3, 4, {1: [1], 2: [2, 3]}, {}, {3})
    b = HistoryMap("face", 4, 4, {1: [1], 2: [2], 3: [4]}, {2: [3]}, {4})
    c = a.compose(b)
    assert c.modified == {1: [1], 2: [2, 4]} and c.generated == {2: [3]} and c.deleted == {3}
    assert HistoryMap.from_dict(c.to_dict()).modified == c.modified


def test_save_load_keeps_history(bracket_model, tmp_path):
    m = bracket_model
    m.imprint_washers(m.patches["bolts"], outer_radius="6 mm")
    m2 = gs.Model.load(m.save(tmp_path / "b.gus"))
    assert [op.name for op in m2.history] == [op.name for op in m.history]
    assert m2.history[-1].maps["face"].n_new == m.geometry.n_faces
