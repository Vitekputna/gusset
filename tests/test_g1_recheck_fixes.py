"""Regression tests for the independent G1 re-check (silent-wrong cases and the move crash)."""
import numpy as np
import pytest

import gusset as gs

bd = pytest.importorskip("build123d")
MIN = (bd.Align.MIN,) * 3
C = (bd.Align.CENTER, bd.Align.CENTER, bd.Align.MIN)


def _step(tmp_path, shape, name):
    p = tmp_path / f"{name}.step"
    bd.export_step(shape, str(p))
    return p


def _plate(holes):
    part = bd.Box(120, 80, 6, align=MIN)
    for x, y in holes:
        part -= bd.Pos(x, y, 0) * bd.Cylinder(3, 6, align=C)
    return part


def test_heal_keeps_attribute_boundary_on_identical_revision(tmp_path):
    src = _step(tmp_path, _plate([(30, 40)]), "a")
    m = gs.Model()
    g = m.import_cad(src)
    bottom = g.faces.where(z=0)
    m.patches.add("bottom", bottom)
    res = m.imprint_pad(bottom, center=(80, 40, 0), size=(20, 10))
    m.attributes.set("pressure", res.pad, 2.0)
    m.heal()
    n, pad_faces = m.geometry.n_faces, set(m.attributes.values("pressure"))
    rep = m.replace_geometry(src)
    assert m.geometry.n_faces == n
    assert set(m.attributes.values("pressure")) == pad_faces
    assert rep["attribute:pressure"]["status"] == "ok"
    assert sum(m.geometry.face_table.area[np.array(sorted(pad_faces)) - 1]) == pytest.approx(200)


def test_small_bodies_in_big_assembly_reordered(tmp_path):
    pin = bd.Pos(0, 0, 0) * bd.Cylinder(2, 20, align=C)
    sleeve = bd.Pos(0, 0, 0) * (bd.Cylinder(2.5, 20, align=C) - bd.Cylinder(2.01, 20, align=C))
    far = bd.Pos(3000, 0, 0) * bd.Box(10, 10, 10)
    m = gs.Model()
    g = m.import_cad(_step(tmp_path, bd.Compound([pin, sleeve, far]), "a"))
    vols = g.solid_volumes()
    pin_id = int(np.flatnonzero(np.isclose(vols, np.pi * 4 * 20))[0]) + 1
    m.domains.add("pin", g.select("solid", [pin_id]))
    m.add_set("pin_set", g.select("solid", [pin_id]))
    rep = m.replace_geometry(_step(tmp_path, bd.Compound([far, sleeve, pin]), "b"))
    for key, sel in (("domain:pin", m.domains["pin"]), ("set:pin_set", m.sets["pin_set"])):
        assert rep[key]["status"] == "ok"
        assert m.geometry.solid_volumes()[sel.one() - 1] == pytest.approx(np.pi * 4 * 20, rel=1e-6)


def test_removed_hole_does_not_jump_to_neighbour_on_big_plate(tmp_path):
    big = lambda holes: _plate([]) if False else (  # noqa: E731
        bd.Box(1500, 1000, 6, align=MIN) - bd.Compound([bd.Pos(x, y, 0) * bd.Cylinder(3, 6, align=C)
                                                        for x, y in holes]))
    m = gs.Model()
    g = m.import_cad(_step(tmp_path, big([(700, 500), (707.6, 500)]), "a"))
    a = g.faces.where(type="cylinder").nearest((697, 500, 3))
    m.patches.add("vent_a", g.select("face", a.ids))
    rep = m.replace_geometry(_step(tmp_path, big([(707.6, 500)]), "b"))
    assert rep["vent_a"]["status"] == "lost"


def test_move_then_more_patches_replays(ref):
    m = gs.Model()
    g = m.import_cad(ref("bracket").path)
    m.patches.add("bolts", g.faces.where(type="cylinder", radius=3.3))
    m.patches.add("rest", m.patches.unassigned())
    res = m.imprint_washers(m.patches["bolts"], outer_radius=6)
    m.patches.add("washers", res.washers, move=True)
    m.patches.add("top", m.geometry.face_at((40, 25, 6)), move=True)
    assert m.patches.check().ok
    rep = m.replace_geometry(ref("bracket").path)
    assert all(v["status"] == "ok" for v in rep.values()), rep
    assert m.patches.check().ok


def test_set_and_attribute_queries_rerun(tmp_path):
    m = gs.Model()
    g = m.import_cad(_step(tmp_path, _plate([(20, 20), (40, 20), (60, 20), (80, 20)]), "a"))
    holes = g.faces.where(type="cylinder")
    m.add_set("holes", holes)
    m.attributes.set("t", holes, 1.5)
    rep = m.replace_geometry(_step(tmp_path, _plate([(20, 20), (40, 20), (60, 20), (80, 20),
                                                     (20, 60), (40, 60)]), "b"))
    assert len(m.sets["holes"]) == 6 and len(m.attributes.values("t")) == 6
    assert rep["set:holes"]["status"] == "changed" and rep["attribute:t"]["status"] == "changed"


def test_empty_unassigned_patch_is_not_lost(ref):
    m = gs.Model()
    g = m.import_cad(ref("bracket").path)
    m.patches.add("all", g.faces)
    m.patches.add("rest", m.patches.unassigned())  # empty
    rep = m.replace_geometry(ref("bracket").path)
    assert rep["rest"]["status"] == "ok"


def test_transform_applies_to_coordinate_recipes(tmp_path):
    a = bd.Box(50, 30, 10, align=MIN)
    m = gs.Model()
    g = m.import_cad(_step(tmp_path, a, "a"))
    m.patches.add("top", g.face_at((25, 15, 10)))
    T = np.eye(4)
    T[:3, 3] = [100, 0, 0]
    rep = m.replace_geometry(_step(tmp_path, bd.Pos(100, 0, 0) * a, "b"), transform=T)
    assert rep["top"]["status"] == "ok"
    assert m.geometry.face_table.centroid[m.patches["top"].one() - 1] == pytest.approx([125, 15, 10])


def test_replay_follows_script_order(ref):
    m = gs.Model()
    g = m.import_cad(ref("bracket").path)
    m.patches.add("bolts", g.faces.where(type="cylinder", radius=3.3))
    m.attributes.set("t_free", m.patches.unassigned(), 2.0)  # remainder *before* the next patch
    m.patches.add("bottom", g.faces.where(z=0))
    n = len(m.attributes.values("t_free"))
    rep = m.replace_geometry(ref("bracket").path)
    assert rep["attribute:t_free"]["status"] == "ok" and len(m.attributes.values("t_free")) == n


def test_attribute_values_keep_types_and_direct_set_assignment(tmp_path, ref):
    from gusset.core.units import ureg

    m = gs.Model()
    g = m.import_cad(ref("plate_with_holes").path)
    holes = g.faces.where(type="cylinder")
    m.attributes.set("q", holes, ureg().Quantity(2.0, "mm"))
    m.attributes.set("tup", holes, (1.0, 2.0))
    m.sets["holes"] = holes  # direct assignment records the definition like add_set
    m2 = gs.Model.load(m.save(tmp_path / "t.gus"))
    v = next(iter(m2.attributes.values("q").values()))
    assert hasattr(v, "units") and v.magnitude == 2.0
    assert next(iter(m2.attributes.values("tup").values())) == (1.0, 2.0)
    assert m2._set_defs["holes"]["recipe"] is not None
