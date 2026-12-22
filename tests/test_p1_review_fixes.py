"""Regression tests for defects found in the independent P1 patches/history review."""
import numpy as np
import pytest

import gusset as gs
from gusset.core.model import RevisionError
from gusset.core.ops import OperationError

bd = pytest.importorskip("build123d")
MIN = (bd.Align.MIN,) * 3
C = (bd.Align.CENTER, bd.Align.CENTER, bd.Align.MIN)


def _step(tmp_path, shape, name):
    p = tmp_path / f"{name}.step"
    bd.export_step(shape, str(p))
    return p


def test_sets_and_attributes_survive_identical_swap(ref):
    m = gs.Model()
    g = m.import_cad(ref("plate_with_holes").path)
    holes = g.faces.where(type="cylinder", radius=4)
    m.add_set("holes", holes)
    m.attributes.set("t", g.faces.where(z=5), 5.0)
    m.imprint_washers(holes, outer_radius=6)
    before_set = m.sets["holes"].ids.copy()
    before_attr = m.attributes.values("t")
    rep = m.replace_geometry(ref("plate_with_holes").path)
    assert rep["set:holes"]["status"] == "ok" and rep["attribute:t"]["status"] == "ok"
    np.testing.assert_array_equal(m.sets["holes"].ids, before_set)
    assert m.attributes.values("t") == before_attr
    assert set(m.geometry.face_table.type[np.array(list(before_attr)) - 1]) == {"plane"}


def test_body_order_swap_does_not_swap_faces(tmp_path):
    a = bd.Box(10, 10, 10, align=MIN)
    b = bd.Pos(0, 0, 10) * bd.Box(10, 10, 10, align=MIN)  # touching contact pair
    m = gs.Model()
    g = m.import_cad(_step(tmp_path, bd.Compound([a, b]), "ab"))
    a_top = g.select("face", [f for f in g.face_at((5, 5, 10)).ids
                              if g.face_table.normal[f - 1][2] > 0])
    m.patches.add("a_top", a_top)
    m.domains.add("a", g.solid_at((5, 5, 5)))
    rep = m.replace_geometry(_step(tmp_path, bd.Compound([b, a]), "ba"))
    f = m.patches["a_top"].one()
    assert rep["a_top"]["status"] == "ok" and m.geometry.face_table.normal[f - 1][2] > 0.99
    s = m.domains["a"].one()
    assert rep["domain:a"]["status"] == "ok"
    assert m.geometry.solid_volumes()[s - 1] == pytest.approx(1000) and \
        len(m.geometry.solid_at((5, 5, 5)) & m.domains["a"]) == 1


def test_split_face_partial_selection_is_flagged(tmp_path):
    a = bd.Box(60, 40, 10, align=MIN)
    b = a + bd.Pos(28, 0, 10) * bd.Box(4, 40, 3, align=MIN)  # rib splits the top face in two
    m = gs.Model()
    g = m.import_cad(_step(tmp_path, a, "a"))
    m.patches.add("top_pick", g.face_at((10, 20, 10)))
    m.patches.add("top_query", g.faces.where(normal=(0, 0, 1), z=10))
    rep = m.replace_geometry(_step(tmp_path, b, "b"))
    assert rep["top_pick"]["status"] == "changed"
    assert len(m.patches["top_query"]) == 2


def test_exact_match_checks_radius(tmp_path):
    a = bd.Box(60, 40, 10, align=MIN) - bd.Pos(30, 20, 0) * bd.Cylinder(3, 10, align=C)
    b = bd.Box(60, 40, 10, align=MIN) - bd.Pos(30, 20, 0) * bd.Cylinder(5, 10, align=C)
    m = gs.Model()
    g = m.import_cad(_step(tmp_path, a, "a"))
    m.patches.add("hole", g.select("face", g.faces.where(type="cylinder").ids))
    rep = m.replace_geometry(_step(tmp_path, b, "b"))
    assert rep["hole"]["status"] == "lost"


def test_replace_is_transactional_and_dry_run(ref, tmp_path, monkeypatch):
    m = gs.Model()
    g = m.import_cad(ref("bracket").path)
    m.patches.add("bolts", g.faces.where(type="cylinder", radius=3.3))
    m.imprint_washers(m.patches["bolts"], outer_radius=6)
    n_faces, n_ops = m.geometry.n_faces, len(m._ops)
    no_holes = bd.Box(80, 50, 6, align=MIN) + bd.Box(6, 50, 46, align=MIN)
    with pytest.warns(UserWarning, match="matched nothing"):  # no bolt holes: the washer step is a no-op
        rep = m.replace_geometry(_step(tmp_path, no_holes, "noholes"), dry_run=True)
    assert rep["bolts"]["status"] == "lost" and m.geometry.n_faces == n_faces

    def fails(*a, **k):
        raise RuntimeError("OCC failed")

    monkeypatch.setattr(gs.Model, "imprint_washers", fails)
    with pytest.raises(RevisionError, match="imprint_washers"):
        m.replace_geometry(ref("bracket", rev="B").path)
    monkeypatch.undo()
    assert m.geometry.n_faces == n_faces and len(m._ops) == n_ops and len(m.patches["bolts"]) == 4
    rep = m.replace_geometry(ref("bracket", rev="B").path, dry_run=True)
    assert rep["bolts"]["status"] == "changed" and m.geometry.n_faces == n_faces


def test_washer_classification_edge_cases():
    part = bd.Box(60, 30, 6, align=MIN)
    for x in (20, 28):  # overlapping washers
        part -= bd.Pos(x, 15, 0) * bd.Cylinder(3, 6, align=C)
    part -= bd.Pos(48, 15, 2) * bd.Cylinder(3, 4, align=C)  # blind hole from the top
    m = gs.Model()
    g = m.import_cad(part)
    res = m.imprint_washers(g.faces.where(type="cylinder"), outer_radius=6)
    ft = m.geometry.face_table
    top = [int(f) for f in res.washers.ids if ft.point[f - 1][2] > 5]
    union = 2 * np.pi * 36 - (2 * 36 * np.arccos(4 / 6) - 4 * np.sqrt(4 * 36 - 64))  # two discs, 8 apart
    holes_area = 3 * np.pi * 9  # three hole openings on the top
    assert sum(ft.area[np.array(top) - 1]) == pytest.approx(union + np.pi * 36 - holes_area, rel=1e-6)
    assert not any(abs(ft.point[f - 1][2] - 2) < 1e-6 for f in res.washers.ids)  # blind floor excluded
    boss = bd.Box(60, 60, 5, align=MIN) + bd.Pos(30, 30, 5) * bd.Cylinder(8, 5, align=C)
    m2 = gs.Model()
    g2 = m2.import_cad(boss)
    with pytest.raises(OperationError, match="not a hole"):
        m2.imprint_washers(g2.faces.where(type="cylinder"), outer_radius=12)


def test_pad_seam_edge_and_empty():
    cyl = bd.Cylinder(30, 60, align=C)
    m = gs.Model()
    g = m.import_cad(cyl)
    side = g.faces.where(type="cylinder")
    res = m.imprint_pad(side, center=(30, 0, 30), size=(10, 8))  # centred on the seam
    assert sum(m.geometry.face_table.area[res.pad.ids - 1]) == pytest.approx(2 * 30 * np.arcsin(5 / 30) * 8, rel=1e-4)
    m2 = gs.Model()
    g2 = m2.import_cad(bd.Box(100, 60, 10, align=MIN))
    with pytest.raises(OperationError, match="normal"):
        m2.imprint_pad(g2.faces, center=(100, 30, 10), size=(20, 10))
    res = m2.imprint_pad(g2.face_at((50, 30, 10)), center=(50, 30, 10), size=(200, 200))
    assert m2.geometry.face_table.area[res.pad.one() - 1] == pytest.approx(6000)


def test_heal_keeps_imprints_and_sews_with_history(ref):
    m = gs.Model()
    g = m.import_cad(ref("bracket").path)
    m.patches.add("bolts", g.faces.where(type="cylinder", radius=3.3))
    res = m.imprint_washers(m.patches["bolts"], outer_radius=6)
    m.patches.add("washers", res.washers)
    m.patches.add("rest", m.patches.unassigned())
    n = m.geometry.n_faces
    m.heal()
    assert m.geometry.n_faces == n and m.patches.check().ok and len(m.patches["washers"]) == 8
    box = bd.Box(10, 10, 10)
    loose = bd.Compound([bd.Face(f.wrapped) for f in box.faces()])
    m2 = gs.Model()
    g2 = m2.import_cad(loose)
    m2.patches.add("top", g2.face_at((0, 0, 5)))
    m2.patches.add("rest", m2.patches.unassigned())
    m2.heal(sew=True)
    assert m2.geometry.n_solids == 1 and m2.patches.check().ok
    assert m2.geometry.face_table.centroid[m2.patches["top"].one() - 1][2] == pytest.approx(5)
