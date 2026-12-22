"""P4: feature recognition, defeaturing, hole fill/resize, virtual topology."""
import numpy as np
import pytest

import gusset as gs
from gusset.core.ops import OperationError
from gusset.core.select import replay
from gusset.testing import refmodels

bd = pytest.importorskip("build123d")


@pytest.fixture(scope="module")
def mb_path():
    return refmodels.get("machined_bracket").path


def _model(path):
    m = gs.Model("mb")
    m.import_cad(path)
    return m


def test_holes_are_recognised_with_their_parameters(mb_path):
    g = _model(mb_path).geometry
    H = g.features.holes()
    assert len(H) == 8
    cb = g.features.holes(diameter=9.0)
    assert len(cb) == 4 and all(h.through and h.counterbore == pytest.approx({"radius": 7.5, "depth": 5.0})
                                for h in cb)
    drilled = g.features.holes(diameter=6.8)
    assert len(drilled) == 2 and all(not h.through and h.bottom == "cone" for h in drilled)
    assert drilled[0].bore_depth == pytest.approx(6.0)
    assert drilled[0].depth == pytest.approx(6.0 + 3.4 / np.tan(np.radians(59.0)))
    boss = g.features.holes(diameter=8.0)[0]
    assert boss.bottom == "flat" and boss.depth == pytest.approx(7.0)
    assert boss.countersink is None  # a 0.5 mm entry chamfer is an edge break, not a countersink
    assert boss.params["entry_chamfer"]["leg"] == pytest.approx(0.5)
    csk = g.features.holes(diameter=12.0)[0]
    assert csk.through and csk.countersink["radius"] == pytest.approx(9.0)
    assert csk.countersink["half_angle"] == pytest.approx(45.0)
    np.testing.assert_allclose(np.abs(csk.axis_dir), [0, 1, 0], atol=1e-12)
    assert len(g.features.holes(through=False)) == 3 and len(g.features.holes(counterbore=True)) == 4
    # the boss top (an annulus around the bore) and the slot ends are not hole faces
    boss_top = g.face_at((0, -10 + 6.5, 16)).tolist()[0]
    assert boss_top not in boss.faces.tolist()
    assert len(g.features.holes(diameter=8.0001)) == 1 and not g.features.holes(diameter=8.1)


def test_fillets_chamfers_slivers_steps(mb_path):
    g = _model(mb_path).geometry
    F = g.features.fillets()
    assert sorted((f.radius, f.concave) for f in F) == [(3.0, False), (3.0, False), (5.0, True)]
    assert len(g.features.fillets(max_radius=4)) == 2 and len(g.features.fillets(concave=True)) == 1
    C = g.features.chamfers(max_width=1.5)
    plain = [c for c in C if not c.params.get("hole")]
    assert len(plain) == 2 and all(c.width == pytest.approx(np.sqrt(2) * 1.0, rel=0.02) for c in plain)
    assert len([c for c in C if c.params.get("hole")]) == 1  # the 0.5 mm bore chamfer
    # the wall top between the two chamfers is not a chamfer, even without a width limit
    top = g.face_at((0, 30, 60)).tolist()[0]
    assert top not in g.features.chamfers().faces.tolist()
    S = g.features.slivers(0.5)
    assert len(S) == 4 and all(s.width == pytest.approx(0.05, rel=0.02) for s in S)
    st = g.features.steps(0.5)
    assert len(st) == 1 and st[0].height == pytest.approx(0.05, rel=0.02) and len(st[0].faces) == 5
    assert len(g.features.short_edges(0.1)) == 4


def test_feature_selections_replay_and_print(mb_path):
    g = _model(mb_path).geometry
    s = g.features.holes(diameter=(6, 7), through=False).faces
    assert s.to_code() == "geo.features.holes(diameter=(6, 7), through=False).faces"
    assert replay(s.recipe, g).tolist() == s.tolist()
    e = g.features.short_edges(0.1).edges
    assert e.kind == "edge" and replay(e.recipe, g).tolist() == e.tolist()


def test_defeature_carries_patches_and_refuses_partial_removal(mb_path):
    m = _model(mb_path)
    g = m.geometry
    m.patches.add("wall", g.face_at((0, 25, 40)))
    m.patches.add("cb", g.features.holes(diameter=9.0).faces)
    v0 = g.volume()
    r = m.defeature(g.features.fillets().faces | g.features.chamfers(max_width=1.5).faces)
    assert r.report["removed_faces"] == 6 and m.geometry.n_faces == g.n_faces - 6  # 3 fillets, 3 chamfers
    assert not m.geometry.features.fillets() and len(m.patches["cb"]) == 12
    assert len(m.patches["wall"]) == 1 and abs(m.geometry.volume() - v0) < 0.02 * v0
    with pytest.raises(OperationError, match="could not be removed"):
        m.defeature(m.geometry.features.slivers(0.5).faces)  # side faces alone cannot go
    n = m.geometry.n_faces
    m.defeature(m.geometry.features.steps(0.5).faces)
    assert m.geometry.n_faces == n - 5


def test_fill_and_resize_holes(mb_path):
    m = _model(mb_path)
    g = m.geometry
    m.patches.add("bolts", g.features.holes(diameter=9.0).faces)
    v0 = g.volume()
    r = m.fill_holes(g.features.holes(diameter=6.8))
    assert r.report["holes"] == 2 and len(m.geometry.features.holes()) == 6
    assert m.geometry.volume() - v0 == pytest.approx(2 * np.pi * 3.4**2 * (6 + 3.4 / np.tan(np.radians(59)) / 3),
                                                     rel=1e-3)
    g = m.geometry
    r = m.resize_holes(g.features.holes(diameter=9.0).faces, "10 mm")
    H = m.geometry.features.holes(diameter=10.0)
    assert len(H) == 4 and all(h.through and h.counterbore is not None for h in H)  # the seat stays
    assert {h.callout for h in H} == {"Ø10 THRU, CBORE Ø15 x 5 DEEP"}
    assert set(r.holes.tolist()) <= set(m.patches["bolts"].tolist())  # the patch follows the holes
    assert sorted(m.patches["bolts"].tolist()) == sorted(H.faces.tolist())
    boss = m.geometry.features.holes(diameter=8.0)[0]
    m.resize_holes(boss.faces, 6.0)
    b2 = m.geometry.features.holes(diameter=6.0)[0]
    assert not b2.through and b2.bottom == "flat" and b2.depth == pytest.approx(7.0)
    with pytest.raises(OperationError, match="not part of a recognised hole"):
        m.resize_holes(m.geometry.face_at((0, 25, 40)), 5.0)


def test_resize_works_from_similar_and_refuses_collateral_cuts():
    m = gs.Model("pl")
    C = (bd.Align.CENTER, bd.Align.CENTER, bd.Align.MIN)
    part = bd.Box(100, 40, 5, align=C)
    for x in (-30, 0, 30):
        part -= bd.Pos(x, 0, 0) * bd.Cylinder(3, 20)
    part -= bd.Pos(0, 9, 5) * bd.Box(12, 6, 2, align=(bd.Align.CENTER, bd.Align.CENTER, bd.Align.MAX))  # pocket
    part += bd.Pos(0, 0, 12) * bd.Box(20, 20, 4, align=C)  # a bar floating over the middle hole axis
    g = m.import_cad(part)
    with pytest.raises(OperationError, match="breaks out through|would cut into|number of solids"):
        m.resize_holes(g.face_at((0, 3, 2.5)), 12.0)  # the new bore would break into the pocket
    g = m.geometry
    r = m.resize_holes(g.face_at((0, 3, 2.5)), 8.0)  # clear of the pocket; the floating bar is not on the plate
    assert r.report["method"] == "topological" and len(m.geometry.features.holes(diameter=8.0)) == 1
    assert m.geometry.n_solids == 2 and m.geometry.solid_volumes().min() == pytest.approx(20 * 20 * 4)
    m = gs.Model("pl")
    g = m.import_cad(part)
    sim = g.face_at((-30, 3, 2.5)).similar()
    assert len(sim) == 3
    m.resize_holes(sim - g.face_at((0, 3, 2.5)), 8.0)  # the two outer holes, picked via similar()
    assert len(m.geometry.features.holes(diameter=8.0)) == 2 and len(m.geometry.features.holes(diameter=6.0)) == 1


def test_feature_ops_replay_on_a_new_revision():
    def part(hole_x):
        C = (bd.Align.CENTER, bd.Align.CENTER, bd.Align.MIN)
        p = bd.Box(100, 40, 6, align=C)
        p = bd.fillet([e for e in p.edges().filter_by(bd.Axis.Z)], 4)
        for x in hole_x:
            p -= bd.Pos(x, 0, 0) * bd.Cylinder(3, 20)
        return p

    m = gs.Model("rev")
    m.import_cad(part((-30, 30)))
    m.defeature(m.geometry.features.fillets(max_radius=5).faces)
    m.resize_holes(m.geometry.features.holes(diameter=6.0).faces, 5.0)
    m.patches.add("holes", m.geometry.features.holes().faces)
    rep = m.replace_geometry(part((-30, 0, 30)))
    assert not m.geometry.features.fillets()
    assert len(m.geometry.features.holes(diameter=5.0)) == 3  # the new third hole is resized too
    assert rep  # a report comes back


def test_virtual_topology_merges_slivers_for_meshing(mb_path):
    m = _model(mb_path)
    g = m.geometry
    sl = g.features.steps(0.5).faces | g.face_at((30, -35, 10))  # step + the base top around it
    m.mesh_geometry(size=4, order=1)

    def min_edge(mesh):
        b = next(b for b in mesh.blocks if b.type.name == "tet4")
        X = mesh.xyz[b.conn]
        e = np.linalg.norm(X[:, [0, 0, 0, 1, 1, 2]] - X[:, [1, 2, 3, 2, 3, 3]], axis=2)
        return e.min()

    plain = min_edge(m.mesh)
    m.mesh_geometry(size=4, order=1, merge=[sl])
    assert plain < 0.1 and min_edge(m.mesh) > 0.5  # the 0.05 mm step no longer forces tiny tets
    assert not m.mesh.validate()
    step_top = g.face_at((-15, 5, 10.05))
    assert len(m.mesh.nodes_on("face", step_top))  # elements still know their original faces
