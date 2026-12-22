import json
import time

import numpy as np
import pytest

from gusset import Geometry
from gusset.core.select import SelectionError, replay


@pytest.fixture(scope="module")
def bracket(ref):
    return Geometry.from_step(ref("bracket").path)


@pytest.fixture(scope="module")
def nozzle(ref):
    return Geometry.from_step(ref("flanged_nozzle").path)


def test_adjacency_dihedral_and_convexity(bracket):
    a = bracket.adjacency
    ft = bracket.face_table
    bend = bracket.faces.where(type="cylinder", radius=5.0, axis=(0, 1, 0)).one()
    # edges bounding the bend fillet against planar faces are tangent
    for e in a.face_edges.row(bend):
        faces = a.edge_faces.row(e)
        if len(faces) == 2 and all(ft.type[f - 1] == "plane" or f == bend for f in faces):
            if a.edge_angle[e - 1] < 45:
                assert a.edge_angle[e - 1] < 0.5
    # every hole rim is a convex 90 degree edge
    rims = bracket.faces.where(type="cylinder", radius=3.3).boundary_edges()
    assert np.allclose(a.edge_angle[rims.ids - 1], 90.0, atol=1e-6)
    assert np.all(a.edge_convexity[rims.ids - 1] == 1)


def test_concave_edge_detected():
    import build123d as bd

    MIN = (bd.Align.MIN,) * 3
    g = Geometry((bd.Box(20, 10, 2, align=MIN) + bd.Box(2, 10, 20, align=MIN)).wrapped)
    a = g.adjacency
    inner = g.edge_at((2, 5, 2)).one()
    assert a.edge_convexity[inner - 1] == -1 and a.edge_angle[inner - 1] == pytest.approx(90)


def test_where_filters(bracket, ref):
    meta = ref("bracket").meta
    holes = bracket.faces.where(type="cylinder", radius=3.3)
    assert len(holes) == meta["base_holes"]
    assert len(bracket.faces.where(type="cylinder", radius=(3, 6))) == 6
    assert len(bracket.faces.where(z=0)) == 1
    assert len(bracket.faces.where(normal=(0, 0, -1))) == 1  # planar faces only
    pin = bracket.faces.where(type="cylinder", axis=(-1, 0, 0), radius=5)  # axis sign-insensitive
    assert len(pin) == 1
    assert len(bracket.faces.where(axis_through=(0, 25, 30))) == 1
    assert len(bracket.faces.where(on_plane=((0, 0, 0), (0, 0, 1)))) == 1
    assert len(bracket.edges.where(type="circle", radius=3.3)) == 8
    with pytest.raises(SelectionError):
        bracket.solids.where(radius=1)


def test_face_at_and_ties(bracket):
    assert bracket.face_at((40, 25, 0)).tolist() == bracket.faces.where(z=0).tolist()
    assert len(bracket.face_at((40, 0, 0))) == 2  # on an edge: both faces
    assert len(bracket.face_at((500, 500, 500))) == 0


def test_grow_tangent_chain(nozzle):
    inlet = nozzle.face_at((30, 0, 5))
    wall = inlet.grow("tangent")
    types = sorted(nozzle.face_table.type[wall.ids - 1])
    assert types == ["cone", "cone", "cylinder", "torus", "torus"]
    # stop_at blocks propagation
    throat = wall.where(type="torus").smallest(1)
    part = inlet.grow("tangent", stop_at=throat)
    assert len(part) < len(wall) and not (part & throat)


def test_grow_seed_vs_local():
    import build123d as bd

    # a gently faceted dome: each facet turns 10 deg from its neighbour
    pts = [(np.cos(np.radians(a)) * 50, np.sin(np.radians(a)) * 50) for a in range(0, 91, 10)]
    face = bd.Plane.XZ * bd.Polyline((0, 0), *pts, (0, 0), close=False)
    solid = bd.extrude(bd.make_face(face), 20)
    g = Geometry(solid.wrapped)
    seed = g.faces.where(type="plane").where(normal=(1, 0, 0), angle_tol=6)
    seed = g.select("face", [seed.first()])
    local = seed.grow("angle", angle=15)
    from_seed = seed.grow("angle", angle=25, propagation="seed")
    assert len(local) > len(from_seed) >= 2


def test_similar(ref):
    g = Geometry.from_step(ref("plate_with_holes").path)
    one = g.faces.where(type="cylinder", radius=4).nearest((-30, -20, 2.5))
    assert len(one.similar()) == 6
    big = g.faces.where(type="cylinder", radius=6)
    assert len(big) == 2
    # counterbored hole is shorter -> not similar to the plain d12 hole
    plain = big.nearest((-50, 0, 2.5))
    assert len(plain.similar()) == 1


def test_navigation_and_algebra(bracket):
    holes = bracket.faces.where(type="cylinder", radius=3.3)
    assert len(holes.edges().where(type="circle")) == 8 and len(holes.edges()) == 12  # + 4 seams
    assert len(holes.vertices()) == 8
    assert holes.solids().tolist() == [1]
    assert len(bracket.solids.faces()) == bracket.n_faces
    adj = holes.adjacent()
    assert sorted(bracket.face_table.type[adj.ids - 1]) == ["plane", "plane"]
    combo = (holes | bracket.face_at((40, 25, 0))) - holes
    assert combo.tolist() == bracket.face_at((40, 25, 0)).tolist()


def test_recipe_roundtrip_and_code(bracket, ref):
    sel = (bracket.faces.where(type="cylinder", radius=3.3) | bracket.face_at((40, 25, 6)).grow("tangent"))
    rec = json.loads(json.dumps(sel.recipe))
    again = replay(rec, bracket)
    assert again == sel
    geo = bracket  # noqa: F841 - used by eval
    assert eval(sel.to_code()) == sel
    # replay on revision B: holes moved, still four of them
    gb = Geometry.from_step(ref("bracket", rev="B").path)
    assert len(replay(bracket.faces.where(type="cylinder", radius=3.3).recipe, gb)) == 4


def test_edge_chain_grow(nozzle):
    rim = nozzle.edges.where(type="circle", radius=40.0)
    assert len(rim) >= 1
    chain = nozzle.select("edge", [rim.first()]).grow("tangent")
    assert len(chain) >= len(rim)


@pytest.mark.slow
def test_performance_5k_faces(ref, tmp_path):
    g = Geometry.from_brep(ref("perforated_plate", n=50).brep_path)
    assert g.n_faces > 5000
    assert sum(g.build_index().values()) < 10.0  # one-off per revision
    t = time.perf_counter()
    top = g.face_at((0.5, 0.5, 3.0))
    grown = top.grow("angle", angle=60)
    holes = g.faces.where(type="cylinder", radius=1.5)
    sim = g.select("face", [g.faces.where(type="cone").first()]).similar()
    dt = time.perf_counter() - t
    assert len(grown) == 5001 and len(holes) == 2500 and len(sim) == 2500
    assert dt < 1.0, f"select/grow took {dt:.2f}s"
