"""Regression tests for defects found in the independent P1 selection review."""
import json
import time

import numpy as np
import pytest

from gusset import Geometry
from gusset.core.select import SelectionError, replay

bd = pytest.importorskip("build123d")
MIN = (bd.Align.MIN,) * 3
C = (bd.Align.CENTER, bd.Align.CENTER, bd.Align.MIN)


@pytest.fixture(scope="module")
def block():
    part = bd.Box(100, 60, 20, align=MIN)
    part -= bd.Pos(30, 30, 0) * bd.Cylinder(10, 20, align=C)
    return Geometry(part.wrapped)


def test_where_tolerance_is_absolute(block):
    assert len(block.faces.where(z=0, tol=1)) == 1
    assert len(block.faces.where(z=0.5, tol=1)) == 1
    assert len(block.faces.where(z=5, tol=1)) == 0
    assert len(block.faces.where(z=0.2)) == 0  # default tol = 1e-6 x size
    bottom_area = 100 * 60 - np.pi * 100
    assert len(block.faces.where(area=bottom_area)) == 2  # top and bottom
    assert len(block.faces.where(area=bottom_area + 1)) == 0
    assert len(block.faces.where(radius=10.004, tol=0.005)) == 1
    assert len(block.faces.where(radius=10.004)) == 0


def test_non_manifold_glued_solids():
    import gusset as gs

    two = bd.Compound([bd.Box(10, 10, 10, align=MIN), bd.Pos(10, 0, 0) * bd.Box(10, 10, 10, align=MIN)])
    m = gs.Model()
    m.import_cad(two)
    m.glue()
    g = m.geometry
    top_a = g.face_at((5, 5, 10))
    assert len(top_a.grow("tangent")) == 2  # coplanar top of the other box
    iface = g.faces.where(shared=True)
    assert len(iface) == 1 and iface.one() in top_a.adjacent()


def test_to_code_is_exact():
    part = bd.Pos(12345.678, 0, 0) * bd.Box(10, 10, 10, align=MIN)
    g = Geometry(part.wrapped)
    geo = g  # noqa: F841 - used by eval
    pick = g.face_at((12345.678 + 5, 5, 10.4), tol=1)
    assert len(pick) == 1 and eval(pick.to_code()) == pick
    lit = g.select("face", [pick.one()]).grow("angle", angle=95)
    assert eval(lit.to_code()) == lit and "grow" in lit.to_code()
    rec = json.loads(json.dumps(g.faces.largest(np.int64(2)).grow("tangent", max_steps=np.int64(1)).recipe))
    assert len(replay(rec, g)) >= 2


def test_similar_discriminates():
    rect = bd.Pos(0, 0, 0) * bd.Box(10, 6, 2, align=MIN)
    trap = bd.Pos(30, 0, 0) * bd.extrude(bd.Polygon((0, 0), (12, 0), (9, 6), (1, 6), align=None), 2)
    g = Geometry(bd.Compound([rect, trap]).wrapped)
    top_rect = g.face_at((5, 3, 2))
    assert len(top_rect.similar()) == 2  # its own bottom, not the trapezoid
    cube = bd.Box(10, 10, 10, align=MIN)
    box = bd.Pos(30, 0, 0) * bd.Box(5, 20, 10, align=MIN)
    g2 = Geometry(bd.Compound([cube, box]).wrapped)
    assert len(g2.solid_at((5, 5, 5)).similar()) == 1
    holes = bd.Box(100, 40, 5, align=MIN)
    holes -= bd.Pos(20, 20, 0) * bd.Cylinder(10.0, 5, align=C)
    holes -= bd.Pos(60, 20, 0) * bd.Cylinder(10.005, 5, align=C)
    g3 = Geometry(holes.wrapped)
    h = g3.faces.where(type="cylinder").nearest((30, 20, 2))
    assert len(h.similar()) == 1
    assert len(h.similar(tol=0.01)) == 2
    assert len(h.similar(within=g3.faces.where(radius=(10.001, None)))) == 0


def test_boundary_edges_skip_degenerated():
    g = Geometry(bd.Sphere(5).wrapped)
    assert len(g.faces.boundary_edges()) == 0


def test_face_at_default_tolerance_hits_tessellation_points():
    part = bd.fillet(bd.Box(40, 40, 10).edges().group_by(bd.Axis.Z)[-1], radius=5)
    g = Geometry(part.wrapped)
    tess = g.tessellation()
    fil = g.faces.where(type="cylinder").first()
    tri = tess.triangles[tess.face_of_triangle == fil]
    cents = tess.points[tri].mean(axis=1)
    hits = [g.face_at(c).tolist() for c in cents[:20]]
    assert all(h == [fil] for h in hits)


def test_bad_arguments_raise(block):
    with pytest.raises(SelectionError, match="mode='tangent'"):
        block.faces.grow("tangent", angle=50)
    with pytest.raises(SelectionError, match="unknown face type"):
        block.faces.where(type="cylindre")
    with pytest.raises(SelectionError, match="kind must be"):
        block.select("faces", [1])
    with pytest.raises(SelectionError):
        block.edges.grow("tangent", propagation="seed")
    other = Geometry(bd.Box(1, 1, 1).wrapped)
    with pytest.raises(SelectionError, match="different geometry"):
        block.faces.grow("angle", angle=30, stop_at=other.faces)


def test_center_and_axis_semantics():
    g = Geometry(bd.Compound([bd.Sphere(5), bd.Pos(20, 0, 0) * bd.Cylinder(3, 10)]).wrapped)
    assert len(g.faces.where(center=(0, 0, 0))) == 1  # sphere
    assert len(g.faces.where(center=(20, 0, 0))) == 0  # cylinders: use axis_through
    assert len(g.faces.where(axis_through=(20, 0, 3))) == 1
    assert len(g.faces.where(axis=(0, 0, 1))) == 1  # cylinder only, not the sphere


@pytest.mark.slow
def test_index_build_budget(ref):
    g = Geometry.from_brep(ref("perforated_plate", n=50).brep_path)
    build = sum(g.build_index().values())
    t = time.perf_counter()
    sim = g.faces.where(type="cone").similar()
    dt = time.perf_counter() - t
    assert len(sim) == 2500 and dt < 1.0
    assert build < 10.0, f"index build {build:.1f}s"
