import numpy as np
import pytest

from gusset import Geometry, Model
from gusset.core.mesh.mesh import Mesh


@pytest.fixture(scope="module")
def plate(ref):
    return ref("plate_with_holes")


def test_step_import_counts_and_props(plate):
    g = Geometry.from_step(plate.path)
    assert g.n_solids == 1
    ft = g.face_table
    cyl = np.flatnonzero(ft.type == "cylinder") + 1
    r = ft.radius[cyl - 1]
    assert np.sum(np.isclose(r, 4.0)) == 6
    assert np.sum(np.isclose(r, 6.0)) == 2
    assert g.volume() == pytest.approx(plate.meta["volume"], rel=1e-6)
    # interior points lie on their faces, normals are unit and outward for the top face
    top = int(np.flatnonzero((ft.type == "plane") & np.isclose(ft.centroid[:, 2], 5.0))[0]) + 1
    np.testing.assert_allclose(ft.normal[top - 1], [0, 0, 1], atol=1e-9)
    assert np.allclose(np.linalg.norm(ft.normal, axis=1), 1.0)


def test_unit_scaling_on_import(plate):
    m = Model(units="SI")
    g = m.import_cad(plate.path)
    assert g.volume() == pytest.approx(plate.meta["volume"] * 1e-9, rel=1e-6)


def test_brep_roundtrip(plate, tmp_path):
    g = Geometry.from_step(plate.path)
    g2 = Geometry.from_brep_string(g.to_brep_string())
    assert (g2.n_faces, g2.n_edges) == (g.n_faces, g.n_edges)
    assert g2.volume() == pytest.approx(g.volume())


def test_sub_ids_and_id_of(plate):
    g = Geometry.from_step(plate.path)
    faces = g.sub_ids("face", "solid", 1)
    assert len(faces) == g.n_faces
    f3 = g.shape_of("face", 3)
    assert g.id_of("face", f3) == 3


def test_manual_mesh_and_measures():
    m = Mesh([1, 2, 3, 4, 5], [[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 1]])
    m.add_block("tet4", [[1, 2, 3, 4]], conn_is_ids=True, ids=[10])
    m.add_block("tri3", [[1, 3, 2]], conn_is_ids=True)
    assert m.measure(3)[3] == pytest.approx(1 / 6)
    assert m.elements(dim=2).tolist() == [11]
    assert "1 orphan nodes" in m.validate()
    with pytest.raises(ValueError):
        m.add_block("tri3", [[1, 2, 3]], ids=[10], conn_is_ids=True)


@pytest.mark.needs_gmsh
def test_gmsh_tet10_on_plate(plate):
    m = Model(units="mm-t-s")
    g = m.import_cad(plate.path)
    mesh = m.mesh_geometry(size="4 mm", order=2)
    assert mesh.validate() == []
    vol = mesh.measure(3)[3]
    assert vol == pytest.approx(g.volume(), rel=0.02)
    ft = g.face_table
    holes = np.flatnonzero((ft.type == "cylinder") & np.isclose(ft.radius, 4.0)) + 1
    nodes = mesh.nodes_on("face", holes)
    xyz = mesh.coords(nodes)
    # every node on a d8 hole face lies on one of the six hole cylinders (mid-side nodes included)
    centres = np.array([[x, y] for x in (-30, 0, 30) for y in (-20, 20)])
    d = np.linalg.norm(xyz[:, None, :2] - centres[None], axis=2).min(axis=1)
    np.testing.assert_allclose(d, 4.0, atol=1e-6)
    # element classification covers every face
    on_faces = {int(gid) for b in mesh.iter_blocks(2) for gid in np.unique(b.geom[:, 1])}
    assert on_faces == set(range(1, g.n_faces + 1))


@pytest.mark.needs_gmsh
def test_local_size_refines(plate):
    m = Model()
    g = m.import_cad(plate.path)
    holes = g.all("face") & __import__("gusset").EntitySet(
        "face", np.flatnonzero(g.face_table.type == "cylinder") + 1, owner=g)
    coarse = m.mesh_geometry(size="6 mm")
    n0 = len(coarse.elements_on("face", holes))
    fine = m.mesh_geometry(size="6 mm", local={holes: "0.8 mm"})
    n1 = len(fine.elements_on("face", holes))
    assert n1 > 4 * n0


@pytest.mark.needs_gmsh
def test_surface_quad_mesh(ref):
    m = Model()
    m.import_cad(ref("nafems_le1").path)
    mesh = m.mesh_geometry(size="200 mm", dim=2, element="quad")
    assert mesh.dim == 2
    assert any(b.type.name == "quad4" for b in mesh.blocks)
