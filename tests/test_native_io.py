import numpy as np
import pytest

from gusset import CoordinateSystem, EntitySet, Field, Model


@pytest.mark.needs_gmsh
def test_roundtrip(ref, tmp_path):
    m = Model("rt", units="mm-t-s")
    g = m.import_cad(ref("bracket").path)
    m.mesh_geometry(size="8 mm")
    m.add_set("holes", EntitySet("face", [9, 10], owner=g))
    parent = m.add_cs(CoordinateSystem(origin=[1, 2, 3], kind="cyl", name="hub"))
    m.add_cs(CoordinateSystem.from_points([1, 0, 0], [1, 0, 1], [2, 0, 0], parent=parent))
    nid = m.mesh.node_ids[:5]
    m.add_field(Field("T", "node", nid, np.arange(5.0), quantity="temperature", unit="K",
                      meta={"subcase": 1}))
    p = m.save(tmp_path / "m.gus")
    m2 = Model.load(p)
    assert m2.summary()["sets"] == m.summary()["sets"]
    assert m2.geometry.n_faces == g.n_faces
    assert m2.geometry.volume() == pytest.approx(g.volume())
    np.testing.assert_array_equal(m2.mesh.node_ids, m.mesh.node_ids)
    assert m2.mesh.summary() == m.mesh.summary()
    np.testing.assert_allclose(m2.cs[2].global_origin, m.cs[2].global_origin)
    assert m2.cs[2].parent is m2.cs[1]
    assert m2.fields["T"].meta == {"subcase": 1}
    assert len(m2.history) == len(m.history)
