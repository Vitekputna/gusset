"""Regression tests for defects found in the independent P0 review."""
import numpy as np
import pytest

import gusset as gs
from gusset.core.io.native import FormatError
from gusset.core.units import MM_T_S, SI, UnitSystem

bd = pytest.importorskip("build123d")


def test_offset_temperature_units_in_compounds():
    assert SI.to_model("1.2e-5 1/degC", "thermal_expansion") == pytest.approx(1.2e-5)
    assert SI.to_model("16 W/(m*degC)", "thermal_conductivity") == pytest.approx(16.0)
    assert SI.to_model("500 J/(kg*degF)", "specific_heat") == pytest.approx(900.0)
    assert SI.to_model("20 degC", "temperature") == pytest.approx(293.15)
    assert SI.to_model((68, "degF"), "temperature") == pytest.approx(293.15)
    assert SI.to_model("600 rpm", "frequency") == pytest.approx(10.0)


@pytest.mark.needs_gmsh
@pytest.mark.parametrize("make", [
    lambda: bd.Sphere(10),
    lambda: bd.Cone(10, 0, 20),
    lambda: bd.Torus(20, 5),
    lambda: bd.revolve(bd.Plane.XZ * bd.Polygon((0, 0), (20, 0), (20, 10), (0, 30), align=None),
                       bd.Axis.Z, 360),
], ids=["sphere", "cone-apex", "torus", "closed-revolve"])
def test_degenerated_edges_mesh(make):
    m = gs.Model()
    m.import_cad(make())
    mesh = m.mesh_geometry(size=3, order=2)
    assert mesh.validate() == []
    assert mesh.measure(3)[3] == pytest.approx(m.geometry.volume(), rel=0.05)


@pytest.mark.needs_gmsh
def test_reimport_and_ops_clear_stale_mesh(ref, tmp_path):
    m = gs.Model()
    m.import_cad(ref("bracket").path)
    m.mesh_geometry(size=8)
    m.add_set("n", m.mesh.nodes())
    m.import_cad(ref("plate_with_holes").path)
    assert m.mesh is None and "n" not in m.sets
    m.mesh_geometry(size=8)
    holes = m.geometry.faces.where(type="cylinder", radius=4)
    m.imprint_washers(holes, outer_radius=6)
    assert m.mesh is None and "cleared" in m.history[-1].report
    m.save(tmp_path / "ok.gus")


@pytest.mark.needs_gmsh
def test_glue_gives_conformal_mesh():
    MIN = (bd.Align.MIN,) * 3
    two = bd.Compound([bd.Box(10, 10, 10, align=MIN), bd.Pos(10, 0, 0) * bd.Box(10, 10, 10, align=MIN)])
    m = gs.Model()
    m.import_cad(two)
    assert any("coincident" in s for s in m.mesh_geometry(size=3).validate())
    res = m.glue()
    assert res.report["shared_faces"] == 1
    mesh = m.mesh_geometry(size=3)
    assert mesh.validate() == [] and len(mesh.coincident_nodes()) == 0


@pytest.mark.needs_gmsh
def test_engine_timeout_and_errors_do_not_crash():
    from gusset_gmsh.engine import EngineError, GmshEngine

    g = gs.Geometry(bd.Box(1, 1, 1).wrapped)
    with pytest.raises(EngineError, match="timed out"):
        GmshEngine(timeout=0.05).mesh(g, gs.MeshSpec(size=0.004))


def test_mesh_argument_validation(ref):
    m = gs.Model()
    g = m.import_cad(ref("bracket").path)
    with pytest.raises(TypeError):
        m.mesh_geometry(size=5, optimise=True)  # typo -> error, not a raw gmsh option
    with pytest.raises(ValueError):
        m.mesh_geometry(size=5, dim=3, element="quad")
    other = gs.Geometry.from_step(ref("bracket").path)
    with pytest.raises(ValueError, match="older geometry"):
        m.mesh_geometry(size=5, local={other.faces: 1})
    with pytest.raises(ValueError, match="out of range"):
        m.mesh_geometry(size=5, local={g.select("face", [1]) | gs.EntitySet("face", [999]): 1})


def test_save_is_atomic_and_validates(ref, tmp_path):
    m = gs.Model(units=UnitSystem("cm-g-s", "centimeter", "gram", "second"))
    m.import_cad(ref("bracket").path)
    p = m.save(tmp_path / "m.gus")
    orphan_parent = gs.CoordinateSystem(name="not registered")
    m.add_cs(gs.CoordinateSystem(origin=[1, 0, 0], parent=orphan_parent))
    with pytest.raises(FormatError):
        m.save(p)
    m2 = gs.Model.load(p)  # previous file intact
    assert m2.units.length == "centimeter"
    assert m2.geometry.volume() == pytest.approx(m.geometry.volume())


def test_brep_has_no_tessellation_bloat(ref, tmp_path):
    g = gs.Geometry.from_step(ref("flanged_nozzle").path)
    small = len(g.to_brep_string())
    g.tessellation()
    assert len(g.to_brep_string()) < 1.2 * small


def test_patches_persist(ref, tmp_path):
    m = gs.Model()
    g = m.import_cad(ref("bracket").path)
    m.patches.add("bolts", g.faces.where(type="cylinder", radius=3.3), role="bolt")
    m.domains.add("body", g.solids)
    m.attributes.set("t", m.patches["bolts"], 1.5)
    m2 = gs.Model.load(m.save(tmp_path / "p.gus"))
    assert m2.patches["bolts"] == gs.EntitySet("face", m.patches["bolts"].ids, owner=m2.geometry)
    assert m2.patches.info("bolts").role == "bolt" and len(m2.domains["body"]) == 1
    assert m2.attributes.values("t") == m.attributes.values("t")
    rep = m2.replace_geometry(ref("bracket", rev="B").path)  # replay works after reload
    assert rep["bolts"]["status"] == "changed"


def test_field_rejects_duplicate_ids():
    with pytest.raises(ValueError, match="duplicate"):
        gs.Field("x", "node", [1, 1], [0.0, 1.0])


def test_set_equality_respects_owner(ref):
    a = gs.Geometry.from_step(ref("bracket").path)
    b = gs.Geometry.from_step(ref("bracket").path)
    assert a.faces != b.faces and len({a.faces, b.faces}) == 2
    assert MM_T_S.unit("stress") == "MPa"
    assert np.array_equal(a.faces.ids, b.faces.ids)
