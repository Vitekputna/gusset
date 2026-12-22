"""G0 vertical slice: STEP -> gmsh mesh -> view (off-screen screenshot)."""
import pytest

pytest.importorskip("pyvista")


@pytest.mark.needs_gmsh
def test_step_to_mesh_to_view(ref, tmp_path):
    import gusset
    from gusset.viz.viewer import show

    m = gusset.Model(units="mm-t-s")
    g = m.import_cad(ref("flanged_nozzle").path)
    mesh = m.mesh_geometry(size="5 mm", order=2)
    assert mesh.validate() == []
    s1 = tmp_path / "geo.png"
    s2 = tmp_path / "mesh.png"
    show(g, color_by="face", screenshot=s1)
    show(mesh, color_by="geom_id", screenshot=s2)
    assert s1.stat().st_size > 10_000 and s2.stat().st_size > 10_000
