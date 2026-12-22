"""P4: midsurface extraction (pairs, extend/trim/sew, thickness, mapping) and the G4 comparison."""
import shutil

import numpy as np
import pytest

import gusset as gs
from gusset import fem
from gusset.core.midsurface import MidsurfaceError
from gusset.testing import refmodels

bd = pytest.importorskip("build123d")
C = (bd.Align.CENTER, bd.Align.CENTER, bd.Align.MIN)


def _mid(shape, **kw):
    m = gs.Model("p", units="mm-t-s")
    m.import_cad(shape)
    return m, m.midsurface(**kw)


def _edge_valence(geo):
    return np.diff(geo.adjacency.edge_faces.ptr)


def test_ribbed_panel_t_junctions():
    m, r = _mid(refmodels.get("stiffened_panel").path)
    g = r.geometry
    assert g.area() == pytest.approx(200 * 100 + 3 * 200 * (2 + 15 - 1), rel=1e-9)
    assert set(np.round(list(r.thickness.values()), 9)) == {2.0}
    assert int((_edge_valence(g) == 3).sum()) == 3  # rib roots are conformal T-junctions
    assert g.n_faces == 7 and not r.warnings


def test_l_bracket_with_bend_fillet_and_u_channel_with_hole():
    L = bd.Box(100, 50, 4, align=C) + bd.Pos(-48, 0, 4) * bd.Box(4, 50, 60, align=C)
    L = bd.fillet([e for e in L.edges().filter_by(bd.Axis.Y)
                   if abs(e.center().Z - 4) < 1e-6 and abs(e.center().X + 46) < 1e-6], 6)
    _, r = _mid(L)
    assert r.geometry.area() == pytest.approx(98 * 50 + 62 * 50, rel=1e-9)  # mid planes meet at the corner
    assert int((_edge_valence(r.geometry) == 2).sum()) == 1
    U = bd.Box(100, 60, 3, align=C) + bd.Pos(0, 28.5, 3) * bd.Box(100, 3, 40, align=C) + \
        bd.Pos(0, -28.5, 3) * bd.Box(100, 3, 40, align=C)
    U = U - bd.Pos(20, 0, 0) * bd.Cylinder(8, 10)
    m, r = _mid(U)
    assert r.geometry.area() == pytest.approx(57 * 100 - np.pi * 64 + 2 * 41.5 * 100, rel=1e-9)
    # the outer faces of the two walls face each other through air: never a pair
    assert all(abs(p.thickness - 3.0) < 1e-9 for p in r.pairs)
    hole = m.geometry.features.holes()[0].faces
    faces, edges = r.map(hole)
    assert not len(faces) and len(edges) >= 1
    assert all(abs(r.geometry.edge_table.radius[e - 1] - 8.0) < 1e-6 for e in edges.ids)


def test_tube_gives_a_mid_cylinder_and_model_wrapper():
    tube = bd.Cylinder(20, 100) - bd.Cylinder(18, 100)
    m, r = _mid(tube)
    assert r.geometry.area() == pytest.approx(2 * np.pi * 19 * 100, rel=1e-6)
    assert r.pairs[0].kind == "cylinder" and r.pairs[0].thickness == pytest.approx(2.0)
    mm = r.model
    assert mm.geometry is r.geometry and mm.attributes.get("thickness", 1) == pytest.approx(2.0)


def test_pair_faces_map_to_faces_side_faces_to_edges():
    m, r = _mid(bd.Box(100, 50, 4, align=C))
    g = m.geometry
    top = g.face_at((0, 0, 4))
    side = g.face_at((50, 0, 2))
    f1, e1 = r.map(top)
    f2, e2 = r.map(side)
    assert len(f1) == 1 and not len(e1)
    assert not len(f2) and len(e2) == 1
    assert r.geometry.edge_table.midpoint[e2.ids[0] - 1] == pytest.approx([50, 0, 2])


def test_stepped_thickness_is_one_offset_plate_and_non_plates_refused():
    step = bd.Box(100, 50, 4, align=C) + bd.Pos(25, 0, 4) * bd.Box(50, 50, 2, align=C)
    _, r = _mid(step)  # one plate on the thin part's mid plane, the 6 mm half offset by +1
    assert sorted((round(t, 9), round(r.offset.get(f, 0.0), 9)) for f, t in r.thickness.items()) == \
        [(4.0, 0.0), (6.0, 1.0)]
    assert r.report["mass_ratio"] == pytest.approx(1.0, rel=1e-9) and not r.warnings
    _, r = _mid(step, steps="ignore")  # the old way: two offset planes, overlapping near the step
    assert any("stepped thickness" in w for w in r.warnings)
    with pytest.raises(MidsurfaceError, match="no face pairs"):
        _mid(bd.Sphere(10))


@pytest.mark.slow
@pytest.mark.skipif(shutil.which("ccx") is None, reason="CalculiX not installed")
def test_g4_midsurface_shell_model_within_5_percent_of_solid(tmp_path):
    """G4: an L-bracket plate part with a bend fillet and holes, solid tet10 vs its midsurface shell
    model (tri6), same supports and load mapped through ``map()``: stiffness and first modes."""
    L = bd.Box(120, 60, 4, align=C) + bd.Pos(-58, 0, 4) * bd.Box(4, 60, 80, align=C)
    L = bd.fillet([e for e in L.edges().filter_by(bd.Axis.Y)
                   if abs(e.center().Z - 4) < 1e-6 and abs(e.center().X + 56) < 1e-6], 4)
    L = L - bd.Pos(30, 15, 0) * bd.Cylinder(5, 10) - bd.Pos(30, -15, 0) * bd.Cylinder(5, 10)
    m = gs.Model("Lb", units="mm-t-s")
    g = m.import_cad(L)
    al = m.materials.add("al", E="70 GPa", nu=0.33, rho="2700 kg/m^3")
    root, tip = g.face_at((-58, 0, 84)), g.face_at((60, 0, 2))
    m.mesh_geometry(size=2.5, order=2)
    p = fem.Problem(m)
    p.solid_section("s", al, g.solids)
    c = p.distributing_coupling("tip", ref=(60, 0, 2), on=tip)
    p.fix("root", root, "xyz")
    p.static("Fz", loads=[p.force(c, (0, 0, "-100 N"))])
    p.modal("modes", n_modes=4)
    rs = p.run("calculix", tmp_path / "solid")

    mid = m.midsurface()
    mm = mid.model
    mm.mesh_geometry(size=2.5, order=2, dim=2)
    q = fem.Problem(mm)
    for t, faces in mid.thickness_groups().items():
        q.shell_section(f"t{t:g}", al, thickness=t, region=faces)
    c2 = q.distributing_coupling("tip", ref=(60, 0, 2), on=mid.map(tip)[1], dofs="123")
    q.fix("root", mid.map(root)[1], "all")
    q.static("Fz", loads=[q.force(c2, (0, 0, "-100 N"))])
    q.modal("modes", n_modes=4)
    rq = q.run("calculix", tmp_path / "shell")
    us = rs["Fz"].displacement.at([c.ref.node_id])[0][2]
    uq = rq["Fz"].displacement.at([c2.ref.node_id])[0][2]
    assert uq / us == pytest.approx(1.0, abs=0.05)
    np.testing.assert_allclose(rq["modes"].frequencies, rs["modes"].frequencies, rtol=0.05)
    assert q.mass_properties()["mass"] == pytest.approx(p.mass_properties()["mass"], rel=0.05)
