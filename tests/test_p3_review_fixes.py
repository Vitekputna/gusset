"""Regression tests for the P3 review (CalculiX backend, solution checks, margins, report)."""
import shutil

import numpy as np
import pytest

import gusset as gs
from gusset import fem
from gusset.fem.checks import SolutionCheckError, check_solution, equilibrium, rigid_mode_count
from gusset.fem.results import Results, StepResult
from gusset.post import Check, margins, write_report

bd = pytest.importorskip("build123d")
needs_ccx = pytest.mark.skipif(shutil.which("ccx") is None, reason="CalculiX not installed")
needs_mys = pytest.mark.skipif(shutil.which("mystran") is None, reason="MYSTRAN not installed")
G0 = 9806.65


def _strip(order):
    """Cantilever plate strip, nu = 0 so beam theory is exact."""
    L, b, t = 100.0, 20.0, 2.0
    m = gs.Model("strip", units="mm-t-s")
    g = m.import_cad(bd.Rectangle(L, b, align=(bd.Align.MIN, bd.Align.MIN)).face())
    mat = m.materials.add("m", E="70 GPa", nu=0.0, rho="2700 kg/m^3")
    m.mesh_geometry(size=4 if order == 2 else 2, order=order, dim=2)
    p = fem.Problem(m)
    p.shell_section("s", mat, thickness=t, region=g.faces)
    p.fix("clamp", g.edge_at((0, b / 2, 0)), dofs="all")
    p.static("q", loads=[p.pressure(g.faces, "0.001 MPa")])
    p.modal("modes", n_modes=2)
    E, I, q = 70000.0, b * t**3 / 12, 0.001 * b
    return m, p, {"tip": q * L**4 / (8 * E * I), "R": q * L, "M": q * L**2 / 2,
                  "f1": 1.875104**2 / (2 * np.pi * L**2) * np.sqrt(E * I / (2.7e-9 * b * t))}


@pytest.mark.parametrize("backend,dialect,order", [
    pytest.param("calculix", None, 2, marks=needs_ccx), pytest.param("nastran", "mystran", 1, marks=needs_mys)])
def test_clamped_shell_edge_keeps_its_rotations(tmp_path, backend, dialect, order):
    m, p, th = _strip(order)
    r = p.run(backend, tmp_path / backend, dialect=dialect)
    uz = np.abs(r["q"].displacement.component("tz").values).max()
    assert uz == pytest.approx(th["tip"], rel=0.03)  # a hinge instead of a clamp would be ~infinite
    assert abs(r["q"].spc_force.total()[2]) == pytest.approx(th["R"], rel=1e-5)
    assert r["modes"].frequencies[0] == pytest.approx(th["f1"], rel=0.03)
    if backend == "calculix":  # rotations are not output for shells: unknown, never a fake zero
        assert np.isnan(r["q"].displacement.values[:, 3:]).all()
        assert np.isnan(r.checks["q"]["moment_error"]) and r.checks["q"]["force_error"] < 1e-5
    else:
        assert r.checks["q"]["moment_error"] < 1e-5


def _block_with_spider(clamp_overlap: bool):
    m = gs.Model("sp", units="mm-t-s")
    g = m.import_cad(bd.Box(60, 20, 20, align=(bd.Align.MIN, bd.Align.CENTER, bd.Align.CENTER)))
    st = m.materials.add("steel", E="210 GPa", nu=0.3, rho="7850 kg/m^3")
    m.mesh_geometry(size=6, order=2)
    p = fem.Problem(m)
    p.solid_section("b", st, g.solids)
    root = g.face_at((0, 0, 0))
    spider = root if clamp_overlap else g.face_at((30, 0, 10))  # top face shares an edge? no: loaded face
    load = p.distributing_coupling("load", ref=(-15, 0, 0) if clamp_overlap else (30, 0, 25), on=spider)
    p.fix("root", root, "xyz")
    p.static("s", loads=[p.force(load, ("1 kN", "-2 kN", "3 kN"))])
    p.static("g", loads=[p.gravity((0, 0, "-3 g_0"))])
    return m, p


@needs_ccx
@pytest.mark.parametrize("overlap", [True, False], ids=["spider-on-clamp", "spider-elsewhere"])
def test_reactions_include_load_carried_by_rbe3_into_the_clamp(tmp_path, overlap):
    m, p = _block_with_spider(overlap)
    r = p.run("calculix", tmp_path / "c")
    np.testing.assert_allclose(r["s"].spc_force.total()[:3], [-1000, 2000, -3000], rtol=1e-5, atol=1e-2)
    assert r.checks["s"]["force_error"] < 1e-5 and r.checks["s"]["moment_error"] < 1e-5
    assert r.checks["g"]["force_error"] < 1e-5


@needs_mys
def test_mystran_rejects_known_bad_setups():
    m, p = _block_with_spider(False)
    p.distributing_coupling("partial", ref=(60, 0, 15), on=m.geometry.face_at((60, 0, 0)), dofs="123")
    assert any("offset moment" in e for e in p.validate("nastran", "mystran").errors)
    assert not any("offset moment" in e for e in p.validate("calculix").errors)


def test_free_free_rigid_mode_check():
    assert rigid_mode_count(np.array([0, 1e-4, 2e-4, 0, 0, 3e-4, 100.0, 120.0])) == 6
    m, p = _block_with_spider(False)
    fe = p.build()
    res = Results()
    res["m"] = StepResult("m", "modal")
    res["m"].frequencies = np.array([0, 0, 0, 0, 0, 0, 0, 2745.7, 3000.0, 3100.0])
    fe.steps.append({"name": "m", "kind": "modal", "fix_names": []})
    with pytest.raises(SolutionCheckError, match="7 rigid-body modes, expected 6"):
        check_solution(p, fe, res, "test")


@needs_ccx
def test_free_free_on_calculix_and_mystran_refused(tmp_path):
    m = gs.Model("ff", units="mm-t-s")
    g = m.import_cad(bd.Box(200, 10, 10))
    st = m.materials.add("steel", E="210 GPa", nu=0.3, rho="7850 kg/m^3")
    m.mesh_geometry(size=5, order=2)
    p = fem.Problem(m)
    p.solid_section("b", st, g.solids)
    p.modal("ff", n_modes=10)
    r = p.run("calculix", tmp_path / "c")
    assert r.checks["ff"]["rigid_modes"] == 6
    E, I, rhoA = 210000.0, 10.0**4 / 12, 7.85e-9 * 100
    f_ff = 4.730041**2 / (2 * np.pi * 200.0**2) * np.sqrt(E * I / rhoA)  # Euler-Bernoulli, L/h = 20
    assert r["ff"].frequencies[6] == pytest.approx(f_ff, rel=0.02)
    assert any("free-free" in e for e in p.validate("nastran", "mystran").errors)


@needs_ccx
def test_calculix_stresses_are_clean_on_a_slender_cantilever(tmp_path):
    L, h = 400.0, 10.0
    m = gs.Model("sl", units="mm-t-s")
    g = m.import_cad(bd.Box(L, h, h, align=(bd.Align.MIN, bd.Align.CENTER, bd.Align.CENTER)))
    st = m.materials.add("steel", E="210 GPa", nu=0.3, yield_strength="300 MPa")
    m.mesh_geometry(size=3, order=2)
    p = fem.Problem(m)
    p.solid_section("b", st, g.solids)
    tip = p.distributing_coupling("tip", ref=(L, 0, 0), on=g.face_at((L, 0, 0)))
    p.fix("root", g.face_at((0, 0, 0)), "xyz")
    p.static("bend", loads=[p.force(tip, (0, 0, "-50 N"))])
    r = p.run("calculix", tmp_path / "c")
    assert r["bend"].stress_nodal.meta["source"].startswith("CalculiX")
    ends = g.face_at((0, 0, 0)) | g.face_at((L, 0, 0))  # sigma = M c / I away from root and tip
    t = margins(p, r, [Check("bend", g.solids, "von_mises", "yield", exclude=ends, exclude_distance=60.0)])
    row = t.governing()["bend"]
    sigma_max = 50 * (L - 60.0) * (h / 2) / (h**4 / 12)  # at x = 60 mm (edge of the exclusion)
    assert row.applied == pytest.approx(sigma_max, rel=0.03)
    assert row.allowable == 300.0


def test_check_validation():
    sel = gs.EntitySet("solid", [1])
    with pytest.raises(ValueError, match="fos"):
        Check("a", sel, fos=0)
    with pytest.raises(ValueError, match="allowable must be > 0"):
        Check("a", sel, allowable=-5.0)
    with pytest.raises(ValueError, match="factors"):
        Check("a", sel, factors={"KMF": 0})
    with pytest.raises(ValueError, match="quantity"):
        Check("a", sel, quantity="vm")


def _two_materials():
    m = gs.Model("two", units="mm-t-s")
    m.import_cad(bd.Compound([bd.Box(50, 10, 10, align=(bd.Align.MIN, bd.Align.CENTER, bd.Align.CENTER)),
                              bd.Pos(50, 0, 0) * bd.Box(50, 10, 10, align=(bd.Align.MIN, bd.Align.CENTER,
                                                                             bd.Align.CENTER))]))
    m.glue()
    g = m.geometry
    steel = m.materials.add("steel", E="210 GPa", nu=0.3, rho="7850 kg/m^3", yield_strength="800 MPa")
    al = m.materials.add("al", E="70 GPa", nu=0.33, rho="2700 kg/m^3", yield_strength="250 MPa")
    m.mesh_geometry(size=4, order=2)
    p = fem.Problem(m)
    p.solid_section("steel", steel, g.solid_at((25, 0, 0)))
    p.solid_section("al", al, g.solid_at((75, 0, 0)))
    tip = p.distributing_coupling("tip", ref=(100, 0, 0), on=g.face_at((100, 0, 0)))
    p.fix("root", g.face_at((0, 0, 0)), "xyz")
    p.static("pull", loads=[p.force(tip, ("10 kN", 0, 0))])
    return m, p


@needs_ccx
def test_margins_use_each_nodes_own_material(tmp_path):
    m, p = _two_materials()
    r = p.run("calculix", tmp_path / "c")
    g = m.geometry
    ends = g.face_at((0, 0, 0)) | g.face_at((100, 0, 0))
    t = margins(p, r, [Check("all", g.solids, "von_mises", "yield", exclude=ends, exclude_distance=15.0)])
    row = t.governing()["all"]
    assert row.allowable == pytest.approx(250.0) and "al" in row.material  # aluminium governs (100 MPa both)
    assert row.mos == pytest.approx(250.0 / row.applied - 1, rel=1e-9)
    only_steel = margins(p, r, [Check("st", g.solids, "von_mises", "yield", material="steel", exclude=ends,
                                      exclude_distance=15.0)]).governing()["st"]
    assert only_steel.allowable == pytest.approx(800.0) and only_steel.xyz[0] <= 50.0 + 1e-6
    with pytest.raises(ValueError, match="unknown step"):
        margins(p, r, [Check("x", g.solids, steps=["pul"])])
    with pytest.raises(ValueError, match="neither a stress value"):
        margins(p, r, [Check("x", g.solids, allowable="yeld")])


@needs_ccx
def test_equilibrium_pure_moment_and_empty_table(tmp_path):
    m = gs.Model("tw", units="mm-t-s")
    g = m.import_cad(bd.Box(100, 20, 20, align=(bd.Align.MIN, bd.Align.CENTER, bd.Align.CENTER)))
    st = m.materials.add("steel", E="210 GPa", nu=0.3, rho="7850 kg/m^3", yield_strength="300 MPa")
    m.mesh_geometry(size=6, order=2)
    p = fem.Problem(m)
    p.solid_section("b", st, g.solids)
    tip = p.distributing_coupling("tip", ref=(100, 0, 0), on=g.face_at((100, 0, 0)))
    p.fix("root", g.face_at((0, 0, 0)), "xyz")
    p.static("twist", loads=[p.moment(tip, ("50 N*m", 0, 0))])
    r = p.run("calculix", tmp_path / "c")
    e = equilibrium(p, p.build(), p.build().steps[0], r["twist"].spc_force)
    assert e["force_error"] < 1e-5 and e["moment_error"] < 1e-5
    np.testing.assert_allclose(e["reaction_M"], [-50000, 0, 0], atol=1.0)
    html = write_report(p, r, margins(p, r, []), tmp_path / "e.html", figures=False).read_text()
    assert "NO MARGINS COMPUTED" in html and "+nan" not in html and "e+29" not in html
    assert "CalculiX" in html and "Version" not in html.split("Traceability")[0]


# ---- G3 re-check findings ------------------------------------------------------------

def _shell_strip_problem():
    m = gs.Model("s", units="mm-t-s")
    g = m.import_cad(bd.Rectangle(200, 20, align=(bd.Align.MIN, bd.Align.CENTER)).face())
    st = m.materials.add("steel", E="210 GPa", nu=0.3, rho="7850 kg/m^3")
    m.mesh_geometry(size=5, order=2, dim=2)
    p = fem.Problem(m)
    p.shell_section("skin", st, thickness=2.0, region=g.faces)
    return m, g, p


def test_calculix_refuses_shell_setups_it_gets_wrong():
    m, g, p = _shell_strip_problem()
    p.fix("clamp", g.edge_at((0, 0, 0)), dofs="all")
    tip = p.rigid_coupling("tip", ref=(200, 0, 0), on=g.edge_at((200, 0, 0)))
    p.static("s", loads=[p.moment(tip, (0, "1 N*m", 0))])
    errs = p.validate("calculix").errors
    assert any("straight shell nodes" in e for e in errs)
    assert not any("straight shell nodes" in e for e in p.validate("nastran", "mystran").errors)
    m, g, p = _shell_strip_problem()  # different constraint sets per step on a shell model
    p.fix("clamp", g.edge_at((0, 0, 0)), dofs="all")
    p.fix("extra", g.edge_at((200, 0, 0)), dofs="z")
    p.static("a", loads=[p.pressure(g.faces, "0.001 MPa")], fixes=["clamp"])
    p.static("b", loads=[p.pressure(g.faces, "0.001 MPa")])
    assert any("different constraint sets" in e for e in p.validate("calculix").errors)


def test_calculix_refuses_shared_shell_solid_nodes():
    m2 = gs.Model("mix", units="mm-t-s")  # a shell skin sharing nodes with a solid
    g2 = m2.import_cad(bd.Box(50, 20, 20))
    m2.mesh_geometry(size=6, order=2)
    p2 = fem.Problem(m2)
    st2 = m2.materials.add("steel", E="210 GPa", nu=0.3, rho="7850 kg/m^3")
    p2.solid_section("core", st2, g2.solids)
    p2.shell_section("skin", st2, thickness=1.0, region=g2.face_at((0, 0, 10)))
    p2.fix("base", g2.face_at((0, 0, -10)), "xyz")
    p2.static("s", loads=[p2.pressure(g2.face_at((0, 0, 10)), "1 MPa")])
    assert any("shared by shell and solid" in e for e in p2.validate("calculix").errors)


def _side_by_side():
    """Steel and aluminium bars bonded side by side, pulled together: equal strain, so the
    stresses differ by E at the shared interface nodes (averaging would mix them)."""
    m = gs.Model("sbs", units="mm-t-s")
    m.import_cad(bd.Compound([bd.Box(100, 10, 10, align=(bd.Align.MIN, bd.Align.MIN, bd.Align.CENTER)),
                              bd.Box(100, 10, 10, align=(bd.Align.MIN, bd.Align.MAX, bd.Align.CENTER))]))
    m.glue()
    g = m.geometry
    steel = m.materials.add("steel", E="210 GPa", nu=0.3, yield_strength="800 MPa")
    al = m.materials.add("al", E="70 GPa", nu=0.3, yield_strength="250 MPa")
    m.mesh_geometry(size=3, order=2)
    p = fem.Problem(m)
    p.solid_section("steel", steel, g.solid_at((50, 5, 0)))
    p.solid_section("al", al, g.solid_at((50, -5, 0)))
    x0 = g.faces.where(type="plane", normal=(-1, 0, 0))
    x1 = g.faces.where(type="plane", normal=(1, 0, 0))
    end = p.rigid_coupling("end", ref=(100, 2.5, 0), on=x1, dofs="all")  # axial-stiffness centroid
    p.fix("x0", x0, "x")
    p.fix("pin", g.vertex_at((0, -10, -5)), "yz")
    p.fix("roll", g.vertex_at((0, 10, -5)), "z")
    p.static("pull", loads=[p.force(end, ("28 kN", 0, 0))])
    eps = 28000.0 / (210000.0 * 100 + 70000.0 * 100)
    return m, p, x0 | x1, {"steel": 210000.0 * eps, "al": 70000.0 * eps}


@pytest.mark.parametrize("backend,dialect", [pytest.param("calculix", None, marks=needs_ccx),
                                             pytest.param("nastran", "mystran", marks=needs_mys)])
def test_material_interface_uses_each_materials_own_stress(tmp_path, backend, dialect):
    m, p, ends, sig = _side_by_side()
    r = p.run(backend, tmp_path / backend, dialect=dialect)
    assert r["pull"].stress_element_node is not None
    for mat in ("steel", "al"):
        row = margins(p, r, [Check(mat, m.geometry.solids, "s1", "yield", material=mat, exclude=ends,
                                   exclude_distance=25.0)]).governing()[mat]
        assert row.applied == pytest.approx(sig[mat], rel=0.03), (mat, row)
    both = margins(p, r, [Check("both", m.geometry.solids, "s1", "yield", exclude=ends,
                                exclude_distance=25.0)]).governing()["both"]
    assert both.material == "al" and both.allowable == 250.0  # lowest margin, not highest stress


def test_compare_and_envelope_never_hide_unknowns():
    from gusset import Field
    from gusset.post import compare, envelope

    a = Field("a", "node", [1, 2], [[1.0, 0.1], [2.0, 0.2]], ("tx", "rx"))
    b = Field("b", "node", [1, 2], [[1.0, np.nan], [2.0, 0.04]], ("tx", "rx"))
    c = compare(a, b)
    assert np.isnan(c.worst()) and c.rel_max_diff[1] == pytest.approx(0.8) and c.notes
    e = envelope({"A": Field("x", "node", [1, 2], [[np.nan], [1.0]]),
                  "B": Field("y", "node", [1, 2], [[np.nan], [2.0]])}, "value")
    assert e.governing(1)[1] is None and e.worst() == (2, 2.0, "B")


@needs_ccx
def test_report_names_patches_and_moment_about_model_centre(tmp_path):
    m = gs.Model("far", units="mm-t-s")
    g = m.import_cad(bd.Pos(2000, 0, 0) * bd.Box(100, 20, 20, align=(bd.Align.MIN, bd.Align.CENTER,
                                                                      bd.Align.CENTER)))
    st = m.materials.add("steel", E="210 GPa", nu=0.3, rho="7850 kg/m^3", yield_strength="300 MPa")
    m.patches.add("root", g.face_at((2000, 0, 0)))
    m.patches.add("tip", g.face_at((2100, 0, 0)))
    m.mesh_geometry(size=6, order=2)
    p = fem.Problem(m)
    p.solid_section("b", st, g.solids)
    tip = p.distributing_coupling("tip", ref=(2100, 0, 0), on=m.patches["tip"])
    p.fix("root", m.patches["root"], "xyz")
    p.static("s", loads=[p.force(tip, (0, 0, "-1 kN"))])
    r = p.run("calculix", tmp_path / "c")
    np.testing.assert_allclose(r.checks["s"]["about"], [2050, 0, 0], atol=1e-9)
    t = margins(p, r, [Check("y", g.solids, exclude=m.patches["root"] | m.patches["tip"], exclude_distance=15.0)])
    html = write_report(p, r, t, tmp_path / "r.html", figures=False).read_text()
    assert "root (1 face)" in html and "tip (1 face)" in html and "root + tip (2 faces)" in html
    assert "nan" not in html.lower().replace("nanmax", "")


# ---- G3 re-check #2 findings -----------------------------------------------------------

def test_loads_and_masses_on_unconnected_reference_dofs_are_refused():
    m = gs.Model("dof", units="mm-t-s")
    g = m.import_cad(bd.Box(50, 20, 20))
    st = m.materials.add("steel", E="210 GPa", nu=0.3, rho="7850 kg/m^3")
    m.mesh_geometry(size=8, order=1)
    p = fem.Problem(m)
    p.solid_section("b", st, g.solids)
    c = p.distributing_coupling("c", ref=(0, 0, 30), on=g.face_at((0, 0, 10)), dofs="3")
    p.fix("base", g.face_at((0, 0, -10)), "xyz")
    p.static("s", loads=[p.force(c, ("10 N", 0, "-50 N"))])
    errs = p.validate("calculix").errors
    assert any("components ['x']" in e for e in errs)
    p2 = fem.Problem(m)
    p2.solid_section("b", st, g.solids)
    c2 = p2.rigid_coupling("c", ref=(0, 0, 30), on=g.face_at((0, 0, 10)), dofs="123")
    p2.point_mass("pm", c2, "1 kg", inertia=("1e-4 kg*m^2",) * 3 + (0, 0, 0))
    p2.fix("base", g.face_at((0, 0, -10)), "xyz")
    p2.modal("m", n_modes=3)
    assert any("point mass 'pm'" in e and "rx" in e for e in p2.validate("nastran", "mystran").errors)


def test_mechanism_is_caught_by_displacement_size():
    m, p = _block_with_spider(False)
    fe = p.build()
    res = Results()
    st = next(s for s in fe.steps if s["name"] == "s")
    r = StepResult("s", "static")
    big = np.zeros((len(fe.node_ids), 6))
    big[:, 2] = 2.5e7
    from gusset import Field

    r.displacement = Field("u", "node", fe.node_ids, big, ("tx", "ty", "tz", "rx", "ry", "rz"))
    res["s"] = r
    with pytest.raises(SolutionCheckError, match="exceeds the model size"):
        check_solution(p, fe, res, "test")
    assert st["kind"] == "static"


def test_hexa_sections_get_an_integration_network(tmp_path):
    m = gs.Model("hex", units="mm-t-s")
    g = m.import_cad(bd.Box(40, 10, 10))
    st = m.materials.add("steel", E="210 GPa", nu=0.3)
    m.mesh_geometry(size=5, order=1, options={"Mesh.RecombineAll": 1, "Mesh.SubdivisionAlgorithm": 2,
                                              "Mesh.Recombine3DAll": 1})
    assert any(b.type.name == "hex8" for b in m.mesh.blocks)
    p = fem.Problem(m)
    p.solid_section("b", st, g.solids)
    p.fix("root", g.face_at((-20, 0, 0)), "xyz")
    p.static("s", loads=[p.pressure(g.face_at((20, 0, 0)), "-10 MPa")])
    decks = p.export("nastran", tmp_path / "h.bdf", dialect="mystran")
    txt = "".join(open(d).read() for d in (decks if isinstance(decks, list) else [decks]))
    assert any(ln.split()[:4] == ["PSOLID", "1", "1", "2"] for ln in txt.splitlines() if ln.startswith("PSOLID"))
    if shutil.which("mystran"):
        r = p.run("nastran", tmp_path / "run", dialect="mystran")
        assert r["s"].displacement.component("tx").values.max() == pytest.approx(10 * 40 / 210000.0, rel=0.02)


def test_calculix_allows_rbe2_on_a_shell_hole_edge():
    m = gs.Model("hole", units="mm-t-s")
    face = (bd.Rectangle(100, 100) - bd.Circle(10)).face()
    g = m.import_cad(face)
    st = m.materials.add("steel", E="210 GPa", nu=0.3, rho="7850 kg/m^3")
    m.mesh_geometry(size=5, order=2, dim=2)
    p = fem.Problem(m)
    p.shell_section("skin", st, thickness=2.0, region=g.faces)
    bolt = p.rigid_coupling("bolt", ref=(0, 0, 0), on=g.edges.where(type="circle"))
    p.fix("bolt", bolt, "all")
    p.static("p", loads=[p.pressure(g.faces, "0.01 MPa")])
    iss = p.validate("calculix")
    assert not any("straight shell nodes" in e for e in iss.errors), iss.errors
    # (round 17: the rim is closed by a stiff disc, so it does not hinge and there is nothing to warn of)
    assert not any("hinge" in w or "translations only" in w for w in iss.warnings), iss.warnings


@pytest.mark.parametrize("sag,refused", [(0.5, True), (1.0, True), (2.0, True), (10.0, False)])
def test_calculix_refuses_rbe2_on_a_nearly_straight_shell_edge(sag, refused):
    """Review pa3 'arc_sag': with translations only, a shallow arc carries the moment about its own
    line through a tiny lever arm (CalculiX ry 1.5x / 3.2x / 10x MYSTRAN for 2 / 1 / 0.5 mm sag)."""
    with bd.BuildSketch() as sk:
        with bd.BuildLine():
            bd.Line((0, -10), (200, -10))
            bd.ThreePointArc((200, -10), (200 + sag, 0), (200, 10))
            bd.Line((200, 10), (0, 10))
            bd.Line((0, 10), (0, -10))
        bd.make_face()
    m = gs.Model("arc", units="mm-t-s")
    g = m.import_cad(sk.sketch.face())
    st = m.materials.add("steel", E="210 GPa", nu=0.3, rho="7850 kg/m^3")
    m.mesh_geometry(size=4, order=2, dim=2)
    p = fem.Problem(m)
    p.shell_section("skin", st, thickness=2.0, region=g.faces)
    p.fix("clamp", g.edge_at((0, 0, 0)), dofs="all")
    tip = p.rigid_coupling("tip", ref=(200, 0, 0), on=g.edges.where(type="circle"))
    p.static("s", loads=[p.moment(tip, (0, "1 N*m", 0))])
    hit = any("straight shell nodes" in e for e in p.validate("calculix").errors)
    assert hit == refused
