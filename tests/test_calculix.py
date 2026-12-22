"""P3: the same Problem solved by CalculiX and by MYSTRAN must agree (and agree with theory)."""
import shutil

import numpy as np
import pytest

import gusset as gs
from gusset import Field, fem
from gusset.backends.calculix import write_inp
from gusset.post import compare

bd = pytest.importorskip("build123d")
needs_ccx = pytest.mark.skipif(shutil.which("ccx") is None, reason="CalculiX not installed")
needs_both = pytest.mark.skipif(shutil.which("ccx") is None or shutil.which("mystran") is None,
                                reason="CalculiX and MYSTRAN needed")
L, B, H = 200.0, 20.0, 20.0
G0 = 9806.65  # mm/s^2


def _cantilever():
    m = gs.Model("cant", units="mm-t-s")
    g = m.import_cad(bd.Box(L, B, H, align=(bd.Align.MIN, bd.Align.CENTER, bd.Align.CENTER)))
    steel = m.materials.add("steel", E="210 GPa", nu=0.3, rho="7850 kg/m^3")
    m.mesh_geometry(size=5, order=2)
    p = fem.Problem(m)
    p.solid_section("beam", steel, g.solids)
    tip = p.distributing_coupling("tip", ref=(L, 0, 0), on=g.face_at((L, 0, 0)))
    p.fix("root", g.face_at((0, 0, 0)), dofs="xyz")
    p.static("bend", loads=[p.force(tip, (0, 0, "-1 kN"))])
    p.static("twist", loads=[p.moment(tip, ("100 N*m", 0, 0))])
    top = g.face_at((L / 2, 0, H / 2))
    ramp = Field("ramp", "node", m.mesh.nodes_on("face", top).ids,
                 0.01 * m.mesh.coords(m.mesh.nodes_on("face", top).ids)[:, 0:1] / L, ("p",))
    p.static("ramp", loads=[p.pressure(top, ramp)])
    p.static("g", loads=[p.gravity((0, 0, "-10 g_0"))])
    p.modal("modes", n_modes=4)
    return m, p, tip


@pytest.fixture(scope="module")
def solved(tmp_path_factory):
    if shutil.which("ccx") is None or shutil.which("mystran") is None:
        pytest.skip("CalculiX and MYSTRAN needed")
    m, p, tip = _cantilever()
    d = tmp_path_factory.mktemp("ccx")
    return m, p, tip, {"ccx": p.run("calculix", d / "ccx"), "mys": p.run("nastran", d / "mys", dialect="mystran")}


def test_inp_deck_structure(tmp_path):
    m, p, tip = _cantilever()
    p.point_mass("pm", tip, "1 kg")
    path, rot_of = write_inp(p.build(), p, tmp_path / "c.inp", "c")
    txt = path.read_text()
    assert "*EQUATION" in txt and "*FREQUENCY" in txt and txt.count("*STEP") == 5
    assert "PM0,GRAV" in txt and "PI0,GRAV" not in txt  # gravity on point masses, never on rotary inertia
    assert tip.ref.node_id in rot_of and all(len(f) <= 20 for ln in txt.splitlines() if not ln.startswith("**")
                                            for f in ln.split(","))


@needs_both
def test_static_agrees_with_mystran_and_theory(solved):
    m, p, tip, r = solved
    nid = tip.ref.node_id
    for step in ("bend", "twist", "ramp", "g"):
        c = compare(r["mys"][step].displacement, r["ccx"][step].displacement)
        assert c.rel_max_diff.max() < 1e-5, (step, c)
    uz = r["ccx"]["bend"].displacement.at([nid])[0][2]
    E, I, nu = 210000.0, B * H**3 / 12, 0.3
    timoshenko = -1000 * L**3 / (3 * E * I) - 1000 * L / (5 / 6 * B * H * E / (2 * (1 + nu)))
    assert uz == pytest.approx(timoshenko, rel=0.01)
    assert r["ccx"]["twist"].displacement.at([nid])[0][3] == pytest.approx(
        r["mys"]["twist"].displacement.at([nid])[0][3], rel=1e-6)


@needs_both
def test_reactions_are_true_reactions(solved):
    m, p, tip, r = solved
    mass = p.mass_properties()["mass"]
    assert mass == pytest.approx(L * B * H * 7.85e-9, rel=1e-12)
    for k in ("ccx", "mys"):
        assert r[k]["g"].spc_force.total()[2] == pytest.approx(10 * G0 * mass, rel=1e-6)
        assert r[k]["bend"].spc_force.total()[2] == pytest.approx(1000.0, rel=1e-6)
        n_fixed = len(m.mesh.nodes_on("face", m.geometry.face_at((0, 0, 0))))
        assert len(r[k]["g"].spc_force.ids) == n_fixed


@needs_both
def test_modal_agrees(solved):
    m, p, tip, r = solved
    np.testing.assert_allclose(r["ccx"]["modes"].frequencies, r["mys"]["modes"].frequencies, rtol=1e-5)
    E, I, rhoA = 210000.0, B * H**3 / 12, 7.85e-9 * B * H
    f1 = 1.875104**2 / (2 * np.pi * L**2) * np.sqrt(E * I / rhoA)  # Euler-Bernoulli
    assert r["ccx"]["modes"].frequencies[0] == pytest.approx(f1, rel=0.02)


@needs_both
def test_point_mass_gravity_and_modal(tmp_path):
    m = gs.Model("pm", units="mm-t-s")
    g = m.import_cad(bd.Box(L, B, H, align=(bd.Align.MIN, bd.Align.CENTER, bd.Align.CENTER)))
    al = m.materials.add("al", E="70 GPa", nu=0.33, rho="2700 kg/m^3")
    m.mesh_geometry(size=8, order=2)
    p = fem.Problem(m)
    p.solid_section("beam", al, g.solids)
    tip = p.rigid_coupling("tip", ref=(L + 20, 0, 0), on=g.face_at((L, 0, 0)))
    p.point_mass("box", tip, "0.5 kg", inertia=("1e-4 kg*m^2",) * 3 + (0, 0, 0))
    p.fix("root", g.face_at((0, 0, 0)), dofs="xyz")
    p.static("g", loads=[p.gravity(("5 g_0", 0, "-5 g_0"))])
    p.modal("modes", n_modes=3)
    mass = p.mass_properties()["mass"]
    rc, rm = p.run("calculix", tmp_path / "c"), p.run("nastran", tmp_path / "m", dialect="mystran")
    for r in (rc, rm):
        np.testing.assert_allclose(r["g"].spc_force.total()[:3], [-5 * G0 * mass, 0, 5 * G0 * mass],
                                   rtol=1e-6, atol=1e-3)
    np.testing.assert_allclose(rc["modes"].frequencies, rm["modes"].frequencies, rtol=1e-4)
    assert compare(rm["g"].displacement, rc["g"].displacement).rel_max_diff.max() < 1e-5


@needs_ccx
@pytest.mark.parametrize("backend,dialect,order,tol", [("calculix", None, 2, 0.02), ("nastran", "mystran", 1, 0.03)])
def test_shell_plate_navier(tmp_path, backend, dialect, order, tol):
    """Simply supported square plate under uniform pressure (MYSTRAN has no CTRIA6: tri3 there)."""
    if backend == "nastran" and shutil.which("mystran") is None:
        pytest.skip("MYSTRAN not installed")
    a, t, q = 100.0, 2.0, 0.01
    m = gs.Model("plate", units="mm-t-s")
    g = m.import_cad(bd.Rectangle(a, a, align=(bd.Align.MIN, bd.Align.MIN)).face())
    steel = m.materials.add("steel", E="210 GPa", nu=0.3, rho="7850 kg/m^3")
    m.mesh_geometry(size=5 if order == 2 else 2.5, order=order, dim=2)
    p = fem.Problem(m)
    p.shell_section("skin", steel, thickness=t, region=g.faces)
    p.fix("ss", g.edges, dofs="z")
    p.fix("pin", g.vertex_at((0, 0, 0)), dofs="xy")
    p.fix("roll", g.vertex_at((a, 0, 0)), dofs="y")
    p.static("p", loads=[p.pressure(g.faces, f"{q} MPa")])
    D = 210000.0 * t**3 / (12 * (1 - 0.09))
    w_navier = 0.00406235 * q * a**4 / D
    r = p.run(backend, tmp_path / backend, dialect=dialect)
    u = r["p"].displacement
    assert set(u.ids.tolist()) <= set(m.mesh.node_ids.tolist())  # results live on the shell nodes
    centre = int(u.ids[np.argmin(np.linalg.norm(m.mesh.coords(u.ids)[:, :2] - a / 2, axis=1))])
    assert abs(u.at([centre])[0][2]) == pytest.approx(w_navier, rel=tol)
    assert abs(r["p"].spc_force.total()[2]) == pytest.approx(q * a * a, rel=1e-6)


@needs_both
def test_reaction_at_fixed_rbe2_reference(tmp_path):
    """The clamp is an RBE2 reference point: CalculiX prints RF = 0 there (no elements); the
    reaction is what the MPCs carry. Loads on the fixed reference itself must count too."""
    m = gs.Model("fr", units="mm-t-s")
    g = m.import_cad(bd.Box(100, 20, 20, align=(bd.Align.MIN, bd.Align.CENTER, bd.Align.CENTER)))
    st = m.materials.add("steel", E="210 GPa", nu=0.3, rho="7850 kg/m^3")
    m.mesh_geometry(size=8, order=2)
    p = fem.Problem(m)
    p.solid_section("b", st, g.solids)
    root = p.rigid_coupling("root", ref=(-10, 0, 0), on=g.face_at((0, 0, 0)))
    tip = p.distributing_coupling("tip", ref=(100, 0, 0), on=g.face_at((100, 0, 0)))
    p.fix("clamp", root, "all")
    p.static("s", loads=[p.force(tip, (0, "100 N", "-200 N")), p.moment(tip, ("5 N*m", 0, 0)),
                         p.force(root, (0, 0, "50 N"))])
    p.static("g", loads=[p.gravity((0, 0, "-1 g_0"))])
    expect = [0, -100, 150, -5000, -22000, -11000]  # about the reference point (-10, 0, 0)
    mass = p.mass_properties()
    for be, d in (("calculix", None), ("nastran", "mystran")):
        r = p.run(be, tmp_path / be, dialect=d)
        R = r["s"].spc_force
        assert list(R.ids) == [root.ref.node_id]
        np.testing.assert_allclose(R.values[0], expect, rtol=1e-5, atol=1e-2)
        Rg = r["g"].spc_force.values[0]
        assert Rg[2] == pytest.approx(mass["mass"] * G0, rel=1e-6)
        assert Rg[4] == pytest.approx(-mass["mass"] * G0 * (mass["cg"][0] + 10), rel=1e-5)
