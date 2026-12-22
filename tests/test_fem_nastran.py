"""P2: FEM problem -> Nastran deck -> MYSTRAN -> OP2 -> Fields, checked against theory/NAFEMS."""
import shutil

import numpy as np
import pytest

import gusset as gs
from gusset import Field, fem
from gusset.backends.nastran.cards import card, parse_real, real
from gusset.post import recover_stress

bd = pytest.importorskip("build123d")
needs_mystran = pytest.mark.skipif(shutil.which("mystran") is None, reason="MYSTRAN not installed")


def cantilever(tmp_path, order=2):
    L, b, h = 200.0, 20.0, 20.0
    m = gs.Model("cantilever", units="mm-t-s")
    g = m.import_cad(bd.Box(L, b, h, align=(bd.Align.MIN, bd.Align.CENTER, bd.Align.CENTER)))
    steel = m.materials.add("steel", E="210 GPa", nu=0.3, rho="7850 kg/m^3")
    m.mesh_geometry(size=5, order=order)
    p = fem.Problem(m)
    p.solid_section("beam", steel, g.solids)
    tip = p.distributing_coupling("tip", ref=(L, 0, 0), on=g.face_at((L, 0, 0)))
    p.fix("root", g.face_at((0, 0, 0)), dofs="xyz")
    p.static("bend", loads=[p.force(tip, (0, 0, "-1 kN"))])
    p.modal("modes", n_modes=4)
    return m, p, tip


def test_field_formatting():
    for x in (0.0, 1.0, -2.5e-7, 210000.0, 7.85e-9, 1 / 3, -9810.0, 1e20):
        s = real(x)
        assert len(s) <= 8 and "." in s and parse_real(s) == pytest.approx(x, rel=5e-3, abs=1e-30)
        assert parse_real(real(x, 16)) == pytest.approx(x, rel=1e-9, abs=1e-30)
    assert card("CTETRA", 1, 1, *range(1, 11)).splitlines()[1].startswith(" " * 8)


def test_validation_catches_setup_errors(tmp_path):
    m = gs.Model()
    g = m.import_cad(bd.Box(10, 10, 10))
    m.materials.add("al", E="70 GPa")  # no nu
    m.mesh_geometry(size=5)
    p = fem.Problem(m)
    p.solid_section("s", "al", g.solids)
    p.static("s1", loads=[p.pressure(g.face_at((0, 0, 5)), "1 MPa")])
    iss = p.validate("nastran", "msc")
    assert any("lacks" in e for e in iss.errors)
    assert any("no constraints" in e for e in iss.errors)
    with pytest.raises(fem.ProblemError):
        p.export("nastran", tmp_path / "x.bdf")


def test_pressure_loads_balance_and_pload4(tmp_path):
    m = gs.Model()
    g = m.import_cad(bd.Cylinder(20, 50))
    steel = m.materials.add("steel", E="210 GPa", nu=0.3)
    m.mesh_geometry(size=6, order=2)
    p = fem.Problem(m)
    p.solid_section("s", steel, g.solids)
    p.fix("base", g.faces.where(z=-25), "xyz")
    p.static("p", loads=[p.pressure(g.faces.where(type="cylinder"), "2 MPa"),
                         p.pressure(g.faces.where(z=25), "3 MPa")])
    st = p.build().steps[0]
    total = sum(v[:3] for v in st["nodal"].values())
    np.testing.assert_allclose(total, [0, 0, -3 * np.pi * 400], atol=1e-4 * 3 * np.pi * 400)  # tri6 area of a disc
    deck = p.export("nastran", tmp_path / "msc.bdf", dialect="msc")[0].read_text()
    assert deck.count("PLOAD4") == len(st["pressure_faces"]) and "\nFORCE" not in deck
    deck_m = p.export("nastran", tmp_path / "my.bdf", dialect="mystran")[0].read_text()
    assert "PLOAD4" not in deck_m and "FORCE*" in deck_m


def test_rbe2_rbe3_mass_cards(tmp_path):
    m, p, tip = cantilever(tmp_path, order=1)
    p.rigid_coupling("tip_spider", ref=(210, 0, 0), on=m.geometry.face_at((200, 0, 0)))
    p.point_mass("motor", at=tip, mass="2 kg", inertia=("1 kg*m^2", "1 kg*m^2", "1 kg*m^2", 0, 0, 0))
    deck = p.export("nastran", tmp_path / "c.bdf", dialect="msc")
    txt = "".join(d.read_text() for d in deck)
    assert "RBE2" in txt and "RBE3" in txt and "CONM2*" in txt and "EIGRL" in txt
    assert len(deck) == 2  # SOL 101 and SOL 103 decks


@needs_mystran
def test_cantilever_matches_beam_theory(tmp_path):
    m, p, tip = cantilever(tmp_path)
    res = p.run("nastran", tmp_path / "run", dialect="mystran")
    E, b, h, L = 210000.0, 20.0, 20.0, 200.0
    I, A, G = b * h**3 / 12, b * h, 210000.0 / 2.6
    timoshenko = 1000 * L**3 / (3 * E * I) + 1000 * L / (5 / 6 * G * A)
    uz = res["bend"].displacement.at([tip.ref.node_id])[0, 2]
    assert uz == pytest.approx(-timoshenko, rel=0.015)  # clamped root face is slightly stiffer
    np.testing.assert_allclose(res["bend"].spc_force.total()[:3], [0, 0, 1000], atol=1e-2)
    f1 = 1.8751**2 / (2 * np.pi) * np.sqrt(E * I / (7.85e-9 * A * L**4))
    f = res["modes"].frequencies
    assert f[0] == pytest.approx(f1, rel=0.01) and f[1] == pytest.approx(f[0], rel=1e-3)  # square section
    assert "bend.stress_nodal" in m.fields and "modes.mode1" in m.fields


@needs_mystran
@pytest.mark.slow
def test_nafems_le10(tmp_path):
    from gusset.testing.refmodels import _quarter_ellipse_ring

    face = _quarter_ellipse_ring(2000, 1000, 3250, 2750)
    m = gs.Model("le10", units="mm-t-s")
    m.import_cad(bd.Compound([bd.Pos(0, 0, -300) * bd.extrude(face, 300), bd.extrude(face, 300)]))
    m.glue()
    g = m.geometry
    mat = m.materials.add("steel", E="210 GPa", nu=0.3)
    outer = g.faces.where(type="extrusion").nearest((3250, 0, 150)) | \
        g.faces.where(type="extrusion").nearest((3250, 0, -150))
    vD = g.vertex_at((2000, 0, 300))
    m.mesh_geometry(size=120, order=2, local={vD: 15, g.edge_at((2000, 0, 150)): 30})
    p = fem.Problem(m)
    p.solid_section("plate", mat, g.solids)
    p.fix("y0", g.faces.where(type="plane", normal=(0, -1, 0)), "y")
    p.fix("x0", g.faces.where(type="plane", normal=(-1, 0, 0)), "x")
    p.fix("outer", outer, "xy")
    p.fix("mid", outer.edges().where(z=0), "z")
    p.static("p1", loads=[p.pressure(g.faces.where(type="plane", z=300), "1 MPa")])
    res = p.run("nastran", tmp_path / "run", dialect="mystran")
    nD = m.mesh.nodes_on("vertex", vD).one()
    syy = res["p1"].stress_nodal.at([nD])[0, 1]
    assert syy == pytest.approx(-5.38, rel=0.02)  # NAFEMS target


def test_recovery_patch_test():
    m = gs.Model()
    g = m.import_cad(bd.Box(10, 7, 5))
    mat = m.materials.add("s", E=1000.0, nu=0.25)
    for order in (1, 2):
        mesh = m.mesh_geometry(size=2.5, order=order)
        p = fem.Problem(m)
        p.solid_section("b", mat, g.solids)
        A = np.array([[1e-3, 2e-4, 0], [0, -3e-4, 5e-4], [1e-4, 0, 2e-3]])
        u = mesh.xyz @ A.T
        U = Field("u", "node", mesh.node_ids, np.hstack([u, 0 * u]), ("tx", "ty", "tz", "rx", "ry", "rz"))
        sn, _ = recover_stress(p, U)
        eps = 0.5 * (A + A.T)
        lam, mu = 1000 * 0.25 / (1.25 * 0.5), 1000 / 2.5
        S = 2 * mu * eps + lam * np.trace(eps) * np.eye(3)
        np.testing.assert_allclose(sn.values[:, :6], np.tile([S[0, 0], S[1, 1], S[2, 2], S[0, 1], S[1, 2], S[2, 0]],
                                                              (len(sn), 1)), atol=1e-12)


def test_p2_review_validation(tmp_path):
    m, p, tip = cantilever(tmp_path, order=1)
    g = m.geometry
    # RBE3 default carries moments; restricting it to translations makes a moment an error
    p.distributing_coupling("t3", ref=(200, 0, 50), on=g.face_at((100, 0, 10)), dofs="xyz")
    p.static("twist", loads=[p.moment(p.couplings["t3"], ("100 N*m", 0, 0))])
    assert any("not connected" in e for e in p.validate("nastran", "msc").errors)
    del p.steps["twist"]
    p.point_mass("float", at=(300, 0, 0), mass="1 kg")
    assert any("not connected to any coupling" in e for e in p.validate("nastran", "msc").errors)
    del p.masses["float"]
    p.fix("bad", tip, dofs="xyz")
    assert any("RBE3 reference" in e for e in p.validate("nastran", "msc").errors)
    del p.fixes["bad"]
    p.rigid_coupling("r1", ref=(100, 30, 0), on=g.face_at((100, 10, 0)))
    p.rigid_coupling("r2", ref=(100, 40, 0), on=g.face_at((100, 10, 0)))
    assert any("share dependent node" in e for e in p.validate("nastran", "msc").errors)
    with pytest.raises(fem.ProblemError, match="already used"):
        p.point_mass("tip", at=(0, 0, 0), mass=1)
    with pytest.raises(ValueError, match="unknown material"):
        m.materials.add("x", e=1)


def test_unconstrained_with_rbe2_is_an_error(tmp_path):
    m = gs.Model()
    g = m.import_cad(bd.Box(50, 10, 10))
    m.materials.add("s", E="210 GPa", nu=0.3)
    m.mesh_geometry(size=5)
    p = fem.Problem(m)
    p.solid_section("s", "s", g.solids)
    c = p.rigid_coupling("spider", ref=(30, 0, 0), on=g.face_at((25, 0, 0)))
    p.static("pull", loads=[p.force(c, ("1 kN", 0, 0))])
    assert any("no constraints" in e for e in p.validate("nastran", "mystran").errors)


@needs_mystran
def test_two_static_steps_and_epsilon(tmp_path):
    from gusset.backends.nastran import _epsilon_errors

    m, p, tip = cantilever(tmp_path, order=1)
    del p.steps["modes"]
    p.static("down", loads=[p.force(tip, (0, 0, "-1 kN"))])
    res = p.run("nastran", tmp_path / "run", dialect="mystran")
    a = res["bend"].displacement.at([tip.ref.node_id])[0, 2]
    b = res["down"].displacement.at([tip.ref.node_id])[0, 2]
    assert a == pytest.approx(b)
    f06 = tmp_path / "x.F06"
    f06.write_text(" *INFORMATION: FOR INTERNAL SUBCASE NUMBER 1 EPSILON ERROR ESTIMATE = -2.44E+00 Based on\n")
    assert _epsilon_errors(f06)
