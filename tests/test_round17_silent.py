"""Round 17: wrong results without a word, found by the bracket evaluation of 2026-12-21 (F1-F4, F6-F8, F17, F19).
Each of these ran to the end and returned a wrong number."""

import shutil
import warnings

import numpy as np
import pytest
from build123d import Align, Axis, Box, Cylinder, Location, Pos, Rotation

import gusset as gs
from gusset import fem
from gusset.core.fields import StaleResultError
from gusset.fem import carry
from gusset.post import Check, compare, envelope, margins, recover_stress, write_report

pytestmark = pytest.mark.needs_gmsh
ccx = pytest.mark.needs_solver("ccx")
G = (Align.MIN, Align.CENTER, Align.MIN)


def al(m):
    return m.materials.add("al", E="70 GPa", nu=0.33, rho="2700 kg/m^3", yield_strength="300 MPa")


def link(rev="A", length=100):
    s = Box(length, 20, 10) - Pos(-35, 0, 0) * Cylinder(3, 20) - Pos(35, 3, 0) * Cylinder(2, 20)
    if rev == "B":
        s = s - Pos(0, 0, 0) * Cylinder(1.5, 20)  # a vent hole: every later face number shifts
    return s.solids()[0]


def link_problem(shape, size=5):
    m = gs.Model("link")
    m.import_cad(shape)
    al(m)
    m.patches.add("bolt", m.features.holes(diameter="6 mm").faces)
    m.patches.add("load", m.features.holes(diameter="4 mm").faces)
    m.mesh_geometry(size, order=2)
    p = fem.Problem(m)
    p.solid_section("s", "al", m.geometry.solids)
    p.fix("bolt", m.patches["bolt"])
    c = p.rigid_coupling("load", (35, 3, 0), m.patches["load"])
    p.static("a", [p.force(c, (0, 0, "10 N"))])
    return m, p


def beam(size=5, order=2):
    m = gs.Model("b")
    m.import_cad(Box(100, 20, 10))
    al(m)
    m.mesh_geometry(size, order=order)
    p = fem.Problem(m)
    p.solid_section("s", "al", m.geometry.solids)
    p.fix("root", m.geometry.faces.where(x=-50))
    c = p.rigid_coupling("tip", (50, 0, 0), m.geometry.faces.where(x=50))
    p.static("a", [p.force(c, (0, 0, "100 N"))])
    return m, p, c


def centre(m, p, k=0):
    return m.mesh.coords(p.build().rigid[k][3]).mean(axis=0)


# ---- F1: selections of an older geometry ------------------------------------------------------

def test_a_problem_follows_its_patches_onto_a_revision():
    m, p = link_problem(link())
    old = m.patches["load"].ids.tolist()
    m.replace_geometry(link("B"))
    assert m.patches["load"].ids.tolist() != old  # (the case is only a case when the numbers shift)
    assert centre(m, p) == pytest.approx([35, 3, 0], abs=0.5)
    assert not p.validate("calculix").errors
    fresh = fem.Problem(m)
    c = fresh.rigid_coupling("load", (35, 3, 0), m.patches["load"])
    assert p.couplings["load"].on == c.on


def test_unnamed_selections_are_followed_through_the_history():
    m = gs.Model("b")
    m.import_cad(link())
    al(m)
    p = fem.Problem(m)
    p.solid_section("s", "al", m.geometry.solids)
    p.fix("end", m.geometry.faces.where(x=-50))
    c = p.rigid_coupling("load", (35, 3, 0), m.features.holes(diameter="4 mm").faces)
    p.static("a", [p.force(c, (0, 0, "10 N"))])
    m.fill_holes(m.features.holes(diameter="6 mm"))  # an operation
    m.replace_geometry(Box(100, 20, 10) - Pos(-35, 0, 0) * Cylinder(3, 20) - Pos(35, 3, 0) * Cylinder(2, 20)
                       - Cylinder(1.5, 20))  # and a revision
    m.mesh_geometry(5, order=2)
    assert centre(m, p) == pytest.approx([35, 3, 0], abs=0.5)
    ends = m.mesh.coords(p.build().fixes["end"][1])
    assert np.allclose(ends[:, 0], -50)


def test_what_cannot_be_followed_is_refused_by_name():
    m, p = link_problem(link())
    p.fix("vent", m.features.holes(diameter="4 mm").faces)  # (unnamed)
    with pytest.warns(gs.RevisionLost):
        m.replace_geometry(Box(100, 20, 10) - Pos(-35, 0, 0) * Cylinder(3, 20))  # the Ø4 hole is gone
    err = "\n".join(p.validate("calculix").errors)
    assert "coupling 'load'" in err and "patch 'load' holds nothing" in err
    assert "fix 'vent'" in err and "not found" in err
    assert "fix 'bolt'" not in err
    with pytest.raises(fem.ProblemError, match="cannot|not everything"):
        p.build()


def test_a_bolt_hole_that_moved_under_its_reference_point_is_said():
    m, p = link_problem(link())
    with pytest.warns(gs.RevisionWarning):
        m.replace_geometry(Box(100, 20, 10) - Pos(-35, 0, 0) * Cylinder(3, 20) - Pos(32, 3, 0) * Cylinder(2, 20))
    w = "\n".join(p.validate("calculix").warnings)
    assert "coupling 'load': its faces moved by 3 within the part, its reference point 'load' did not" in w
    assert "coupling 'bolt'" not in w


def test_another_part_is_not_a_revision():
    m, p, _ = beam()
    m.import_cad(Box(100, 20, 12))
    m.mesh_geometry(5, order=2)
    with pytest.raises(fem.ProblemError, match="another part"):
        p.build()


def test_node_sets_do_not_survive_a_remesh():
    m, p, _ = beam()
    p.fix("pick", m.mesh.nodes_on("face", m.geometry.faces.where(z=5)))
    p.build()
    m.mesh_geometry(5, order=2)  # the same mesh again: same nodes
    p.build()
    m.mesh_geometry(4, order=2)
    with pytest.raises(fem.ProblemError, match="fix 'pick': node set of an earlier mesh"):
        p.build()


def test_a_flagged_patch_is_said_by_validate():
    m, p = link_problem(link())
    p.remove("bolt")
    m.patches.add("bolt", m.features.holes(diameter=("5 mm", "7 mm")).faces, replace=True)
    p.fix("bolt", m.patches["bolt"])
    with pytest.warns(gs.RevisionWarning):
        m.replace_geometry(Box(100, 20, 10) - Pos(-35, 0, 0) * Cylinder(3.3, 20) - Pos(35, 3, 0) * Cylinder(2, 20))
    assert m.patches.info("bolt").flagged
    assert any("patch 'bolt' is flagged" in w for w in p.validate("calculix").warnings)
    m.patches.acknowledge("bolt")
    assert not any("is flagged" in w for w in p.validate("calculix").warnings)


# ---- F8: the revision arrives in other axes -----------------------------------------------------

def turned(s, angle=37, axis=(1, 2, 3), to=(800, -200, 1400)):
    return s.rotate(Axis((0, 0, 0), axis), angle).moved(Location(to))


def test_a_moved_part_leaves_no_load_behind():
    m, p = link_problem(link())
    m.add_cs(gs.CoordinateSystem.from_axes((35, 3, 0), z=(0, 0, 1), x=(1, 0, 0), name="hole"))
    with pytest.warns(gs.RevisionWarning, match="coordinate system.*hole.*move_cs"):
        rep = m.replace_geometry(turned(link()))
    T = rep.transform
    assert T.shape == (4, 4) and np.allclose(T[:3, 3], (800, -200, 1400))
    err = "\n".join(p.validate("calculix").errors)
    assert "follow_part" in err and "reference point 'load'" in err and "force in step 'a'" in err
    m.move_cs(T)
    f = m.patches["load"].ids[0] - 1  # the bore: its axis runs through the moved origin
    ax = m.cs["hole"].axes[2]
    d = np.asarray(m.geometry.face_table.axis_origin[f]) - m.cs["hole"].origin
    assert np.linalg.norm(d - np.dot(d, ax) * ax) < 0.5


@ccx
def test_follow_part_gives_the_same_answer_in_the_new_axes(tmp_path):
    m, p = link_problem(link(), size=4)
    c = p.couplings["load"]
    p.steps["a"].loads.append(p.moment(c, ("30 N*mm", 0, "50 N*mm")))
    p.point_mass("pm", c, "2 kg", ("40 kg*mm^2", "90 kg*mm^2", "70 kg*mm^2", "5 kg*mm^2", 0, 0))
    p.static("g", [p.gravity((0, "10 m/s^2", "-50 m/s^2"))])
    I0 = p.masses["pm"].inertia
    r0 = p.run("calculix", tmp_path / "a")
    m.replace_geometry(turned(link()))
    T = p.follow_part()
    R = T[:3, :3]
    I1 = np.array(p.masses["pm"].inertia)
    A = np.array([[I0[0], I0[3], I0[5]], [I0[3], I0[1], I0[4]], [I0[5], I0[4], I0[2]]])
    assert np.allclose([I1[0], I1[3], I1[4]], [(R @ A @ R.T)[0, 0], (R @ A @ R.T)[0, 1], (R @ A @ R.T)[1, 2]])
    r1 = p.run("calculix", tmp_path / "b")
    for s in ("a", "g"):
        u0 = r0[s].displacement.magnitude().max()[1]
        assert r1[s].displacement.magnitude().max()[1] == pytest.approx(u0, rel=5e-3)
        F0, F1 = r0.checks[s]["applied_F"], r1.checks[s]["applied_F"]
        assert np.allclose(R @ F0, F1, rtol=1e-3, atol=1e-3 * np.linalg.norm(F0))
    # and in global axes: points move, directions stay
    m2, p2 = link_problem(link())
    m2.replace_geometry(turned(link()))
    p2.follow_part(loads="global")
    assert np.allclose(p2.steps["a"].loads[0].value, (0, 0, 10))
    assert np.allclose(p2.refs["load"].xyz, T[:3, :3] @ (35, 3, 0) + T[:3, 3])


def test_directions_that_cannot_be_turned_are_refused_whole():
    m, p = link_problem(link())
    p.fix("guide", m.geometry.faces.where(x=50), "y")
    m.replace_geometry(turned(link()))
    x0 = p.refs["load"].xyz.copy()
    with pytest.raises(fem.ProblemError, match=r"fix 'guide' \(dofs 2\).*Nothing was changed"):
        p.follow_part()
    assert np.array_equal(p.refs["load"].xyz, x0)
    # a quarter turn can: y becomes -x
    m, p = link_problem(link())
    p.fix("guide", m.geometry.faces.where(x=50), "y")
    m.replace_geometry(turned(link(), 90, (0, 0, 1), (500, 0, 0)))
    p.follow_part()
    assert p.fixes["guide"].dofs == "1"
    assert carry.turn_dofs("126", np.array([[0, 0, 1], [1, 0, 0], [0, 1, 0]])) == "234"


def test_a_revision_in_place_needs_nothing():
    m, p = link_problem(link())
    assert m.replace_geometry(link("B")).transform is None
    assert not p.validate("calculix").errors


# ---- F2: the built model follows the definition ---------------------------------------------------

def test_every_change_reaches_the_solver():
    m, p, c = beam()
    pm = p.point_mass("pm", c, "1 kg")
    s = p.steps["a"]
    seen = [p.digest()]

    def changed():
        p.build()
        seen.append(p.digest())
        assert seen[-1] != seen[-2]
        return p.build()

    s.loads[0] = p.force(c, (0, 0, "1 kN"))
    assert changed().steps[0]["nodal"][c.ref.node_id][2] == pytest.approx(1000)
    s.loads[0].value = np.array([0, 0, 5.0])
    assert changed().steps[0]["nodal"][c.ref.node_id][2] == pytest.approx(5)
    pm.mass = 4e-3
    assert changed().masses[0][2] == pytest.approx(4e-3)
    p.fixes["root"].dofs = "123456"
    assert changed().fixes["root"][0] == "123456"
    m.materials["al"].E = 1.0
    changed()
    c.ref.xyz = np.array([55.0, 0, 0])
    assert changed().ref_nodes["tip"][1][0] == 55
    g = p._ref((55, 0, 0), "gnd")
    p.fix("gnd", g, "all")
    p.build()
    p.spring("k", c, g, (1e6, 1e6, 1e6))
    assert len(changed().springs) == 1
    del p.steps["a"]
    p.static("a", [p.force(c, (0, 0, "7 N"))])
    assert changed().steps[0]["nodal"][c.ref.node_id][2] == pytest.approx(7)
    assert p.build() is p.build()  # and nothing is built twice for nothing


def test_things_can_be_taken_out_and_defined_again():
    m, p, c = beam()
    with pytest.raises(fem.ProblemError, match="reference point is used by a load in step 'a'"):
        p.remove("tip")
    p.remove("a")
    p.remove("tip")
    assert not p.refs and not p.couplings
    p.solid_section("t", "al", m.geometry.solids)
    p.remove("s")
    p.solid_section("s", "al", m.geometry.solids)
    assert len({s.id for s in p.sections.values()}) == 2  # (ids were handed out twice after a removal)
    with pytest.raises(KeyError):
        p.remove("nope")


# ---- F3: results belong to a mesh -----------------------------------------------------------------

@ccx
def test_results_are_refused_on_another_mesh(tmp_path):
    m, p, _ = beam()
    r5 = p.run("calculix", tmp_path / "5")
    chk = [Check("y", m.geometry.solids)]
    a5 = margins(p, r5, chk).rows[0].applied
    m.mesh_geometry(5, order=2)  # the same mesh made again is the same mesh
    assert margins(p, r5, chk).rows[0].applied == a5
    m.mesh_geometry(4, order=2)
    r4 = p.run("calculix", tmp_path / "4")
    t4 = margins(p, r4, chk)
    for f in (lambda: margins(p, r5, chk), lambda: write_report(p, r5, t4, tmp_path / "r.html", figures=False),
              lambda: gs.viz.show(m.mesh, field=r5["a"].stress_nodal, screenshot=tmp_path / "x.png"),
              lambda: compare(r5["a"].displacement, r4["a"].displacement),
              lambda: envelope({"a": r5["a"].stress_nodal, "b": r4["a"].stress_nodal}, "von_mises"),
              lambda: recover_stress(p, r5["a"].displacement)):
        with pytest.raises(StaleResultError, match="mesh"):
            f()


@ccx
def test_the_report_says_when_the_problem_was_changed_after_the_run(tmp_path):
    m, p, c = beam()
    r = p.run("calculix", tmp_path / "r")
    t = margins(p, r, [Check("y", m.geometry.solids)])
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        warnings.simplefilter("ignore", ResourceWarning)
        text = write_report(p, r, t, tmp_path / "a.html", figures=False).read_text()
    assert "was changed after" not in text
    p.steps["a"].loads[0] = p.force(c, (0, 0, "200 N"))
    with pytest.warns(UserWarning, match="was changed after"):
        text = write_report(p, r, t, tmp_path / "b.html", figures=False).read_text()
    assert "was changed after these results were computed" in text


# ---- F4: mid edges stand for the faces they lie on ---------------------------------------------------

def flange_on_base(pocket=True):
    s = Box(110, 80, 6, align=G) + Pos(80, 0, 0) * Box(5, 64, 76, align=G)
    if pocket:
        s = s - Pos(51, 0, 2.5) * Box(38, 26, 10, align=(Align.CENTER, Align.CENTER, Align.MIN))

    def bore(y, z, d):
        return Pos(82.5, y, z) * Rotation(0, 90, 0) * Cylinder(d / 2, 30)

    s = s - bore(0, 48, 30)
    for a in np.radians([30, 150, 270]):
        s = s - bore(21 * np.cos(a), 48 + 21 * np.sin(a), 4.5)
    return s.solids()[0]


@pytest.mark.parametrize("pocket", [False, True])
def test_bolt_bores_map_to_their_own_edges_only(pocket):
    m = gs.Model("f")
    m.import_cad(flange_on_base(pocket))
    mid = m.midsurface()
    mp = mid.map(m.features.holes(diameter="4.5 mm").faces)
    et = mid.geometry.edge_table
    assert sorted(round(float(et.radius[e - 1]), 3) for e in mp.edges.ids) == [2.25, 2.25, 2.25]
    assert mp.near == ()
    big = mid.map(m.features.holes(diameter="30 mm").faces)
    assert {round(float(et.radius[e - 1]), 3) for e in big.edges.ids} == {15.0}


def test_a_counterbore_still_finds_its_bore_edge():
    m = gs.Model("c")
    s = Box(60, 40, 6, align=G) - Pos(30, 0, 0) * Cylinder(2.75, 20) - Pos(30, 0, 4.5) * Cylinder(
        5, 10, align=(Align.CENTER, Align.CENTER, Align.MIN))
    m.import_cad(s.solids()[0])
    mid = m.midsurface()
    seat = m.geometry.faces.where(type="cylinder", radius=5)
    mp = mid.map(seat)
    assert len(mp.edges) == 1 and mp.near == tuple(mp.edges.ids)
    assert mid.geometry.edge_table.radius[mp.edges.ids[0] - 1] == pytest.approx(2.75)


# ---- F6, F17, F19, F7: said, not swallowed --------------------------------------------------------

@ccx
def test_linear_tets_and_other_warnings_are_said_on_a_run(tmp_path):
    _m, p, _c = beam(order=1)
    assert any("tet4" in w and "order=2" in w for w in p.validate("calculix").warnings)
    with pytest.warns(UserWarning, match="linear tetrahedra"):
        p.run("calculix", tmp_path)
    assert not beam()[1].validate("calculix").warnings


def test_raw_lines_reach_the_calculix_deck(tmp_path):
    _m, p, _c = beam()
    p.modal("mo", 2)
    p.raw("calculix", bulk=["*INITIAL CONDITIONS, TYPE=TEMPERATURE", "NALL,20."], case=["** in every step"],
          executive=["** on top"])
    L = p.export("calculix", tmp_path / "a.inp")[0].read_text().splitlines()
    first = next(i for i, x in enumerate(L) if x.startswith("*STEP"))
    assert L.index("** on top") < L.index("*INITIAL CONDITIONS, TYPE=TEMPERATURE") < first
    assert L.count("** in every step") == 2 and L[-2] == "** in every step"
    with pytest.raises(fem.ProblemError, match="unknown backend 'ccx'"):
        p.raw("ccx", bulk=["x"])
    with pytest.raises(fem.ProblemError, match="list"):
        p.raw("calculix", bulk="*NODE")


def test_elastic_constants_that_are_not_used_are_said():
    m, p, _c = beam()
    with pytest.raises(ValueError, match="isotropic"):
        m.materials.add("cfrp", E1="135 GPa", E2="9 GPa", nu=0.3)
    m.materials["al"].extra.update(E1=135e3, nu12=0.3, colour="grey")
    w = "\n".join(p.validate("calculix").warnings)
    assert "['E1', 'nu12'] in extra= are not used" in w


def test_a_density_in_the_wrong_unit_is_said():
    m = gs.Model("u")
    with pytest.warns(UserWarning, match="rho.*unit slip"):
        m.materials.add("al", E="70 GPa", nu=0.33, rho=2700)
    with pytest.warns(UserWarning, match="E .*unit slip"):
        m.materials.add("al2", E=70e9, nu=0.33)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        for name, E, rho in (("foam", "5 MPa", "30 kg/m^3"), ("rubber", "1 MPa", "1100 kg/m^3"),
                             ("tungsten", "411 GPa", "19300 kg/m^3"), ("diamond", "1.1 TPa", "3500 kg/m^3")):
            m.materials.add(name, E=E, nu=0.3, rho=rho)


def test_rotary_inertia_takes_three_values():
    _m, p, c = beam()
    pm = p.point_mass("pm", c, "1 kg", ("1 kg*mm^2", "2 kg*mm^2", "3 kg*mm^2"))
    assert len(pm.inertia) == 6 and pm.inertia[3:] == (0, 0, 0)
    with pytest.raises(fem.ProblemError, match="3 values"):
        p.point_mass("pm2", c, "1 kg", (1, 2))


@pytest.mark.skipif(not shutil.which("mystran"), reason="mystran not on PATH")
def test_stress_recovery_does_not_pass_thermal_strain_off_as_stress(tmp_path):
    m = gs.Model("b")
    m.import_cad(Box(40, 20, 10))
    m.materials.add("al", E="70 GPa", nu=0.33, rho="2700 kg/m^3", alpha="23.4e-6 1/K", ref_temp=0.0)
    m.mesh_geometry(5, order=2)
    g = m.geometry
    p = fem.Problem(m)
    p.solid_section("s", "al", g.solids)
    for k, (f, d) in enumerate(((dict(x=-20), "x"), (dict(y=-10), "y"), (dict(z=-5), "z"))):
        p.fix(f"f{k}", g.faces.where(**f), d)
    p.static("hot", [p.force(g.faces.where(x=20), (1e-6, 0, 0))])
    p.raw("nastran", case=["TEMPERATURE(LOAD) = 77"], bulk=["TEMPD,77,100.0"])
    with pytest.warns(UserWarning, match="alpha dT is not known"):
        r = p.run("nastran", tmp_path, dialect="mystran")["hot"]
    assert r.stress_nodal is None  # unknown, not 482 MPa
    assert float(abs(r.stress["xx"]).max()) < 1e-2


# ---- a part that nothing holds --------------------------------------------------------------------

def test_a_piece_without_support_is_an_error_before_the_solver():
    m = gs.Model("two")
    from build123d import Compound

    m.import_cad(Compound([Box(20, 20, 10), Pos(40, 0, 0) * Box(20, 20, 10)]))
    al(m)
    m.mesh_geometry(5, order=2)
    p = fem.Problem(m)
    p.solid_section("s", "al", m.geometry.solids)
    p.fix("end", m.geometry.faces.where(x=-10))
    f = m.geometry.faces.where(x=50)
    p.static("a", [p.force(f, (0, 0, "1 N"))])
    p.modal("mo", 3)
    iss = p.validate("calculix")
    assert any("2 separate pieces and 1 of them has no support" in e and "(40, 0, 0)" in e for e in iss.errors)
    assert any("step 'mo'" in w and "no support" in w for w in iss.warnings)
    both = m.geometry.faces.where(x=10) | m.geometry.faces.where(x=30)
    p.rigid_coupling("tie", (20, 0, 0), both)
    assert not p.validate("calculix").errors
