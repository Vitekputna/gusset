"""Round 17: shells that were wrong or fell apart (bracket evaluation of 2026-12-21: F5, F11, F12, F14, F15).
References: the solid of the same part, or the same shell in a form that needs none of the corrected code."""

import numpy as np
import pytest
from build123d import Align, Box, Circle, Cylinder, Polyline, Pos, Rectangle, Rotation, extrude, make_face

import gusset as gs
from gusset import fem
from gusset.backends.calculix import rim_fans
from gusset.fem.checks import action_points

pytestmark = pytest.mark.needs_gmsh
ccx = pytest.mark.needs_solver("ccx")
C, G = (Align.CENTER, Align.CENTER, Align.MIN), (Align.MIN, Align.CENTER, Align.MIN)


def model(shape):
    m = gs.Model("s")
    m.import_cad(shape)
    m.materials.add("al", E="70 GPa", nu=0.33, rho="2700 kg/m^3")
    return m


def tip(p, r, step, name="load"):
    return r[step].displacement.at([p.build().ref_nodes[name][0]])[0]


def pieces(mesh):
    """Number of connected pieces of a surface mesh."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    c = np.vstack([b.conn[:, :3] for b in mesh.blocks if b.dim == 2])
    a, b = np.repeat(c[:, 0], 2), c[:, 1:].ravel()
    lab = connected_components(coo_matrix((np.ones(len(a)), (a, b)), (mesh.n_nodes,) * 2), directed=False)[1]
    return len(np.unique(lab[np.unique(c)]))


# ---- F5: a stepped plate runs on under a wall across its full width --------------------------------

def pocketed_l(pocket=True):
    s = Box(100, 60, 6, align=G) + Pos(70, 0, 0) * Box(5, 60, 50, align=G)
    if pocket:
        s = s - Pos(35, 0, 2) * Box(40, 30, 10, align=C)
    return (s - Pos(72.5, 0, 35) * Rotation(0, 90, 0) * Cylinder(5, 30)).solids()[0]


def l_problem(m):
    p = fem.Problem(m)
    p.solid_section("s", "al", m.geometry.solids)
    p.fix("end", m.geometry.faces.where(x=0), "xyz")
    c = p.distributing_coupling("load", (90, 0, 35), m.features.holes(diameter="10 mm").faces)
    p.static("z", [p.force(c, (0, 0, "10 N"))])
    return p


@pytest.mark.parametrize("ref", ["thinnest", "largest"])
def test_a_pocketed_base_stays_joined_to_the_wall_across_it(ref):
    m = model(pocketed_l())
    mid = m.midsurface(step_reference=ref)
    assert mid.warnings == [] and mid.report["checks"] == {"lost_area": [], "false_holes": [], "open_corners": []}
    z = 1.0 if ref == "thinnest" else 3.0
    assert mid.geometry.area() == pytest.approx(100 * 60 + 60 * (50 - z) - np.pi * 25, rel=1e-6)
    mid.model.mesh_geometry(4, order=1, dim=2)
    assert pieces(mid.model.mesh) == 1


@ccx
def test_the_pocketed_l_agrees_with_its_solid(tmp_path):
    m = model(pocketed_l())
    m.mesh_geometry(4, order=2)
    p = l_problem(m)
    solid = tip(p, p.run("calculix", tmp_path / "s"), "z")[2]
    mid = m.midsurface()
    q = p.to_shells(mid)
    mid.model.mesh_geometry(3, order=2, dim=2)
    assert not q.validate("calculix").errors
    r = q.run("calculix", tmp_path / "q")  # (was: displacement 4.5e9, "mechanism")
    assert tip(q, r, "z")[2] == pytest.approx(solid, rel=0.02)


# ---- F15: walls and ribs end where they end -------------------------------------------------------

@pytest.mark.parametrize("width", [40, 56, 70])
def test_a_wall_narrower_than_its_base_grows_no_fins(width):
    m = model(Box(110, 80, 6, align=G) + Pos(60, 0, 0) * Box(5, width, 50, align=G))
    mid = m.midsurface()
    g = mid.geometry
    wall = [i for i in range(g.n_faces) if abs(g.face_table.normal[i][0]) > 0.9]
    assert sum(g.face_table.area[i] for i in wall) == pytest.approx(width * 47, rel=1e-6)
    assert max(abs(g.face_table.bbox[i][[1, 4]]).max() for i in wall) == pytest.approx(width / 2, abs=1e-6)
    assert mid.warnings == []
    # no line is left in the base where the fins were
    free = np.flatnonzero(np.diff(g.adjacency.edge_faces.ptr) == 1)
    assert not [i for i in free if abs(g.edge_table.midpoint[i][0] - 62.5) < 1e-6 and g.edge_table.midpoint[i][2] < 4]


def test_a_rib_between_two_plates_ends_on_both():
    s = Box(80, 60, 5, align=G) + Pos(75, 0, 0) * Box(5, 60, 50, align=G)
    prof = make_face(Polyline((30, 0, 5), (30, 0, 9), (75, 0, 45), (75, 0, 5), close=True))
    s = s + extrude(prof, 2, dir=(0, 1, 0), both=True)
    mid = model(s.solids()[0]).midsurface()
    g = mid.geometry
    k = next(i for i in range(g.n_faces) if abs(g.face_table.normal[i][1]) > 0.9)
    lo, hi = g.face_table.bbox[k][:3], g.face_table.bbox[k][3:]
    assert lo[0] == pytest.approx(30, abs=1e-6) and lo[2] == pytest.approx(2.5, abs=1e-6)
    assert hi[0] == pytest.approx(77.5, abs=1e-6)
    assert mid.warnings == []


# ---- F14: regions outside the reference plane -------------------------------------------------------

@pytest.mark.parametrize("floor", [2.0, 2.5, 3.0, 3.1])
@pytest.mark.parametrize("ref", ["thinnest", "largest", "face"])
def test_pocket_floors_are_there_for_every_reference(floor, ref):
    s = Box(110, 80, 6, align=G) - Pos(51, 0, floor) * Box(38, 26, 10, align=C)
    mid = model(s).midsurface(step_reference=ref)
    assert mid.geometry.area() == pytest.approx(8800, rel=1e-9) and mid.geometry.n_faces == 2
    assert mid.report["mass_ratio"] == pytest.approx(1, abs=1e-6) and mid.warnings == []
    assert int((np.diff(mid.geometry.adjacency.edge_faces.ptr) == 2).sum()) == 4  # the floor shares its outline


@pytest.mark.parametrize("ref,z", [("thinnest", 1.0), ("largest", 3.0)])
def test_a_wall_standing_in_a_pocket(ref, z):
    s = Box(110, 80, 6, align=G) - Pos(51, 0, 2) * Box(60, 50, 10, align=C) + Pos(51, 0, 1) * Box(4, 60, 40, align=C)
    mid = model(s.solids()[0]).midsurface(step_reference=ref)
    assert mid.geometry.area() == pytest.approx(8800 + 60 * (41 - z), rel=1e-6)
    assert mid.warnings == []
    mid.model.mesh_geometry(5, order=1, dim=2)
    assert pieces(mid.model.mesh) == 1


# ---- F11: hole rims under rigid spiders do not hinge -----------------------------------------------

def two_bolt_plate():
    s = extrude(Rectangle(100, 40), 6)
    for y in (-12, 12):
        s = s - Pos(-40, y, 0) * Cylinder(3, 30)
    return (s - Pos(40, 0, 0) * Cylinder(4, 30)).solids()[0]


@ccx
def test_a_bolted_plate_agrees_with_its_solid(tmp_path):
    m = model(two_bolt_plate())
    m.mesh_geometry(4, order=2)
    p = fem.Problem(m)
    p.solid_section("s", "al", m.geometry.solids)
    for k, h in enumerate(m.features.holes(diameter="6 mm")):
        c = p.rigid_coupling(f"b{k}", (h.location[0], h.location[1], 3), h.faces)
        p.fix(f"f{k}", c, "all")
    c = p.rigid_coupling("load", (40, 0, 3), m.features.holes(diameter="8 mm").faces)
    p.static("z", [p.force(c, (0, 0, "10 N"))])
    p.static("m", [p.moment(c, ("100 N*mm", "100 N*mm", 0))])
    p.modal("mo", 4)
    rs = p.run("calculix", tmp_path / "s")
    mid = m.midsurface()
    q = p.to_shells(mid)
    for size, order, el, tol in ((3, 2, None, 0.01), (2, 1, "quad", 0.03)):
        mid.model.mesh_geometry(size, order=order, dim=2, element=el)
        r = q.run("calculix", tmp_path / f"q{order}")
        assert tip(q, r, "z")[2] == pytest.approx(tip(p, rs, "z")[2], rel=tol)  # (was +51 %)
        assert np.allclose(tip(q, r, "m")[3:5], tip(p, rs, "m")[3:5], rtol=tol)
        assert np.allclose(r["mo"].frequencies[:3], rs["mo"].frequencies[:3], rtol=tol)
        # the discs are the solver's business only
        own = set(mid.model.mesh.node_ids.tolist()) | {n for n, _x in q.build().ref_nodes.values()}
        assert {int(n) for f in r["z"].fields() + r["mo"].modes for n in f.ids} <= own
        rims = np.unique(np.concatenate([x[3] for x in q.build().rigid]))
        assert not np.isin(r["z"].stress.ids, rims).any()
        assert not [w for w in q.validate("calculix").warnings if "hinge" in w]


def test_which_rims_get_a_disc():
    m = model(two_bolt_plate())
    mid = m.midsurface()
    ring = mid.imprint_washers(mid.map(m.features.holes(diameter="8 mm").faces), 8)
    mm = mid.model
    mm.mesh_geometry(3, order=2, dim=2)
    g = mm.geometry
    p = fem.Problem(mm)
    p.shell_section("s", mm.materials["al"], 6, g.faces)
    both = g.edges.where(radius=3)
    a = p.rigid_coupling("two holes", (-40, 0, 3), both)
    b = p.rigid_coupling("ring", (40, 0, 3), ring)
    p.fix("f", a, "all")
    p.static("z", [p.force(b, (0, 0, 1))])
    info, nodes, _els = rim_fans(p.build())
    by = {c.name: info[e] for c, (e, *_x) in zip((a, b), p.build().rigid, strict=True)}
    assert by == {"two holes": [2, 0], "ring": [1, 0]}  # one disc per hole; the ring's own faces carry it
    n_rim = len(mm.mesh.nodes_on("edge", both).ids)
    assert len(nodes) == 2 + n_rim // 2  # a hub per hole and a node half way to each corner node
    # translations only (a Nastran RBE2 on 123): no disc either
    p.couplings["two holes"].dofs = "123"
    assert list(rim_fans(p.build())[0].values()) == [[1, 0]]
    # an open cut-out edge cannot be closed: said, with what it costs
    p.remove("z")
    p.remove("f")
    p.couplings["two holes"].dofs = "123456"
    p.couplings["two holes"].on = g.edges.where(radius=3) | g.edges.where(x=-50)
    p.static("z", [p.force(b, (0, 0, 1))])
    assert any("'two holes'" in w and "hinge" in w for w in p.validate("calculix").warnings)


# ---- F12: offset shells are held and loaded where their material is ----------------------------------

def bolted_sheet(z, offset):
    f = Pos(0, 0, z) * Rectangle(100, 40)
    for y in (-12, 12):
        f = f - Pos(-40, y, z) * Circle(3)
    m = model(f - Pos(40, 0, z) * Circle(4))
    m.mesh_geometry(3, order=2, dim=2)
    g = m.geometry
    p = fem.Problem(m)
    p.shell_section("s", "al", 6, g.faces, offset=offset * float(g.face_table.normal[0][2]))
    for k, y in enumerate((-12, 12)):
        c = p.rigid_coupling(f"b{k}", (-40, y, -3), g.edges.where(radius=3).nearest((-40, y, z)))
        p.fix(f"f{k}", c, "all")
    c = p.rigid_coupling("load", (40, 0, 10), g.edges.where(radius=4))
    p.distributing_coupling("soft", (40, 0, 10), g.edges.where(y=20) | g.edges.where(x=50))
    p.static("x", [p.force(c, ("100 N", "30 N", "10 N"))])
    p.static("m", [p.moment(c, ("100 N*mm", "200 N*mm", 0))])
    p.static("g", [p.gravity((1e4, 2e4, 1e5))])
    p.static("d", [p.force(p.couplings["soft"], ("50 N", "20 N", "5 N"))])
    return p


@ccx
def test_an_offset_sheet_is_the_sheet_at_its_true_height(tmp_path):
    a, b = bolted_sheet(2.0, 0.0), bolted_sheet(0.0, 2.0)
    ra, rb = a.run("calculix", tmp_path / "a"), b.run("calculix", tmp_path / "b")  # (b raised: moments off)
    for s in ("x", "m", "g", "d"):
        for name in ("load", "soft"):
            u, v = tip(a, ra, s, name), tip(b, rb, s, name)
            assert np.allclose(u, v, rtol=2e-4, atol=2e-4 * np.abs(u[:3]).max()), (s, name)  # (x was 54 % off)
        for k in ("f0", "f1"):
            i, j = a.build().fixes[k][1], b.build().fixes[k][1]
            fa, fb = ra[s].spc_force.at(i)[0], rb[s].spc_force.at(j)[0]
            assert np.allclose(fa, fb, rtol=1e-3, atol=1e-3 * np.abs(fa).max()), (s, k)
        assert rb.checks[s]["moment_error"] < 1e-5


def test_where_a_shell_node_acts():
    """At the material's mid-plane; at the node itself where thickness, offset or direction changes (CalculiX
    makes a rigid knot there: measured with a force on the node line, 0.00 and -2.00 mm of arm)."""
    s = Box(100, 60, 6, align=G) - Pos(35, 0, 2) * Box(40, 30, 10, align=C) + Pos(80, 0, 0) * Box(4, 40, 30, align=G)
    m = model(s.solids()[0])
    mid = m.midsurface()
    mid.model.mesh_geometry(5, order=2, dim=2)
    p = fem.Problem(mid.model)
    for (t, o), f in mid.section_groups().items():
        p.shell_section(f"t{t}{o}", mid.model.materials["al"], t, gs.core.select.Selection(mid.model.geometry, "face",
                                                                                           f.ids, None), offset=o)
    fe = p.build()
    acts = action_points(fe, "calculix")
    mesh, g = mid.model.mesh, mid.model.geometry
    assert action_points(fe, "nastran") == {}
    X = dict(zip(mesh.node_ids.tolist(), mesh.xyz, strict=True))
    base = [i + 1 for i in range(g.n_faces) if abs(g.face_table.normal[i][2]) > 0.9]
    use: dict[int, set] = {}  # node -> the (thickness, offset, direction) of the faces it belongs to
    for f in range(1, g.n_faces + 1):
        kind = (mid.thickness[f], mid.offset.get(f, 0.0), int(np.argmax(np.abs(g.face_table.normal[f - 1]))))
        for n in mesh.nodes_on("face", [f]).ids.tolist():
            use.setdefault(n, set()).add(kind)
    knots = {n for n, k in use.items() if len(k) > 1}
    assert len(knots) > 20
    for n, q in acts.items():
        assert np.allclose(q - X[n], (0, 0, 2)) and n not in knots
    thick = set(mesh.nodes_on("face", [f for f in base if mid.thickness[f] == 6]).ids.tolist())
    assert set(acts) == thick - knots


@ccx
def test_in_plane_forces_on_offset_shells_balance_and_are_said(tmp_path):
    p = bolted_sheet(0.0, 2.0)
    p.static("t", [p.force(p.model.geometry.faces, ("100 N", 0, 0))])
    with pytest.warns(UserWarning, match="step 't' has in-plane forces directly on offset shells"):
        r = p.run("calculix", tmp_path)
    assert r.checks["t"]["moment_error"] < 1e-5 and r.checks["g"]["moment_error"] < 1e-5
