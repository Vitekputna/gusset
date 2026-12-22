"""Regression tests for the P4 review (recognition, hole ops, virtual topology, midsurface)."""
import shutil

import numpy as np
import pytest

import gusset as gs
from gusset import fem
from gusset.core.select import replay

bd = pytest.importorskip("build123d")
C = (bd.Align.CENTER, bd.Align.CENTER, bd.Align.MIN)


def _revolve(pts, at):
    return bd.Pos(*at) * bd.revolve(bd.make_face(bd.Plane.XZ * bd.Polyline(*pts, close=True)), bd.Axis.Z)


def _holes_part(T=10.0, tilt=20):
    p = bd.Box(120, 60, T, align=C)
    p -= bd.Pos(-45, 0, 0) * bd.Cylinder(3, 50)  # through d6
    q = bd.Pos(15, 0, T - 6) * bd.Cylinder(4, 10, align=C)
    q = bd.fillet([e for e in q.edges() if abs(e.center().Z - (T - 6)) < 1e-6], 1.0)
    p -= q  # blind d8 with a filleted bottom
    p -= bd.Pos(35, 0, T) * bd.Rot(0, tilt, 0) * bd.Cylinder(3, 40)  # tilted through d6
    p -= bd.Pos(50, 15, T - 5) * (bd.Cylinder(3, 10, align=C) + bd.Sphere(3))  # ball end blind d6
    p -= _revolve([(0, T + .1), (2.5, T + .1), (2.5, T - 6), (0, T - 6 - 2.5 / np.tan(np.radians(59)))],
                  (-5, 0, 0))  # revolved drill point: OCC reports a negative semi-angle
    return p


def test_any_closed_end_makes_a_blind_hole_and_tilted_through_stays_through():
    m = gs.Model("h")
    g = m.import_cad(_holes_part())
    by_x = {round(float(h.axis_origin[0])): h for h in g.features.holes()}
    fil = next(h for h in g.features.holes(diameter=8.0))
    assert not fil.through and fil.bottom == "filleted" and fil.depth == pytest.approx(6.0)
    ball = next(h for h in g.features.holes(diameter=6.0) if not h.through)
    assert ball.bottom == "ball" and ball.depth == pytest.approx(8.0)
    tilted = [h for h in g.features.holes(diameter=6.0, through=True) if abs(h.axis_dir[2]) < 0.99]
    assert len(tilted) == 1
    drill = g.features.holes(diameter=5.0)[0]
    assert drill.bottom == "cone" and next(s["half_angle"] for s in drill.segments if s["kind"] == "cone") > 0
    assert len(by_x) == 5


def test_resize_keeps_bottom_shape_and_handles_negative_cone_angles():
    m = gs.Model("h")
    g = m.import_cad(_holes_part())
    ball = next(h for h in g.features.holes(diameter=6.0) if not h.through)
    m.resize_holes(ball.faces, 4.0)
    b2 = m.geometry.features.holes(diameter=4.0)[0]
    assert b2.bottom == "ball" and not b2.through
    m.resize_holes(m.geometry.features.holes(diameter=5.0).faces, 8.0)  # revolved drill point
    d2 = m.geometry.features.holes(diameter=8.0)
    assert any(h.bottom == "cone" for h in d2)
    r = m.resize_holes(m.geometry.features.holes(diameter=8.0, through=False).nearest((15, 0, 7)).faces, 6.0)
    assert r.report.get("notes") == ["bottom fillet not reproduced (flat bottom at the original floor)"]


def test_single_feature_selection_replays_on_a_new_revision():
    def part(x):
        return bd.Box(100, 40, 6, align=C) - bd.Pos(x, 0, 0) * bd.Cylinder(3, 20) - \
            bd.Pos(-30, 0, 0) * bd.Cylinder(4, 20)

    m = gs.Model("r")
    m.import_cad(part(20.0))
    h = m.geometry.features.holes(diameter=6.0)[0]
    assert h.faces.recipe[0] == "feature_at" and "features.feature_at('holes'" in h.faces.to_code()
    m.fill_holes(h.faces)
    m.replace_geometry(part(21.0))  # the hole moved 1 mm: the recorded feature is still found
    assert len(m.geometry.features.holes()) == 1 and m.geometry.features.holes()[0].diameter == pytest.approx(8.0)
    assert replay(h.faces.recipe, gs.Model("x").import_cad(part(20.5))).tolist()


def test_torus_fillets_cone_chamfers_and_grooves():
    boss = bd.Box(60, 60, 5, align=C) + bd.Pos(0, 0, 5) * bd.Cylinder(10, 10, align=C)
    boss = bd.fillet([e for e in boss.edges() if abs(e.center().Z - 5) < 1e-6 and e.geom_type == bd.GeomType.CIRCLE],
                     2.0)
    boss = bd.chamfer([e for e in boss.edges() if abs(e.center().Z - 15) < 1e-6], 1.0)
    g = gs.Model("b").import_cad(boss)
    F = g.features.fillets()
    assert len(F) == 1 and F[0].radius == pytest.approx(2.0) and F[0].concave
    ch = [c for c in g.features.chamfers(max_width=2) if not c.params.get("hole")]
    assert len(ch) == 1 and ch[0].width == pytest.approx(np.sqrt(2), rel=0.01)
    grooved = bd.Box(40, 40, 20, align=C) - bd.Cylinder(4, 50) - bd.Pos(0, 0, 8) * bd.Cylinder(5, 1.2, align=C)
    h = gs.Model("g").import_cad(grooved).features.holes()[0]
    assert h.through and h.counterbore is None and len(h.grooves) == 1


def test_merge_groups_are_validated():
    m = gs.Model("v")
    g = m.import_cad(bd.Box(40, 20, 10))
    with pytest.raises(ValueError, match="not connected"):
        m.mesh_geometry(size=5, merge=[g.face_at((0, 0, 5)) | g.face_at((0, 0, -5))])
    top = g.face_at((0, 0, 5))
    with pytest.raises(ValueError, match="merged once"):
        m.mesh_geometry(size=5, merge=[top | g.face_at((20, 0, 0)), top | g.face_at((-20, 0, 0))])


def test_midsurface_reports_missing_material():
    part = bd.Box(100, 60, 4, align=C) + bd.Pos(0, 0, 4) * bd.Box(20, 20, 20, align=C)
    m = gs.Model("chunk")
    m.import_cad(part)
    r = m.midsurface()
    assert any("of the solid's mass" in w for w in r.warnings) and not r.report["plate_like"]


@pytest.mark.skipif(shutil.which("ccx") is None, reason="CalculiX not installed")
def test_edge_load_weights_follow_thickness(tmp_path):
    """T of 3 mm plates on a 5 mm plate: a tip load over edges of both thicknesses must keep its line."""
    part = bd.Box(100, 60, 5, align=C) + bd.Pos(0, 0, 5) * bd.Box(100, 3, 30, align=C)
    m = gs.Model("t", units="mm-t-s")
    m.import_cad(part)
    mid = m.midsurface()
    mm = mid.model
    mm.mesh_geometry(size=4, order=2, dim=2)
    al = mm.materials.add("al", E="70 GPa", nu=0.3, rho="2700 kg/m^3")
    tip_faces = m.geometry.face_at((50, 0, 2.5)) | m.geometry.face_at((50, 0, 20))
    edges = mid.map(tip_faces)[1]

    def centroid_z(weighting):
        q = fem.Problem(mm)
        for t, faces in mid.thickness_groups().items():
            q.shell_section(f"t{t:g}", al, thickness=t, region=faces)
        c = q.distributing_coupling("tip", ref=(50, 0, 10), on=edges, dofs="123", weighting=weighting)
        warn = any("uniform weights on shell edges" in w for w in q.validate("calculix").warnings)
        deps, w = next((x[3], x[4]) for x in q.build().distributing if x[1] == c.ref.node_id)
        return float((w * mm.mesh.coords(deps)[:, 2]).sum() / w.sum()), warn

    z_area, warn_area = centroid_z("area")
    z_uni, warn_uni = centroid_z("uniform")
    # plate edge 60 x 5 at z = 2.5, rib edge (2.5 .. 35) x 3 at z = 18.75
    z_hand = (60 * 5 * 2.5 + 32.5 * 3 * 18.75) / (60 * 5 + 32.5 * 3)
    assert z_area == pytest.approx(z_hand, rel=0.01)
    assert warn_uni and not warn_area and abs(z_uni - z_hand) > 0.5


def test_replay_of_picked_holes_refinds_moved_holes():
    """Re-check N1: a patch carried through an earlier op is replayed by ids; a hole whose axis moved
    with the new revision must still be resized (or the replay must fail), never silently skipped."""
    def part(T):
        p = bd.Box(120, 60, T, align=C)
        p = bd.fillet(p.edges().filter_by(bd.Axis.Z), 3)
        p -= bd.Pos(-45, 0, 0) * bd.Cylinder(3, 50)
        p -= bd.Pos(35, 0, T) * bd.Rot(0, 20, 0) * bd.Cylinder(3, 40)  # tilted: its axis shifts with T
        return p

    m = gs.Model("n1")
    m.import_cad(part(10.0))
    m.patches.add("holes", m.geometry.features.holes(diameter=6.0).faces)
    m.defeature(m.geometry.features.fillets().faces)  # the patch is now carried by ids
    sel = m.patches["holes"]
    assert getattr(sel, "recipe", None) is None or sel.recipe[0] != "feature"
    m.resize_holes(sel, 10.0)
    m.replace_geometry(part(12.0))
    H = m.geometry.features.holes()
    assert len(H) == 2 and all(h.diameter == pytest.approx(10.0) for h in H)


def test_flat_floor_stays_put_and_double_counterbores_listed():
    p = bd.Box(60, 60, 20, align=C)
    q = bd.Pos(0, 0, 8) * bd.Cylinder(4, 20, align=C)
    q = bd.chamfer([e for e in q.edges() if abs(e.center().Z - 8) < 1e-6], 1.0)  # chamfer at the floor
    p -= q
    m = gs.Model("f")
    m.import_cad(p)
    h = m.geometry.features.holes()[0]
    assert h.depth == pytest.approx(12.0) and h.bottom == "flat"
    m.resize_holes(h.faces, 6.0)
    assert m.geometry.features.holes()[0].depth == pytest.approx(12.0)
    both = bd.Box(60, 60, 20, align=C) - bd.Cylinder(3, 50) - bd.Pos(0, 0, 16) * bd.Cylinder(6, 4, align=C) - \
        bd.Cylinder(5, 3, align=C)
    hb = gs.Model("b").import_cad(both).features.holes()[0]
    assert sorted(c["radius"] for c in hb.counterbores) == [5.0, 6.0]
