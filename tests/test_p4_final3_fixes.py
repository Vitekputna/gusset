"""Fixes for the third P4 final review (8 / 6.5 / 7 / 8.5): each test is the reviewer's case."""
import sys
import warnings

import numpy as np
import pytest

import gusset as gs
from gusset.core import ops

bd = pytest.importorskip("build123d")
C = (bd.Align.CENTER, bd.Align.CENTER, bd.Align.MIN)
MOVE = bd.Pos(400, 250, -90) * bd.Rot(15, -25, 70)


def _plate(holes, L=300, W=200, t=6):
    p = bd.Box(L, W, t, align=C)
    return p - bd.Compound([bd.Pos(x, y, 0) * bd.Cylinder(r, 4 * t) for x, y, r in holes]) if holes else p


def _run_script(code, path):
    ns, argv = {}, sys.argv
    sys.argv = ["prep.py", str(path)]
    try:
        exec(compile(code, "prep.py", "exec"), ns)
    finally:
        sys.argv = argv
    return ns["m"]


# ---- scalability -------------------------------------------------------------------------------------

def _waffle(n, P=60.0):
    L = n * P
    p = bd.Box(L, L, 4, align=C)
    for k in range(1, n):
        x = -L / 2 + k * P
        p += bd.Pos(x, 0, 4) * bd.Box(3, L, 15, align=C)
        p += bd.Pos(0, x, 4) * bd.Box(L, 3, 15, align=C)
    root = [e for e in p.edges() if abs(e.center().Z - 4) < 1e-6 and abs(e.center().X) < L / 2 - 1e-6
            and abs(e.center().Y) < L / 2 - 1e-6]
    return bd.fillet(root, 2.0)


@pytest.mark.slow
def test_a_waffle_panel_blend_network_is_defeatured_tile_by_tile():
    g = gs.Model("w").import_cad(_waffle(10))
    F = g.features.fillets(max_radius=2.5)
    r = ops.defeature(g, F.faces)  # 20 x 20: whole-part OCC 443 s (time-boxed), tiles 59 s
    assert r.report["method"].startswith("occ (tiled") and r.report["regions"] >= 4  # (between the cells: 28 s)
    ref = ops.defeature(g, F.faces, method="occ")
    assert r.geometry.n_faces == ref.geometry.n_faces
    assert r.geometry.volume() == pytest.approx(ref.geometry.volume(), rel=1e-9)


def test_make_mesh_ready_halves_a_failing_group_instead_of_trying_one_by_one(monkeypatch):
    holes = [(x, y, 1.0) for x in (-100, -50, 0, 50, 100) for y in (-50, 0, 50)]
    m = gs.Model("p")
    m.import_cad(_plate(holes))
    real, calls = ops.defeature, []

    def flaky(geo, faces, method="auto"):  # OCC "hangs" whenever the hole at (0, 0) is in the group
        calls.append(len(faces))
        c = geo.face_table.centroid[np.asarray(faces.ids, int) - 1]
        if np.any(np.linalg.norm(c[:, :2], axis=1) < 1e-6):
            raise ops.OccTimeout("OCC's defeaturing did not finish within 3 s on face 1")
        return real(geo, faces, method)

    monkeypatch.setattr(gs.core.model._ops, "defeature", flaky)
    r = m.make_mesh_ready("6 mm")
    assert len(r.report["removed"]) == 14 and len(r.report["refused"]) == 1
    assert "did not finish" in r.report["refused"][0]["reason"]
    assert len(calls) <= 12  # halving: about 2 log2(15) calls, not 15 + 1


def test_small_hole_refinement_is_graded_not_spread_over_the_plate():
    m = gs.Model("p")
    m.import_cad(_plate([]))
    n0 = m.mesh_geometry("4 mm", order=1).summary()["elements"]["tet4"]
    m = gs.Model("p")
    m.import_cad(_plate([(x, y, 1.25) for x in range(-120, 121, 40) for y in (-60, 0, 60)], t=12))
    n1 = m.mesh_geometry("4 mm", order=1).summary()["elements"]["tet4"]
    assert n1 < 5 * 2 * n0  # twice as thick; was ~23 x (the small size crept over every face)


# ---- correctness / ease of use ----------------------------------------------------------------------

def test_coaxial_holes_are_one_drilling_only_through_another_bore():
    b = bd.Box(60, 60, 40, align=C) - bd.Pos(0, 0, 28) * bd.Cylinder(3.4, 12, align=C) - bd.Cylinder(3.4, 12, align=C)
    rows = gs.Model("a").import_cad(b).features.holes().table("rows")
    assert [r["qty"] for r in rows] == [2] and "x 12 DEEP" in rows[0]["callout"]  # two holes, not one 28 deep
    cb = bd.Box(100, 60, 8, align=C) + bd.Pos(-46, 0, 0) * bd.Box(8, 60, 60, align=C) \
        + bd.Pos(0, 0, 40) * bd.Box(100, 60, 20, align=C)
    cb -= bd.Cylinder(4.5, 8, align=C)
    cb -= bd.Pos(0, 0, 40) * bd.Cylinder(4.5, 8, align=C)
    F = gs.Model("c").import_cad(cb).features
    assert [h.callout for h in F.holes(through=True)] == ["Ø9 THRU"]  # was [] (merged across the gap)


def test_a_rounded_hole_entry_belongs_to_the_hole_and_is_still_a_fillet():
    p = _plate([(-80, 10, 3), (60, 0, 4)], L=200, W=100, t=10)
    p = bd.fillet([e for e in p.edges() if e.geom_type == bd.GeomType.CIRCLE and abs(e.radius - 3) < 1e-6
                   and e.center().Z > 9], 1.0)
    m = gs.Model("p")
    m.import_cad(p)
    h = m.features.holes(diameter="6 mm")
    assert h[0].callout == "Ø6 THRU, R1 entry"
    assert [f.callout for f in m.features.fillets()] == ["R1 convex, 1 face(s)"]
    m.fill_holes(h)  # was refused: the round was left hanging
    assert [x.callout for x in m.features.holes()] == ["Ø8 THRU"]


def test_entry_chamfer_of_a_kept_hole_is_removed_on_its_own():
    p = _plate([(0, 0, 4)], L=200, W=100, t=10)
    p = bd.chamfer([e for e in p.edges() if e.geom_type == bd.GeomType.CIRCLE and e.center().Z > 9], 0.5)
    m = gs.Model("p")
    m.import_cad(p)
    r = m.make_mesh_ready("6 mm")  # the Ø8 stays; its 0.5 mm edge break goes (listed by mesh_blockers)
    assert [x["kind"] for x in r.report["removed"]] == ["chamfer"]
    assert [x.callout for x in m.features.holes()] == ["Ø8 THRU"]


def test_a_thicker_plate_keeps_its_through_holes():
    m = gs.Model("p")
    m.import_cad(_plate([(-80, 0, 5), (80, 0, 1.5)]))
    m.patches.add("small", m.features.holes().nearest((80, 0, 3)).faces)
    with pytest.warns(gs.RevisionWarning):
        rep = m.replace_geometry(_plate([(-80, 0, 5), (80, 0, 1.5)], t=16))  # the axis midpoint moved 5 mm
    # still the same hole (not lost); its bore area grew with the plate - said, as a script says it
    assert rep["small"]["status"] == "changed" and any("area" in n for n in rep["small"]["notes"])
    assert len(m.patches["small"])


# ---- automation ---------------------------------------------------------------------------------------

def _perforated_odd(skip=(), sym=False):
    hs = [(-140 + 40 * i, -50 + 20 * j, 3.4) for i in range(8) for j in range(6) if (i, j) not in skip]
    if not sym:
        hs.append((-80, 60, 2.5))  # one odd hole breaks the symmetry
    return _plate(hs, 360, 160, 6)


def test_scripts_follow_a_part_moved_rigidly_and_replays_fit_moved_and_edited_parts(tmp_path):
    m = gs.Model("p")
    g = m.import_cad(_perforated_odd())
    H = m.features.holes(diameter="6.8 mm")
    m.patches.add("bolt", H.nearest((-60, 10, 3)).faces)
    m.fill_holes(g.select("face", sorted(int(f) for h in list(H)[:3] for f in h.faces.ids)))
    code = m.to_script()
    assert "X = gs.recorded_frame(m.geometry, REF)" in code and "holes_at(X([" in code
    cases = (("moved", MOVE * _perforated_odd(), 46), ("moved_edited", MOVE * _perforated_odd({(7, 5)}), 45))
    for name, shp, n in cases:
        f = tmp_path / f"{name}.step"
        bd.export_step(shp, str(f))
        ms = _run_script(code, f)  # the script found the holes on the moved part (was: none found)
        assert len(ms.patches["bolt"]) == 1 and len(ms.features.holes()) == n
        m2 = gs.Model.load(str(m.save(tmp_path / "t.gusset")))
        rep = m2.replace_geometry(str(f))
        assert rep["bolt"]["status"] == "ok" and len(m2.features.holes()) == n


def test_a_symmetric_part_moved_is_reported_not_guessed():
    m = gs.Model("p")
    m.import_cad(_perforated_odd(sym=True))
    m.patches.add("bolt", m.features.holes().nearest((-60, 10, 3)).faces)
    rep = m.replace_geometry(MOVE * _perforated_odd(sym=True), dry_run=True, allow_lost=True)
    assert rep["bolt"]["status"] == "lost" and "placements fit (it is symmetric)" in rep["bolt"]["notes"][-1]
    rep = m.replace_geometry(bd.Pos(500, 0, 0) * _perforated_odd(sym=True), dry_run=True)
    assert rep["bolt"]["status"] == "changed" and "taken as moved by translation" in rep["bolt"]["notes"][-1]


def test_a_lost_patch_that_kept_nothing_does_not_stop_the_replay(tmp_path):
    from gusset import batch

    m = gs.Model("p")
    m.import_cad(_plate([(-80, 0, 5), (80, 0, 5)]))
    m.patches.add("bolt", m.features.holes().nearest((80, 0, 3)).faces)  # a Ø10: never removed at 4 mm
    m.make_mesh_ready("4 mm")
    rev = _plate([(-80, 0, 5)])
    rep = m.replace_geometry(rev, dry_run=True)  # was RevisionError: the patch protected nothing
    assert rep["bolt"]["status"] == "lost"
    m2 = gs.Model("p")
    m2.import_cad(_plate([(-80, 0, 5), (80, 0, 0.75)]))
    m2.patches.add("pin", m2.features.holes().nearest((80, 0, 3)).faces)  # a Ø1.5: kept only by the patch
    m2.make_mesh_ready("4 mm")
    with pytest.raises(gs.core.model.RevisionError, match="protected features"):
        m2.replace_geometry(rev)
    bd.export_step(rev, str(tmp_path / "rev.step"))
    s = batch.run(m2, [tmp_path / "rev.step"], tmp_path / "o", save=False, isolate=False)
    assert s["reports"][0]["status"] == "failed"
    s = batch.run(m2, [tmp_path / "rev.step"], tmp_path / "o2", save=False, isolate=False, allow_lost=True)
    assert s["reports"][0]["status"] == "warn"


def test_holes_at_replays_as_holes_at_and_messages_name_it():
    m = gs.Model("p")
    m.import_cad(_plate([(-80, 0, 5), (0, 0, 5), (80, 0, 5)]))
    sel = m.features.holes_at([bd.Vector(80, 0, 3)]).faces  # a build123d Vector is a point too
    assert sel.recipe[0] == "holes_at" and "holes_at([(80, 0, 3)]" in sel.to_code()
    m.fill_holes(m.features.holes_at([(80, 0, 3)]))
    rep = m.replace_geometry(_plate([(-80, 0, 5), (0, 0, 5), (82, 0, 5)]))  # only that hole, moved 2 mm
    assert len(m.features.holes()) == 2 and rep is not None
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        m.fill_holes(m.features.holes_at([(500, 0, 3)]))
    assert any("holes_at(" in str(x.message) and "nothing" in str(x.message) for x in w)
    assert m.features.holes().nearest(bd.Vector(0, 0, 3)).callout == "Ø10 THRU"


def test_solution_checks_list_the_moments_they_could_not_check(monkeypatch):
    from gusset.fem import checks

    class R:
        ids = np.array([1])
        values = np.array([[1.0, 0.0, np.nan, np.nan, np.nan, np.nan]])

    class Fe:
        node_ids = np.array([1])
        xyz = np.zeros((1, 3))
        ref_nodes = {}

    monkeypatch.setattr(checks, "applied_loads", lambda *a: (np.array([-1.0, 0.0, 0.0]), np.zeros(3)))
    monkeypatch.setattr(checks, "moment_point", lambda fe: np.zeros(3))
    out = checks.equilibrium(None, Fe(), {"name": "s"}, R())
    assert out["unchecked"] == ["z", "Mx", "My", "Mz"] and out["force_error"] < 1e-12
