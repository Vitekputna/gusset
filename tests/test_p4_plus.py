"""P4+ (engineer audit): scalability of feature removal, oriented shell mapping, units, patch
protection, dry runs, one-call mesh preparation, hole tables, slots/notches, solid->shell problems,
batch runs."""
import json
import shutil
import time
import warnings

import numpy as np
import pytest

import gusset as gs
from gusset import fem
from gusset.core import ops
from gusset.core.select import Selection
from gusset.testing import refmodels

bd = pytest.importorskip("build123d")
C = (bd.Align.CENTER, bd.Align.CENTER, bd.Align.MIN)


def _plate(n, cb=False, fillet=False, pitch=10.0, t=3.0, r=2.5):
    k = int(np.ceil(np.sqrt(n)))
    L = k * pitch
    p = bd.Box(L, L, t, align=C)
    if fillet:
        p = bd.fillet(p.edges().filter_by(bd.Axis.Z), 2.0)
    xs = [-L / 2 + pitch / 2 + i * pitch for i in range(k)]
    pts = [(x, y) for x in xs for y in xs][:n]
    tools = [bd.Pos(x, y, 0) * bd.Cylinder(r, 4 * t) for x, y in pts]
    if cb:
        tools += [bd.Pos(x, y, t) * bd.Cylinder(r + 1.5, 2.0) for x, y in pts]
    return p - bd.Compound(tools)


# ---- scalability --------------------------------------------------------------------------

def test_island_fill_is_topological_and_matches_occ():
    m = gs.Model("p")
    g = m.import_cad(_plate(16, cb=True))
    H = g.features.holes()
    faces = H.faces
    ref = ops.defeature(g, faces, method="occ")
    fast = ops.defeature(g, faces)
    assert fast.report["method"] == "topological"
    assert fast.geometry.n_faces == ref.geometry.n_faces == 6
    assert fast.geometry.volume() == pytest.approx(ref.geometry.volume(), rel=1e-9)
    # surviving faces map one-to-one, filled hole faces are reported deleted
    fm = fast.maps["face"]
    assert set(faces.tolist()) <= fm.deleted
    assert all(len(fm.images(f)) == 1 for f in range(1, g.n_faces + 1) if f not in set(faces.tolist()))


def test_local_defeaturing_keeps_islands_aside_and_carries_their_patches():
    m = gs.Model("p")
    p = _plate(36)
    p = bd.fillet(p.edges().group_by(bd.Axis.Z)[-1].filter_by(bd.GeomType.LINE), 1.0)  # rounded top rim
    g = m.import_cad(p)
    m.patches.add("bores", g.features.holes().faces)
    F = g.features.fillets(max_radius=3)
    assert len(F) == 4  # rounds that end on each other (mitred corners): not straight fillets, OCC does it
    ref = ops.defeature(g, F.faces, method="occ")
    r = m.defeature(F.faces)
    assert r.report["method"] == "occ (local)" and r.report["islands_kept_aside"] == 36
    assert m.geometry.n_faces == ref.geometry.n_faces
    assert m.geometry.volume() == pytest.approx(ref.geometry.volume(), rel=1e-9)
    assert len(m.patches["bores"]) == 36 and m.patches._p["bores"].status == "ok"
    assert len(m.features.holes()) == 36


@pytest.mark.slow
def test_scaling_budgets_for_large_hole_patterns():
    m = gs.Model("p")
    g = m.import_cad(_plate(400, fillet=True))
    t = time.perf_counter()
    H = g.features.holes()
    t_rec = time.perf_counter() - t
    assert len(H) == 400 and t_rec < 5.0
    t = time.perf_counter()
    m.defeature(m.features.fillets(max_radius=3).faces)
    t_fil = time.perf_counter() - t
    t = time.perf_counter()
    m.fill_holes(m.features.holes())
    t_fill = time.perf_counter() - t
    assert m.geometry.n_faces == 6
    assert t_fil < 20.0 and t_fill < 5.0, (t_fil, t_fill)


def test_planar_overlap_fast_path_matches_the_boolean():
    from gusset.core import midsurface as ms

    g = gs.Model("p").import_cad(refmodels.get("perforated_plate", n=6).path)
    ft = g.face_table
    big = sorted((f for f in range(1, g.n_faces + 1) if ft.type[f - 1] == "plane"), key=lambda f: -ft.area[f - 1])[:2]
    fa, fb = big
    na = ft.normal[fa - 1]
    t = float(np.dot(ft.point[fa - 1] - ft.point[fb - 1], na))
    fast = ms._planar_overlap(g, fa, fb, t * na, 1e-6 * g.size, {})
    slow = ms._common(g.shape_of("face", fa), ms._translate(g.shape_of("face", fb), t * na))
    assert fast is not None
    assert ms._area(fast) == pytest.approx(ms._area(slow), rel=1e-9)


# ---- units and argument checking --------------------------------------------------------

def test_finders_take_units_and_reject_bad_arguments():
    src = refmodels.get("machined_bracket").path
    counts = []
    for units in ("mm-t-s", "SI"):
        g = gs.Model("b", units=units).import_cad(src)
        counts.append((len(g.features.holes(diameter="9 mm")), len(g.features.holes(diameter=("6 mm", "9 mm"))),
                       len(g.features.fillets(max_radius="3 mm"))))
    assert counts[0] == counts[1] == (4, 7, 2)
    g = gs.Model("b", units="SI").import_cad(src)
    with pytest.warns(UserWarning, match="larger than the whole part"):
        g.features.holes(diameter=9.0)
    with pytest.raises(ValueError, match="larger than max"):
        g.features.holes(diameter=("9 mm", "6 mm"))
    with pytest.raises(ValueError, match="non-negative"):
        g.features.slivers(-1)
    with pytest.raises(ValueError, match="not a length"):
        g.features.fillets(max_radius="3 MPa")


# ---- patch protection, dry runs ------------------------------------------------------------

def test_on_patch_refuse_warn_drop_and_dry_run():
    src = refmodels.get("machined_bracket").path
    m = gs.Model("b")
    m.import_cad(src)
    m.patches.add("bolt_bearing", m.features.holes(diameter="9 mm").faces)
    n0 = m.geometry.n_faces
    with pytest.raises(ops.OperationError, match="bolt_bearing"):
        m.fill_holes(m.features.holes(), on_patch="refuse")
    assert m.geometry.n_faces == n0 and len(m.patches["bolt_bearing"])
    dry = m.fill_holes(m.features.holes(), dry_run=True)
    assert dry.dry_run and m.geometry.n_faces == n0
    assert dry.report["patches_affected"]["bolt_bearing"]["left"] == 0
    with pytest.warns(UserWarning, match="bolt_bearing.*emptied"):
        real = m.fill_holes(m.features.holes())
    assert real.report["faces"] == dry.report["faces"] and m.geometry.n_faces == dry.preview.n_faces


# ---- one-call mesh preparation ---------------------------------------------------------------

def test_make_mesh_ready_reports_keeps_patches_replays_and_meshes(tmp_path):
    src = refmodels.get("machined_bracket").path
    m = gs.Model("b")
    m.import_cad(src)
    m.patches.add("lug", m.features.fillets(concave=False)[0].faces)  # protect one R3 round
    r = m.make_mesh_ready("8 mm")
    kinds = sorted(x["kind"] for x in r.report["removed"])
    assert kinds == ["chamfer", "chamfer", "chamfer", "fillet", "step"]  # + a kept hole's entry chamfer
    assert [x["reason"] for x in r.report["kept"]] == ["on patch 'lug'"]
    assert r.report["volume_change_pct"] < 0.5
    assert len(m.features.steps("0.2 mm")) == 0
    mesh = m.mesh_geometry("8 mm", order=2, merge="auto")
    assert "tet10" in mesh.summary()["elements"]
    # the recipe replays on a revision (a new hole added)
    B = bd.import_step(src) - bd.Pos(0, -28, 10) * bd.Cylinder(3.4, 6, align=(bd.Align.CENTER, bd.Align.CENTER,
                                                                             bd.Align.MAX))
    m.replace_geometry(B)
    assert len(m.features.steps("0.2 mm")) == 0 and len(m.features.holes()) == 9
    assert len(m.features.fillets(max_radius="3 mm")) == 1  # the protected round is still there


# ---- tables, slots, notches ---------------------------------------------------------------------

def test_hole_table_reads_like_the_drawing():
    g = gs.Model("b").import_cad(refmodels.get("machined_bracket").path)
    rows = {r["callout"]: r["qty"] for r in g.features.holes().table("rows")}
    assert rows == {"Ø12 THRU, CSK Ø18 x 90°": 1, "Ø9 THRU, CBORE Ø15 x 5 DEEP": 4,
                    "Ø6.8 x 6 DEEP, 118° drill point": 2, "Ø8 x 7 DEEP, flat bottom, C0.5 entry": 1}
    md = g.features.holes().table("markdown")
    assert md.splitlines()[0].startswith("| qty | callout |") and "4x" in md
    assert "qty,callout" in g.features.holes().table("csv")
    assert "segments" not in repr(g.features.holes()[0])


def test_slots_and_edge_notches_are_recognised_and_removable():
    p = bd.Box(60, 40, 6, align=C) - bd.Pos(30, 0, 0) * bd.Cylinder(5, 20)
    p -= bd.Pos(0, 0, 6) * bd.extrude(bd.SlotCenterToCenter(16, 6), -3)
    m = gs.Model("s")
    m.import_cad(p)
    S, N = m.features.slots(), m.features.notches()
    assert len(S) == 1 and S[0].width == pytest.approx(6) and S[0].length == pytest.approx(22)
    assert not S[0].through and S[0].depth == pytest.approx(3)
    assert len(N) == 1 and N[0].radius == pytest.approx(5) and N[0].span_deg == pytest.approx(180, abs=1)
    m.defeature(S)
    m.defeature(m.features.notches())
    assert m.geometry.n_faces == 6
    g2 = gs.Model("b").import_cad(refmodels.get("machined_bracket").path)
    assert [s.callout for s in g2.features.slots()] == ["slot 8 x 28 THRU"]


# ---- midsurface: orientation, report, carried patches, solid -> shell ------------------------

def test_map_is_oriented_and_report_flags_non_plates():
    m = gs.Model("ps")
    g = m.import_cad(refmodels.get("stiffened_panel").path)
    m.patches.add("skin_bottom", g.face_at((0, 0, 0)))
    mid = m.midsurface()
    mp = mid.map(g.face_at((0, 0, 0)))
    faces, edges = mp  # still unpacks
    assert len(faces) == 4 and set(faces.flipped) == set(faces.tolist())  # mid normals +z, bottom skin -z
    bottom = g.face_at((0, 0, 0)).tolist()
    top_piece = Selection(g, "face", [f for f in mid.source[1] if f not in bottom], None)
    assert len(top_piece) == 1 and mid.map(top_piece).faces.flipped == ()  # top skin agrees
    assert mid.report["plate_like"] and mid.report["mass_ratio"] == pytest.approx(1.0207, abs=1e-3)
    assert "102.1 %" in repr(mid)
    assert len(mid.model.patches["skin_bottom"]) == 4
    mb = gs.Model("b")
    mb.import_cad(refmodels.get("machined_bracket").path)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = mb.midsurface()
    # chunky pairs (the boss, a counterbore floor) are left out before extraction and listed with
    # the material they stand for (2026-12-10, O4); kept in, they make the shell not plate-like
    assert r.report["excluded_chunky"] and any("chunky region(s) left out" in w for w in r.warnings)
    # the wall's mid face runs down to the base's mid plane (T-junction overlap, +4 %) and the
    # counterbores are under the plate's mid face at full thickness (+1.5 %; fill_seats removes it)
    assert r.report["mass_ratio_with_chunks"] == pytest.approx(1.05, abs=0.01)
    assert len(r.report["excluded_chunky"]) == 1  # the boss; the floors are under the shell
    et = r.geometry.edge_table
    radii = [round(float(et.radius[e - 1]), 3) for e in range(1, r.geometry.n_edges + 1) if et.type[e - 1] == "circle"]
    assert radii.count(4.5) == 4 and 7.5 not in radii  # the four counterbores alike (floors at mid-depth)
    assert not r.report["checks"]["false_holes"]  # the strip behind the wall joins the junction
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = mb.midsurface(keep_chunky=True)
    # kept in, the boss and the counterbore floors are flagged (a plate part with small chunks: ~2 %)
    assert len(r.report["chunky_faces"]) == 5
    assert any("not plate-like" in w for w in r.warnings)


@pytest.mark.skipif(shutil.which("ccx") is None, reason="CalculiX not installed")
def test_solid_problem_converts_to_shells_with_pressure_on_the_right_side(tmp_path):
    m = gs.Model("ps", units="mm-t-s")
    g = m.import_cad(refmodels.get("stiffened_panel").path)
    m.materials.add("al", E="70 GPa", nu=0.33, rho="2700 kg/m^3")
    m.mesh_geometry(size=4, order=2)
    p = fem.Problem(m)
    p.solid_section("s", "al", g.solids)
    p.fix("clamp", g.face_at((-100, 0, 1)), "xyz")
    p.static("p", loads=[p.pressure(g.face_at((0, 0, 0)), "0.01 MPa")])
    p.modal("modes", 3)
    rs = p.run("calculix", tmp_path / "solid")
    mid = m.midsurface()
    q = p.to_shells(mid)
    mid.model.mesh_geometry(size=4, order=2, dim=2)
    rq = q.run("calculix", tmp_path / "shell")
    assert any("clamped shell" in n for n in q.conversion)
    assert any("4 flipped" in n for n in q.conversion)

    def tip(mesh, u):
        k = np.argmin(np.linalg.norm(mesh.xyz - [100, 0, 1], axis=1))
        return u.at([int(mesh.node_ids[k])])[0][2]

    us, uq = tip(m.mesh, rs["p"].displacement), tip(mid.model.mesh, rq["p"].displacement)
    assert us > 0 and uq == pytest.approx(us, rel=0.02)
    assert np.allclose(rq["modes"].frequencies, rs["modes"].frequencies, rtol=0.03)


def test_pressure_on_both_sides_of_a_plate_is_refused():
    m = gs.Model("ps")
    g = m.import_cad(refmodels.get("stiffened_panel").path)
    mid = m.midsurface()
    bottom = g.face_at((0, 0, 0))
    top_piece = Selection(g, "face", [f for f in mid.source[1] if f not in bottom.tolist()], None)
    both = mid.map(bottom | top_piece)
    assert both.faces.mixed == (1,)
    q = fem.Problem(mid.model)
    with pytest.raises(fem.problem.ProblemError, match="both sides"):
        q.pressure(both, "1 MPa")


# ---- batch ---------------------------------------------------------------------------------------

def test_batch_runs_past_failures_and_writes_reports(tmp_path):
    from gusset import batch

    def prep(m):
        m.make_mesh_ready("8 mm")

    paths = [refmodels.get("machined_bracket").path, tmp_path / "missing.step"]
    s = batch.run(prep, paths, tmp_path / "out", save=False)
    assert s["ok"] == 1 and len(s["failed"]) == 1
    rep = json.loads((tmp_path / "out" / paths[0].stem / "report.json").read_text())
    assert rep["status"] == "ok" and rep["after"]["faces"] < rep["before"]["faces"]
    assert rep["operations"][-1]["op"] == "make_mesh_ready"
    assert "FileNotFoundError" in (tmp_path / "out" / "summary.md").read_text()


def test_selection_helpers_are_live():
    m = gs.Model("b")
    m.import_cad(refmodels.get("machined_bracket").path)
    m.fill_holes(m.features.holes(diameter="6.8 mm"))
    assert len(m.features.holes()) == 6  # m.features follows the current revision
    assert isinstance(m.features.holes().faces, Selection)


def test_resize_inserts_bores_topologically_with_exact_volume():
    m = gs.Model("p")
    m.import_cad(_plate(16, cb=True))  # 3 mm plate, Ø5 through holes with Ø8 x 1 counterbores
    v_box = m.geometry.volume() + 16 * (np.pi * 2.5**2 * 3 + np.pi * (4.0**2 - 2.5**2) * 1.0)  # cbore 1 deep
    r = m.resize_holes(m.features.holes(), "4 mm")
    assert r.report["method"] == "topological" and len(m.features.holes(diameter="4 mm", through=True)) == 16
    # the Ø8 x 1 counterbores stay, the bore below them is re-drilled
    assert m.geometry.volume() == pytest.approx(v_box - 16 * (np.pi * 4.0**2 * 1 + np.pi * 2.0**2 * 2), rel=1e-9)
    # blind holes keep floor and drill point
    p = bd.Box(60, 30, 10, align=C)
    p -= bd.Pos(-15, 0, 4) * bd.Cylinder(3, 10, align=C)  # flat bottom, 6 deep
    tip = bd.revolve(bd.make_face(bd.Plane.XZ * bd.Polyline((0, 10.1), (2.5, 10.1), (2.5, 4),
                                                             (0, 4 - 2.5 / np.tan(np.radians(59))), close=True)),
                     bd.Axis.Z)
    p -= bd.Pos(15, 0, 0) * tip  # Ø5 drilled 6 deep, 118° point
    m2 = gs.Model("b")
    m2.import_cad(p)
    v0 = m2.geometry.volume()
    r2 = m2.resize_holes(m2.features.holes(), "4 mm")
    assert r2.report["method"] == "topological"
    by = {round(h.location[0]): h for h in m2.features.holes()}
    assert by[-15].bottom == "flat" and by[-15].bore_depth == pytest.approx(6)
    assert by[15].bottom == "cone" and by[15].bore_depth == pytest.approx(6)
    h_old, h_new = 2.5 / np.tan(np.radians(59)), 2.0 / np.tan(np.radians(59))
    removed_old = np.pi * 3**2 * 6 + np.pi * 2.5**2 * 6 + np.pi * 2.5**2 * h_old / 3
    removed_new = np.pi * 2**2 * 6 + np.pi * 2**2 * 6 + np.pi * 2**2 * h_new / 3
    assert m2.geometry.volume() == pytest.approx(v0 + removed_old - removed_new, rel=1e-9)


def test_resize_falls_back_to_the_boolean_near_other_features():
    p = bd.Box(60, 30, 5, align=C) - bd.Cylinder(3, 20)
    p -= bd.Pos(0, 7, 5) * bd.Box(10, 4, 2, align=(bd.Align.CENTER, bd.Align.CENTER, bd.Align.MAX))  # pocket
    m = gs.Model("p")
    m.import_cad(p)
    r = m.resize_holes(m.features.holes(), "8 mm")  # Ø8 reaches y=4: 1 mm from the pocket wall at y=5
    assert r.report["method"] == "topological"
    m = gs.Model("p")
    m.import_cad(p)
    r = m.resize_holes(m.features.holes(), "9.999 mm")  # 0.0005 mm gap: too close for the fast path
    assert r.report["method"] == "boolean" and m.geometry.volume() > 0


def _ribs(n, corner=False):
    W = 30.0 * (n + 1)
    p = bd.Box(W, 300, 3, align=C)
    for i in range(n):
        p += bd.Pos(-W / 2 + 30 * (i + 1), 0, 3) * bd.Box(2, 300, 15, align=C)
    p = bd.fillet([e for e in p.edges().filter_by(bd.Axis.Y) if abs(e.center().Z - 3) < 1e-6
                   and abs(e.center().Y) < 1e-6 and abs(abs(e.center().X) - W / 2) > 1e-6], 1.0)
    if corner:
        p = bd.fillet(p.edges().filter_by(bd.Axis.Z).group_by(bd.Axis.Z)[0], 5.0)
    return p


def test_straight_fillets_are_removed_topologically_like_occ():
    g = gs.Model("r").import_cad(_ribs(6, corner=True))  # rib roots (concave) + plate corners (convex)
    F = g.features.fillets()
    fast, ref = ops.defeature(g, F.faces), ops.defeature(g, F.faces, method="occ")
    assert fast.report["method"] == "topological"
    assert fast.geometry.n_faces == ref.geometry.n_faces
    assert fast.geometry.volume() == pytest.approx(ref.geometry.volume(), rel=1e-12)
    assert np.allclose(fast.geometry.bounding_box(), ref.geometry.bounding_box())


def test_blends_that_are_not_straight_fillets_still_go_to_occ():
    p = bd.fillet(bd.Box(40, 30, 20).edges(), 3.0)  # fillets meet in corner balls
    m = gs.Model("b")
    g = m.import_cad(p)
    r = m.defeature(g.features.fillets())
    assert "occ" in r.report["method"] and m.geometry.n_faces == 6
    assert m.geometry.volume() == pytest.approx(40 * 30 * 20, rel=1e-9)


@pytest.mark.slow
def test_thirty_rib_panel_fillets_in_seconds():
    m = gs.Model("r")
    m.import_cad(_ribs(30, corner=True))
    t = time.perf_counter()
    r = m.defeature(m.features.fillets())
    assert r.report["method"] == "topological" and time.perf_counter() - t < 10.0


def test_batch_replays_a_prepared_model_on_revisions(tmp_path):
    from gusset import batch

    src = refmodels.get("machined_bracket").path
    tpl = gs.Model("tpl")
    tpl.import_cad(src)
    tpl.make_mesh_ready("8 mm")
    rev = bd.import_step(src) - bd.Pos(0, -28, 10) * bd.Cylinder(
        3.4, 6, align=(bd.Align.CENTER, bd.Align.CENTER, bd.Align.MAX))
    bd.export_step(rev, str(tmp_path / "rev_b.step"))
    s = batch.run(tpl, [tmp_path / "rev_b.step"], tmp_path / "out", save=False)
    r = s["reports"][0]
    assert r["status"] == "ok" and r["before"]["holes"] == 9
    assert r["after"]["faces"] < r["before"]["faces"] and r["after"]["fillets"] == 1


def test_a_rule_that_matches_nothing_is_a_recorded_no_op_that_replays():
    src = refmodels.get("machined_bracket").path
    m = gs.Model("b")
    m.import_cad(src)
    n0 = m.geometry.n_faces
    with pytest.warns(UserWarning, match="matched nothing"):
        r = m.fill_holes(m.features.holes(diameter=("0 mm", "4 mm")))
    assert r.report["nothing_matched"] and m.geometry.n_faces == n0
    rev = bd.import_step(src) - bd.Pos(20, -28, 10) * bd.Cylinder(
        1.5, 6, align=(bd.Align.CENTER, bd.Align.CENTER, bd.Align.MAX))
    m.replace_geometry(rev)  # the new Ø3 hole matches the rule on this revision
    assert len(m.features.holes(diameter=("0 mm", "4 mm"))) == 0 and len(m.features.holes()) == 8
