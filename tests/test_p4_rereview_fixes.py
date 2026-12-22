"""Fixes for the P4+ re-review (scores 7 / 7 / 6.5 / 6.5): each test is the reviewer's acceptance test."""
import json
import time
import warnings

import numpy as np
import pytest

import gusset as gs
from gusset import fem
from gusset.core import ops
from gusset.testing import refmodels

bd = pytest.importorskip("build123d")
C = (bd.Align.CENTER, bd.Align.CENTER, bd.Align.MIN)


def _holes_plate(n, pitch=10.0, t=3.0, r=2.5):
    k = int(np.ceil(np.sqrt(n)))
    L = k * pitch
    p = bd.fillet(bd.Box(L, L, t, align=C).edges().filter_by(bd.Axis.Z), 2.0)
    xs = [-L / 2 + pitch / 2 + i * pitch for i in range(k)]
    return p - bd.Compound([bd.Pos(x, y, 0) * bd.Cylinder(r, 4 * t) for x in xs for y in xs][:n])


def _ribs(n, ends=False):
    W = 30.0 * (n + 1)
    p = bd.Box(W, 300, 3, align=C)
    for i in range(n):
        p += bd.Pos(-W / 2 + 30 * (i + 1), 0, 3) * bd.Box(2, 260 if ends else 300, 15, align=C)
    if ends:  # rib perimeter blends: they end on each other at the rib ends - not straight fillets
        edges = [e for e in p.edges() if abs(e.center().Z - 3) < 1e-6
                 and not (abs(abs(e.center().X) - W / 2) < 1e-6 or abs(abs(e.center().Y) - 150) < 1e-6)]
    else:
        edges = [e for e in p.edges().filter_by(bd.Axis.Y) if abs(e.center().Z - 3) < 1e-6
                 and abs(e.center().Y) < 1e-6 and abs(abs(e.center().X) - W / 2) > 1e-6]
    return bd.fillet(edges, 1.0)


# ---- correctness ----------------------------------------------------------------------------------

def test_midsurface_in_si_matches_mm_scaled():
    plate = bd.Box(100, 20, 2, align=C)
    out = {}
    for units in ("mm-t-s", "SI"):
        m = gs.Model("p", units=units)
        m.import_cad(plate)
        mid = m.midsurface()
        out[units] = (mid.model.geometry.bounding_box(), sorted(set(mid.thickness.values())), mid.report["mass_ratio"])
    assert np.allclose(out["SI"][0], out["mm-t-s"][0] * 1e-3)
    assert out["SI"][1] == pytest.approx([t * 1e-3 for t in out["mm-t-s"][1]])
    assert out["SI"][2] == pytest.approx(1.0)


def test_merge_auto_never_folds_over_a_sharp_edge_and_meshes_the_panel():
    from gusset.core import prep

    m = gs.Model("panel")
    m.import_cad(refmodels.get("stiffened_panel").path)
    g = m.geometry
    a = g.adjacency
    for kind, ids in prep.merge_groups(g, 8.0):
        if kind == "face":
            for x in ids:
                for y, e in zip(a.pair_b[a.pairs_of(x)], a.pair_edge[a.pairs_of(x)], strict=True):
                    if y in ids:
                        assert a.edge_angle[e - 1] < 20.0
    t = time.perf_counter()
    mesh = m.mesh_geometry("8 mm", order=2, merge="auto")
    assert "tet10" in mesh.summary()["elements"] and time.perf_counter() - t < 60


def test_holes_with_a_patch_on_their_rim_are_kept_and_area_changes_are_reported():
    m = gs.Model("p")
    m.import_cad(bd.Box(60, 60, 4, align=C) - bd.Compound(
        [bd.Pos(x, y, 0) * bd.Cylinder(2.5, 20) for x in (-15, 15) for y in (-15, 15)]))
    r = m.imprint_washers(m.features.holes().faces, ratio=2.0)
    m.patches.add("bolt_heads", r.washers)
    rr = m.make_mesh_ready("12 mm")
    assert len(rr.report["kept"]) == 4 and all("rim on patch 'bolt_heads'" == k["reason"] for k in rr.report["kept"])
    with pytest.warns(UserWarning, match=r"bolt_heads.*area \+"):
        r2 = m.fill_holes(m.features.holes())
    assert r2.report["patches_affected"]["bolt_heads"]["area_change_pct"] > 10


def test_to_shells_refuses_side_pressure_and_keeps_resultants():
    def resultant(p):
        st = p.build().steps[0]
        return np.sum([v[:3] for v in st["nodal"].values()], axis=0)

    m = gs.Model("x")
    g = m.import_cad(refmodels.get("stiffened_panel").path)
    m.materials.add("al", E="70 GPa", nu=0.33, rho="2700 kg/m^3")
    m.mesh_geometry(size=4, order=1)
    p = fem.Problem(m)
    p.solid_section("s", "al", g.solids)
    p.fix("clamp", g.face_at((-100, 0, 1)), "xyz")
    top = g.faces.where(type="plane", normal=(0, 0, 1)).where(z=2.0)
    p.static("p", loads=[p.pressure(top, "0.01 MPa")])
    mid = m.midsurface()
    q = p.to_shells(mid)
    mid.model.mesh_geometry(size=4, order=1, dim=2)
    assert resultant(q)[2] == pytest.approx(resultant(p)[2], rel=2e-3)
    assert any("resultant stays" in n for n in q.conversion)
    p2 = fem.Problem(m)
    p2.solid_section("s", "al", g.solids)
    p2.static("p", loads=[p2.pressure(g.face_at((0, 0, 0)) | g.face_at((100, 0, 1)), "0.01 MPa")])
    with pytest.raises(fem.problem.ProblemError, match="become shell edges"):
        p2.to_shells(mid)
    q2 = p2.to_shells(mid, side_loads="drop")
    assert any("dropped the part on side faces" in n for n in q2.conversion)
    q3 = p.to_shells(mid, match_mass=True)
    assert any("match_mass" in n for n in q3.conversion)


def test_strict_arguments():
    m = gs.Model("b")
    m.import_cad(refmodels.get("machined_bracket").path)
    with pytest.raises(TypeError, match="through must be True, False or None"):
        m.features.holes(through="no")
    with pytest.raises(TypeError, match="concave"):
        m.features.fillets(concave="no")
    for d in (0, "-3 mm"):
        with pytest.raises(ValueError, match="diameter must be > 0"):
            m.resize_holes(m.features.holes(diameter="9 mm"), d, dry_run=True)
    with pytest.raises(ValueError, match="positive length"):
        m.make_mesh_ready("8 mm", fillets=-1, dry_run=True)


# ---- scalability -----------------------------------------------------------------------------------

def test_fast_paths_survive_rotated_parts():
    base = _ribs(12)
    for shape in (base, bd.Rot(30, 40, 10) * base):
        g = gs.Model("r").import_cad(shape)
        r = ops.defeature(g, g.features.fillets().faces)
        assert r.report["method"] == "topological"
    plate = bd.Rot(30, 40, 10) * _holes_plate(100)
    m = gs.Model("p")
    m.import_cad(plate)
    assert m.resize_holes(m.features.holes(), "4 mm").report["method"] == "topological"


def test_map_is_linear_in_the_number_of_bores():
    m = gs.Model("p")
    m.import_cad(_holes_plate(400))
    mid = m.midsurface()
    t = time.perf_counter()
    mp = mid.map(m.features.holes().faces)
    assert len(mp.edges) == 400 and time.perf_counter() - t < 2.0


def test_blends_ending_on_each_other_are_defeatured_box_by_box_like_occ():
    g = gs.Model("r").import_cad(_ribs(8, ends=True))
    F = g.features.fillets()
    fast, ref = ops.defeature(g, F.faces), ops.defeature(g, F.faces, method="occ")
    assert fast.report["method"] == "occ (boxed)" and fast.report["regions"] == 8
    assert fast.geometry.n_faces == ref.geometry.n_faces
    assert fast.geometry.volume() == pytest.approx(ref.geometry.volume(), rel=1e-9)
    mm = ops.match_revisions(ref.geometry, fast.geometry)
    assert not mm["face"].deleted and all(c == 1.0 for c in mm["face"].confidence.values())


@pytest.mark.slow
def test_thirty_ribs_with_end_blends_in_seconds():
    m = gs.Model("r")
    m.import_cad(_ribs(30, ends=True))
    t = time.perf_counter()
    r = m.defeature(m.features.fillets())
    assert r.report["method"] == "occ (boxed)" and time.perf_counter() - t < 5.0


# ---- automation ------------------------------------------------------------------------------------

def test_batch_folders_status_isolation_and_timeout(tmp_path):
    from gusset import batch

    for d, r in (("a", 2.0), ("b", 3.0)):
        (tmp_path / d).mkdir()
        bd.export_step(bd.Box(40, 40, 4, align=C) - bd.Cylinder(r, 20), str(tmp_path / d / "part.step"))
    s = batch.run(lambda m: m.fill_holes(m.features.holes()), [tmp_path / "a/part.step", tmp_path / "b/part.step"],
                  tmp_path / "out", save=False)
    assert sorted(p.name for p in (tmp_path / "out").iterdir() if p.is_dir()) == ["a_part", "b_part"]
    assert s["ok"] == 2
    tpl = gs.Model("tpl")
    tpl.import_cad(refmodels.get("machined_bracket").path)
    tpl.patches.add("bolts", tpl.features.holes(diameter="9 mm").faces)
    s2 = batch.run(tpl, [refmodels.get("stiffened_panel").path], tmp_path / "o2", save=False)
    assert s2["reports"][0]["status"] == "warn" and "bolts: lost" in (tmp_path / "o2/summary.md").read_text()

    def slow(m):
        time.sleep(60)

    s3 = batch.run(slow, [tmp_path / "a/part.step"], tmp_path / "o3", save=False, timeout=5)
    assert s3["reports"][0]["status"] == "timeout"
    assert json.loads((tmp_path / "o3/part/report.json").read_text())["status"] == "timeout"


def test_history_exports_as_a_runnable_script(tmp_path):
    src = str(refmodels.get("machined_bracket").path)
    m = gs.Model("b")
    m.import_cad(src)
    m.patches.add("bolts", m.features.holes(diameter="9 mm").faces, role="load")
    r = m.imprint_washers(m.features.holes(diameter="9 mm"), ratio=1.5)
    m.patches.add("heads", r.washers)
    m.make_mesh_ready("8 mm")
    m.fill_holes(m.features.holes(diameter="6.8 mm"))
    code = m.to_script(src)
    ns = {}
    import sys

    argv, sys.argv = sys.argv, ["prep.py", src]
    try:
        exec(compile(code, "prep.py", "exec"), ns)
    finally:
        sys.argv = argv
    m2 = ns["m"]
    assert m2.geometry.n_faces == m.geometry.n_faces
    assert m2.geometry.volume() == pytest.approx(m.geometry.volume(), rel=1e-12)
    def sizes(model):
        return {n: len(p.selection) for n, p in model.patches._p.items()}

    assert sizes(m2) == sizes(m)


def test_operations_are_logged_with_durations(caplog):
    m = gs.Model("b")
    with caplog.at_level("INFO", logger="gusset.ops"):
        m.import_cad(refmodels.get("machined_bracket").path)
        r = m.make_mesh_ready("8 mm")
    recs = [x for x in caplog.records if x.name == "gusset.ops"]
    assert [x.op for x in recs] == ["import_cad", "make_mesh_ready"] and all(x.seconds >= 0 for x in recs)
    assert r.report["seconds"] >= 0


def test_moved_revision_hint_and_lost_feature_patches(monkeypatch):
    src = refmodels.get("machined_bracket").path
    m = gs.Model("b")
    m.import_cad(src)
    m.patches.add("lug", m.features.fillets(concave=False)[0].faces)
    m.make_mesh_ready("8 mm")
    moved = bd.Pos(100, 0, 0) * bd.import_step(str(src))
    rep = m.replace_geometry(moved, dry_run=True)  # the same part moved: found and replayed (P4 final 2)
    assert rep["lug"]["status"] == "ok" and any("moved rigidly" in i for i in rep["lug"]["info"])
    # a part that moved *and* changed is not recognised: refused / lost, with the move hint
    monkeypatch.setattr(gs.core.model, "_rigid_move", lambda *a: None)
    n0 = m.geometry.n_faces
    with pytest.raises(gs.core.model.RevisionError, match=r"protected features.*transform=\[\[1, 0, 0, 100\]"):
        m.replace_geometry(moved)  # the lost patch protected a round: refuse rather than remove it silently
    assert m.geometry.n_faces == n0
    rep = m.replace_geometry(moved, allow_lost=True)
    assert rep["lug"]["status"] == "lost" and any("transform=" in n for n in rep["lug"]["notes"])
    A = bd.Box(300, 300, 5, align=C)
    B = A
    for i, x in enumerate((-20, -10, 0, 10, 20)):
        A = A - bd.Pos(x, 0, 0) * bd.Cylinder(3, 20)
        if i != 2:
            B = B - bd.Pos(x, 0, 0) * bd.Cylinder(3, 20)
    m = gs.Model("b")
    m.import_cad(A)
    m.patches.add("bolt_mid", m.features.holes().nearest((0, 0, 2.5)).faces)
    rep = m.replace_geometry(B)
    assert rep["bolt_mid"]["status"] == "lost"


# ---- ease of use -----------------------------------------------------------------------------------

def test_size_sanity_and_engineering_warnings():
    m = gs.Model("b", units="SI")
    m.import_cad(refmodels.get("machined_bracket").path)
    with pytest.warns(UserWarning, match=r"size 8 m is larger than half the part"):
        m.make_mesh_ready(8, dry_run=True)
    m = gs.Model("p")
    m.import_cad(_holes_plate(100))
    with pytest.warns(UserWarning, match=r"volume \+2\d\.\d %"):
        m.make_mesh_ready("12 mm")
    m = gs.Model("b")
    m.import_cad(refmodels.get("machined_bracket").path)
    with pytest.warns(UserWarning, match="concave fillet"):
        m.make_mesh_ready("12 mm")


def test_hole_chart_merges_drill_segments_and_reports_entry_and_axis():
    blk = bd.Box(40, 40, 20, align=C) - bd.Pos(0, 0, 10) * bd.Cylinder(4, 40)
    blk -= bd.Pos(0, 0, 10) * (bd.Rot(0, 90, 0) * bd.Cylinder(3, 60))
    rows = {r["callout"]: r for r in gs.Model("c").import_cad(blk).features.holes().table("rows")}
    assert set(rows) == {"Ø6 THRU (2 segments)", "Ø8 THRU"} and rows["Ø6 THRU (2 segments)"]["qty"] == 1
    t = gs.Model("b").import_cad(refmodels.get("machined_bracket").path).features.holes().table()
    assert "axis" in t.splitlines()[0] and "(-45, -25, 10)" in t  # entry point on the top face, not mid-depth
    lb = bd.Box(60, 40, 6, align=C) + bd.Pos(-27, 0, 6) * bd.Box(6, 40, 40, align=C)
    lb = bd.fillet([e for e in lb.edges().filter_by(bd.Axis.Y) if abs(e.center().Z - 6) < 1e-6
                    and abs(e.center().X + 24) < 1e-6], 6)
    cb = lb - bd.Pos(-14, 8, 0) * bd.Cylinder(2.5, 40) - bd.Pos(-14, 8, 3) * bd.Cylinder(5, 40, align=C)
    assert [h.callout for h in gs.Model("f").import_cad(cb).features.holes()] == ["Ø5 THRU, CBORE Ø10 x 3 DEEP"]


def test_refusals_name_the_obstacle():
    p = bd.Box(60, 40, 5, align=C) - bd.Pos(-4, 0, 0) * bd.Cylinder(2.5, 40) - bd.Pos(4, 0, 0) * bd.Cylinder(2.5, 40)
    m = gs.Model("r")
    m.import_cad(p)
    with pytest.raises(ops.OperationError, match="run into the neighbouring Ø5 THRU"):
        m.resize_holes(m.features.holes().nearest((-4, 0, 2)).faces, "12 mm")
    m = gs.Model("e")
    m.import_cad(bd.Box(60, 20, 5, align=C) - bd.Pos(20, 0, 0) * bd.Cylinder(3, 20))
    with pytest.raises(ops.OperationError, match="breaks out through face"):
        m.resize_holes(m.features.holes(), "24 mm")


def test_dry_run_preview_shows_what_goes():
    m = gs.Model("b")
    m.import_cad(refmodels.get("machined_bracket").path)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = m.make_mesh_ready("8 mm", dry_run=True)
    assert r.removed is not None and len(r.removed) == 10 and r.removed.geometry is m.geometry


def test_imprints_next_to_removed_features_survive_occ_unification():
    m = gs.Model("b")
    m.import_cad(refmodels.get("machined_bracket").path)
    r = m.imprint_washers(m.features.holes(diameter="9 mm"), ratio=1.5)
    g = m.geometry
    rings = r.washers.tolist()
    faces = g.features.fillets(max_radius="3 mm").faces | g.features.chamfers(max_width="1.5 mm").faces
    for method in ("auto", "occ"):
        res = ops.defeature(g, faces, method=method)
        fm = res.maps["face"]
        assert all(len(fm.images(f)) == 1 for f in rings), method
        assert len({fm.images(f)[0] for f in rings}) == len(rings)
        assert np.allclose(res.geometry.face_table.area[[fm.images(f)[0] - 1 for f in rings]],
                           g.face_table.area[np.asarray(rings) - 1])


def test_a_feature_gone_with_one_neighbour_left_is_lost_and_moves_are_reported():
    def part(skip=None, dx=0.0):
        p = bd.Box(300, 300, 5, align=C)
        for i, x in enumerate((-20, -10, 0, 10, 20)):
            if i != skip:
                p -= bd.Pos(x + (dx if i == 4 else 0), 0, 0) * bd.Cylinder(3, 20)
        return p

    m = gs.Model("e")
    m.import_cad(part())
    m.patches.add("end_bolt", m.features.holes().nearest((20, 0, 2.5)).faces)
    assert m.replace_geometry(part(skip=4))["end_bolt"]["status"] == "lost"
    m = gs.Model("f")
    m.import_cad(part())
    m.patches.add("end_bolt", m.features.holes().nearest((20, 0, 2.5)).faces)
    rep = m.replace_geometry(part(dx=1.0))
    assert rep["end_bolt"]["status"] != "lost" and any("moved by 1" in i for i in rep["end_bolt"]["info"])


@pytest.mark.slow
def test_straight_fillets_on_many_ribs_scale_linearly():
    times = []
    for n in (30, 90):
        g = gs.Model("r").import_cad(_ribs(n))
        F = g.features.fillets()
        t = time.perf_counter()
        assert ops.defeature(g, F.faces).report["method"] == "topological"
        times.append(time.perf_counter() - t)
    assert times[1] < 6 * times[0] + 0.5  # 3x the ribs: well under quadratic (9x)


def test_boxed_defeaturing_engages_on_rotated_parts():
    g = gs.Model("r").import_cad(bd.Rot(30, 40, 10) * _ribs(6, ends=True))
    r = ops.defeature(g, g.features.fillets().faces)
    assert r.report["method"] == "occ (boxed)" and r.report["regions"] == 6


def test_script_refinds_picked_holes_on_a_revision(tmp_path):
    src = refmodels.get("machined_bracket").path
    m = gs.Model("b")
    g = m.import_cad(src)
    csk = m.features.holes(diameter="12 mm")[0]
    m.fill_holes(g.select("face", csk.faces.tolist()))
    code = m.to_script(str(src))
    assert "holes_at(X([(" in code
    rev = tmp_path / "rev.step"
    bd.export_step(bd.import_step(str(src)) - bd.Pos(20, -32, 0) * bd.Cylinder(2, 40), str(rev))
    import sys

    ns, argv = {}, sys.argv
    sys.argv = ["prep.py", str(rev)]
    try:
        exec(compile(code, "prep.py", "exec"), ns)
    finally:
        sys.argv = argv
    assert not ns["m"].features.holes(diameter="12 mm")


def test_small_usability_items(tmp_path):
    m = gs.Model("p")
    g = m.import_cad(refmodels.get("perforated_plate", n=10).path)
    mid = m.midsurface()
    assert len(repr(mid.map(m.features.holes().faces))) < 200
    with pytest.raises(ValueError, match="positive, finite"):
        m.make_mesh_ready(float("inf"))
    with pytest.raises(ValueError, match="max_thickness must be a positive"):
        m.midsurface(max_thickness=-1)
    mb = gs.Model("b")
    mb.import_cad(refmodels.get("machined_bracket").path)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = mb.make_mesh_ready("8 mm", dry_run=True)
    shown = {}
    import gusset.viz.viewer as viewer

    real = viewer.show
    viewer.show = lambda geo, **kw: shown.update(kw)
    try:
        r.show()
    finally:
        viewer.show = real
    assert len(shown["mark"]) == 6  # one marker per removed feature, the 0.05 mm step included
    del g
