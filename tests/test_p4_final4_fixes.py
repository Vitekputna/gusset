"""Fixes for the fourth P4 final review (7.5 / 6 / 6 / 8): each test is the reviewer's case."""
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


# ---- automation: rigid moves ---------------------------------------------------------------------------

def _square():  # principal moments equal: the axes do not tell the placement, the odd hole does
    return _plate([(-80, -80, 4.5), (80, -80, 4.5), (-80, 80, 4.5), (80, 80, 4.5), (30, -50, 2.0), (0, 0, 10)],
                  200, 200, 8)


@pytest.mark.parametrize("move", [bd.Pos(300, -100, 50), MOVE], ids=["translated", "rotated"])
def test_a_square_plate_moved_is_found_by_replay_and_script(tmp_path, move):
    m = gs.Model("sq")
    m.import_cad(_square())
    m.patches.add("bolt", m.features.holes(diameter="9 mm").nearest((80, 80, 4)).faces)
    m.fill_holes(m.features.holes(diameter=(0, 6.1)).nearest((30, -50, 4)))  # a single Feature is accepted
    code = m.to_script()
    f = tmp_path / "rev.step"
    bd.export_step(move * _square(), str(f))
    ms = _run_script(code, f)
    assert len(ms.patches["bolt"]) == 1 and len(ms.features.holes()) == 5
    rep = m.replace_geometry(str(f))
    assert rep["bolt"]["status"] == "ok" and len(m.features.holes()) == 5


def test_a_script_on_the_unmoved_part_says_nothing(tmp_path):
    m = gs.Model("sym")
    m.import_cad(_plate([(-50, 0, 4.5), (50, 0, 4.5)]))  # symmetric: two placements fit, identity is one
    m.patches.add("bolt", m.features.holes().nearest((50, 0, 3)).faces)
    f = tmp_path / "same.step"
    bd.export_step(_plate([(-50, 0, 4.5), (50, 0, 4.5)]), str(f))
    with warnings.catch_warnings():
        warnings.simplefilter("error", gs.RevisionWarning)
        ms = _run_script(m.to_script(), f)
    assert len(ms.patches["bolt"]) == 1


def test_a_picked_hole_that_is_gone_is_skipped_by_the_replay_too():
    H = [(-80, 0, 3.4), (0, 0, 3.4), (80, 0, 5)]
    m = gs.Model("p")
    m.import_cad(_plate(H))
    m.fill_holes(m.features.holes().nearest((-80, 0, 3)).faces)
    with pytest.warns(gs.RevisionWarning, match="gone on this revision, skipped"):
        m.replace_geometry(_plate(H[1:]))  # was RevisionError, even with allow_lost=True
    assert [h.callout for h in m.features.holes()] == ["Ø6.8 THRU", "Ø10 THRU"]


def test_a_picked_washer_ring_is_lost_not_swapped_for_the_plate_face():
    m = gs.Model("p")
    m.import_cad(_plate([(0, 0, 4.5)], 200, 120, 8))
    r = m.imprint_washers(m.features.holes()[0], "8 mm")  # a single Feature
    ring = [int(f) for f in r.created["washers"].ids if m.geometry.face_table.type[int(f) - 1] == "plane"][:1]
    m.patches.add("washer", m.geometry.select("face", ring))
    rep = m.replace_geometry(_plate([(1, 0, 4.5)], 200, 120, 8), allow_lost=True)
    assert rep["washer"]["status"] == "lost" and "instead of" in rep["washer"]["notes"][0]


def test_the_mesh_is_replayed_and_scripted_and_solid_changes_are_flagged(tmp_path):
    m = gs.Model("p")
    m.import_cad(_plate([(0, 0, 5)], 120, 80, 6))
    m.mesh_geometry("8 mm", order=1, local={m.features.holes().faces: "3 mm"})
    assert "m.mesh_geometry('8 mm'" in m.to_script() and "local={geo.features.holes().faces: '3 mm'}" in m.to_script()
    rep = m.replace_geometry(_plate([(10, 0, 5)], 120, 80, 6))
    assert m.mesh is not None and rep["(mesh)"]["status"] == "ok"
    two = bd.Compound([_plate([(10, 0, 5)], 120, 80, 6), bd.Pos(0, 0, 50) * bd.Box(10, 10, 10)])
    with pytest.warns(gs.RevisionWarning, match="2 solid"):
        rep = m.replace_geometry(two, dry_run=True)
    assert rep["(revision)"]["status"] == "changed"


# ---- ease of use / correctness: recognition -----------------------------------------------------------

def test_a_cross_bore_between_two_blind_holes_joins_nothing():
    b = bd.Box(60, 60, 40, align=C) - bd.Pos(0, 0, 28) * bd.Cylinder(3.4, 12, align=C) - bd.Cylinder(3.4, 12, align=C)
    b -= bd.Pos(0, 0, 20) * (bd.Rot(90, 0, 0) * bd.Cylinder(2, 100))  # passes between them, touching neither
    rows = gs.Model("a").import_cad(b).features.holes().table("rows")
    assert sorted((r["qty"], r["callout"]) for r in rows) == [(1, "Ø4 THRU"), (2, "Ø6.8 x 12 DEEP, flat bottom")]


@pytest.mark.parametrize("rim", ["round", "chamfer", "floor"])
def test_a_counterbore_with_an_edge_break_is_a_counterbore(rim):
    p = bd.Box(60, 60, 10, align=C) - bd.Cylinder(3, 40) - bd.Pos(0, 0, 7) * bd.Cylinder(5, 3, align=C)
    rims = [e for e in p.edges() if e.geom_type == bd.GeomType.CIRCLE and abs(e.radius - 5) < 1e-6]
    top = [e for e in rims if e.center().Z > 9.9]
    floor = [e for e in rims if abs(e.center().Z - 7) < 1e-6]
    p = bd.fillet(top, 0.5) if rim == "round" else bd.chamfer(top, 0.5) if rim == "chamfer" else bd.fillet(floor, 0.5)
    H = gs.Model("cb").import_cad(p).features.holes()
    assert H[0].callout.startswith("Ø6 THRU, CBORE Ø10 x 3 DEEP")
    assert len(H.geometry.features.holes(counterbore=True)) == 1


def test_chamfers_are_given_by_their_legs():
    p = bd.chamfer(bd.Box(100, 60, 10).edges().filter_by(bd.Axis.Z), 0.5)
    F = gs.Model("c").import_cad(p).features
    assert {c.callout for c in F.chamfers()} == {"0.5 x 45° (0.7071 wide)"}
    assert len(F.chamfers(max_leg="0.5 mm")) == 4 and len(F.chamfers(max_width="0.5 mm")) == 0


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
def test_a_waffle_in_assembly_coordinates_is_tiled_too():
    g = gs.Model("w").import_cad(bd.Pos(100, 50, -20) * (bd.Rot(25, -15, 40) * _waffle(10)))
    r = ops.defeature(g, g.features.fillets(max_radius=2.5).faces)
    assert r.report["method"].startswith("occ (tiled") and r.geometry.n_faces == 466  # was "occ (boxed)", 9.5x slower


def test_a_timed_out_box_is_not_retried_on_the_whole_part(monkeypatch):
    holes = [(x, 0, 1.0) for x in (-60, 0, 60)]
    g = gs.Model("p").import_cad(_plate(holes))
    calls = []

    def stuck(geo, ids, timeout):
        calls.append(geo.n_faces)
        raise ops.OccTimeout("OCC's defeaturing did not finish within 1 s")

    monkeypatch.setattr(ops, "_occ_defeature_boxed_in_time", stuck)
    monkeypatch.setattr(ops, "_fast_islands", lambda geo, ids: None)  # force the OCC paths
    with pytest.raises(ops.OccTimeout):
        ops.defeature(g, g.features.holes().faces)
    assert len(calls) == 1  # the looping call is not repeated on a bigger piece


def test_a_forked_occ_worker_dies_with_its_parent():
    import inspect

    assert "_die_with_parent()" in inspect.getsource(ops._occ_defeature_boxed_in_time)
    assert np.isfinite(ops.OCC_TIME_MAX) and ops.OCC_TIME_MAX <= 120
