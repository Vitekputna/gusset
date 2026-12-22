"""Round 20: the geometry review of 2026-12-22 (findings N1-N11 and friction). Each test states the right answer
from the part's own dimensions or a build123d model of the intended result, not from an earlier run of gusset."""

import math
import subprocess
import sys
import warnings

import numpy as np
import pytest
from build123d import (
    Align,
    Box,
    Cone,
    Cylinder,
    GeomType,
    Plane,
    Pos,
    RectangleRounded,
    Rotation,
    Vector,
    export_step,
    extrude,
    fillet,
)

import gusset as gs
from gusset import batch
from gusset.core import ops
from gusset.core.features import RevisionWarning
from gusset.fem.problem import _flipped_shell_nodes

pytestmark = pytest.mark.needs_gmsh


def cyl(r, h, at, d=(0, 0, 1)):
    return Plane(origin=at, z_dir=d) * Cylinder(r, h, align=(Align.CENTER, Align.CENTER, Align.MIN))


def cone(r0, r1, h, at, d=(0, 0, 1)):
    return Plane(origin=at, z_dir=d) * Cone(r0, r1, h, align=(Align.CENTER, Align.CENTER, Align.MIN))


def drill(r, depth, at, d):
    v = Vector(*d).normalized()
    return cyl(r, depth, at, d) + cone(r, 0, r / math.tan(math.radians(59)), tuple(Vector(*at) + v * depth), d)


def box(x0, y0, z0, x1, y1, z1):
    return Pos((x0 + x1) / 2, (y0 + y1) / 2, (z0 + z1) / 2) * Box(x1 - x0, y1 - y0, z1 - z0)


def one(s):
    ss = s.solids()
    assert len(ss) == 1
    return ss[0]


def model(shape):
    m = gs.Model("p", units="mm-t-s")
    m.import_cad(shape)
    return m


def caught(fn):
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        out = fn()
    return out, [str(x.message) for x in w]


# ---- N2, N9: picks by a hole's entry point take that hole, all of its drilling ----------------------------------

def manifold():
    s = box(0, 0, 0, 80, 50, 30) - drill(3, 60, (0, 15, 15), (1, 0, 0)) - cyl(4, 6, (0, 15, 15), (1, 0, 0))
    return one(s - drill(2.5, 35, (20, 50, 15), (0, -1, 0)))


def test_nearest_to_a_charted_entry_point_is_that_hole():
    m = model(manifold())
    h = m.features.holes().nearest((0, 15, 15))  # the gallery's entry; the tee's axis midpoint is nearer
    assert h.callout.startswith("Ø6 x 60 DEEP") and np.allclose(h.entry_point, (0, 15, 15))


def crossed(a=6.0):
    s = box(0, 0, 0, 120, 80, 30)
    if a:
        s = s - cyl(a / 2, 120, (0, 20, 15), (1, 0, 0))
    s = s - cyl(3, 80, (30, 0, 15), (0, 1, 0))
    return one(s - drill(3, 28, (90, 20, 30), (0, 0, -1)))


@pytest.mark.parametrize("op", ["fill", "resize"])
def test_a_pick_of_one_segment_takes_the_whole_drilling(op):
    m = model(crossed())
    v0 = m.geometry.volume()
    pick = m.features.holes_at([(120, 20, 15)])
    assert len(pick) == 1  # one segment of "Ø6 THRU (3 segments)"
    if op == "fill":
        _r, said = caught(lambda: m.fill_holes(pick))
        truth = crossed(0).volume
    else:
        _r, said = caught(lambda: m.resize_holes(pick, "5 mm"))
        truth = crossed(5.0).volume
    assert m.geometry.volume() - v0 == pytest.approx(truth - v0, rel=1e-5)  # (was 776 of 3105 / 240 of 962)
    assert [s for s in said if "1 of the 3 segments of the Ø6 THRU (3 segments)" in s]


def test_a_query_taking_all_segments_says_nothing():
    m = model(crossed())
    _r, said = caught(lambda: m.fill_holes(m.features.holes(diameter="6 mm", through=True)))
    assert not [s for s in said if "drilling" in s]


# ---- N10: a recorded query or size rule that no longer removes what it did -------------------------------------

def lug(rf):
    s = Pos(60, 40, 0) * extrude(RectangleRounded(120, 80, 6), 10) + cyl(15, 8, (40, 40, 10))
    s = fillet([e for e in s.edges().filter_by(GeomType.CIRCLE)
                if abs(e.radius - 15) < 1e-6 and abs(e.center().Z - 10) < 1e-6], rf)
    return one(s - cyl(6, 18, (40, 40, 0)))


def three_paths(m, rev, tmp_path):
    """(revision warnings of replay, batch status, script output) on revision ``rev``."""
    scr = tmp_path / "p.py"
    m.save_script(scr)
    status = batch.run(m, [rev], tmp_path / "b")["reports"][0]["status"]
    q = subprocess.run([sys.executable, str(scr), str(rev)], capture_output=True, text=True)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        m.replace_geometry(rev)
    return [str(x.message) for x in w if issubclass(x.category, RevisionWarning)], status, q


@pytest.mark.parametrize("how,rf", [("query", 3.0), ("query", 2.0), ("mesh_ready", 2.5), ("mesh_ready", 2.0)])
def test_a_fillet_the_recorded_run_removed_and_that_stays_now_is_said(tmp_path, how, rf):
    a = tmp_path / "a.step"
    export_step(lug(2.0), str(a))
    rev = tmp_path / "rev.step"
    export_step(lug(rf), str(rev))
    m = model(a)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if how == "query":
            m.defeature(m.features.fillets(max_radius="2.5 mm"))
        else:
            m.make_mesh_ready("4 mm")
    said, status, q = three_paths(m, rev, tmp_path)
    if rf == 2.0:  # the same part: nothing to say
        assert not [s for s in said if "stay now" in s] and status == "ok" and q.returncode == 0
    else:  # (was: kept silently in all three)
        assert [s for s in said if "1 feature(s) it removed in the recorded run stay now" in s]
        assert status == "warn" and q.returncode == 0 and "stay now" in q.stderr + q.stdout


# ---- N3: a counterbore cut into by a neighbouring hole -----------------------------------------------------------

def plate_n3(cb=True, bore=True):
    s = box(0, 0, 0, 50, 60, 10)
    if bore:
        s = s - cyl(3.3, 10, (20, 30, 0))
    if cb:
        s = s - cyl(5.5, 5, (20, 30, 5))
    return one(s - cyl(2, 10, (27, 30, 0)))


def test_a_counterbore_cut_by_a_neighbour_is_part_of_its_hole():
    m = model(plate_n3())
    h = m.features.holes(diameter="6.6 mm")
    assert [x.callout for x in h] == ["Ø6.6 THRU, CBORE Ø11 x 5 DEEP"] and np.allclose(h[0].entry_point, (20, 30, 10))
    v0 = m.geometry.volume()
    m.fill_holes(h)
    assert m.geometry.volume() - v0 == pytest.approx(plate_n3(cb=False, bore=False).volume - v0, rel=1e-6)  # (171)
    assert not len(m.features.notches())
    m = model(plate_n3())
    m.fill_seats()  # (was: "gone ... ambiguous", nothing done)
    assert m.geometry.volume() - v0 == pytest.approx(plate_n3(cb=False).volume - v0, rel=1e-6)


# ---- N1: an entry undercut is no chamfer -------------------------------------------------------------------------

def tapped(ring):
    s = box(0, 0, 0, 40, 30, 20)
    for x in (10, 30):
        s = s - drill(1.65, 10, (x, 15, 20), (0, 0, -1))
        if ring == "undercut":  # Ø4.1 0.4 below the face, Ø3.3 at it: widens into the part
            s = s - cone(2.05, 1.65, 0.4, (x, 15, 19.6))
        elif ring == "chamfer":
            s = s - cone(1.65, 2.05, 0.4, (x, 15, 19.6))
    return one(s)


def test_an_entry_undercut_is_called_so_and_removed_by_re_drilling():
    m = model(tapped("undercut"))
    assert {h.callout for h in m.features.holes()} == {"Ø3.3 x 10 DEEP, 118° drill point, undercut Ø4.1 x 0.4 entry"}
    assert [c.callout for c in m.features.chamfers()] == ["undercut Ø4.1 x 0.4 at a hole"] * 2  # (was "C0.4 entry")
    v0 = m.geometry.volume()
    m.make_mesh_ready("2 mm")  # (was: both holes capped into sealed voids)
    assert m.geometry.volume() - v0 == pytest.approx(tapped(None).volume - v0, rel=1e-6)
    assert len(m.features.holes()) == 2 and len(ops._explore(m.geometry.shape_of("solid", 1), _shell())) == 1


def _shell():
    from OCP.TopAbs import TopAbs_SHELL

    return TopAbs_SHELL


def test_a_defeature_that_would_seal_a_hole_is_refused():
    m = model(tapped("undercut"))
    h = m.features.holes()[0]
    cone_f = [f for s_ in h.params["segments"] if s_["kind"] == "undercut" for f in s_["faces"]]
    with pytest.raises(ops.OperationError, match="seals"):
        m.defeature(m.geometry.select("face", cone_f))


# ---- N4, N5: a drilled elbow and a counterdrill ------------------------------------------------------------------

def elbow(gallery=True, riser=True, rb=2.5, cb=True):
    s = box(0, 0, 0, 80, 50, 30)
    if gallery:
        s = s - drill(3, 60, (0, 15, 15), (1, 0, 0))
        if cb:
            s = s - cyl(4, 6, (0, 15, 15), (1, 0, 0))
    if riser:
        s = s - drill(rb, 15, (60, 15, 30), (0, 0, -1))
    return one(s)


def test_a_drilled_elbow_reads_as_two_blind_drills():
    assert sorted(h.callout for h in model(elbow()).features.holes()) == [
        "Ø5 x 15 DEEP, 118° drill point", "Ø6 x 60 DEEP, 118° drill point, CBORE Ø8 x 6 DEEP"]  # (were THRU)


@pytest.mark.parametrize("op,truth", [
    ("fill riser", dict(riser=False)), ("fill gallery", dict(gallery=False)),
    ("resize riser", dict(rb=2.0)), ("fill seats", dict(cb=False))])
def test_holes_of_a_drilled_elbow_are_edited_as_drilled(op, truth):
    m = model(elbow())
    v0 = m.geometry.volume()
    {"fill riser": lambda: m.fill_holes(m.features.holes(diameter="5 mm")),
     "fill gallery": lambda: m.fill_holes(m.features.holes(diameter="6 mm")),
     "resize riser": lambda: m.resize_holes(m.features.holes(diameter="5 mm"), "4 mm"),
     "fill seats": lambda: m.fill_seats()}[op]()  # (all four raised)
    assert m.geometry.volume() - v0 == pytest.approx(elbow(**truth).volume - v0, rel=1e-5)
    assert m.geometry.n_solids == 1


def counterdrill(r=2.0):
    s = box(-20, -20, 0, 20, 20, 20) - cyl(r, 20, (0, 0, 0)) - cyl(4, 6, (0, 0, 20), (0, 0, -1))
    return one(s - cone(4, 0, 4 / math.tan(math.radians(59)), (0, 0, 14), (0, 0, -1)))


def test_a_counterdrill_is_called_so_and_resized():
    m = model(counterdrill())
    assert [h.callout for h in m.features.holes()] == ["Ø4 THRU, CBORE Ø8 x 6 DEEP (118° floor)"]
    m.resize_holes(m.features.holes(), "3 mm")  # (raised)
    assert m.geometry.volume() == pytest.approx(counterdrill(1.5).volume, rel=1e-6)
    assert [h.callout for h in m.features.holes()] == ["Ø3 THRU, CBORE Ø8 x 6 DEEP (118° floor)"]
    assert m.geometry.n_faces == 9  # (box 6, counterbore, its conical floor, bore: no faces left split)


# ---- N6: a pad on a plate made thicker in place -----------------------------------------------------------------

def pad_plate(t=6):
    s = box(-60, -60, 0, 60, 60, t) - cyl(20, t, (0, 0, 0)) - cyl(2, t, (30, -40, 0))
    for x in (-50, 50):
        for y in (-50, 50):
            s = s - cyl(2.75, t, (x, y, 0))
    return one(s)


def test_a_pad_follows_a_plate_made_thicker(tmp_path):
    a, rev = tmp_path / "a.step", tmp_path / "t8.step"
    export_step(pad_plate(), str(a))
    export_step(pad_plate(8), str(rev))
    m = model(a)
    m.imprint_pad(m.geometry.face_at((0, 30, 6)), (0, 30, 6), radius=6)
    m.patches.add("pad", m.geometry.face_at((0, 30, 6)))
    said, status, q = three_paths(m, rev, tmp_path)  # (was: RevisionError, exit 1, failed)
    assert q.returncode == 0 and status == "warn" and "moved along its normal by +2" in q.stderr + q.stdout
    assert said and m.patches._p["pad"].status == "changed"  # (the replay: in the report's notes)
    ft = m.geometry.face_table
    (i,) = m.patches["pad"].ids
    assert np.allclose(ft.centroid[i - 1], (0, 30, 8), atol=1e-6) and ft.area[i - 1] == pytest.approx(36 * math.pi)


# ---- N8, N11, N7: shells ----------------------------------------------------------------------------------------

@pytest.mark.needs_solver("ccx")
def test_a_load_on_a_rounded_plate_end_runs_on_shells(tmp_path):
    from gusset import fem

    m = model(one(box(0, 0, 0, 100, 40, 3) + Pos(100, 20, 1.5) * Rotation(90, 0, 0) * Cylinder(1.5, 40)))
    m.materials.add("al", E="70 GPa", nu=0.33, rho="2700 kg/m^3")
    p = fem.Problem(m)
    p.solid_section("s", "al", m.geometry.solids)
    p.fix("root", m.geometry.face_at((0, 20, 1.5)), "all")
    c = p.distributing_coupling("load", (100, 20, 1.5), m.geometry.face_at((101.5, 20, 1.5)))
    p.static("z", [p.force(c, (0, 0, "-10 N"))])
    mid = m.midsurface()
    q = p.to_shells(mid)
    mid.model.mesh_geometry(3, order=2, dim=2)
    q.run("calculix", tmp_path / "q")  # (was: "needs >= 3 non-collinear nodes")
    assert [n for n in q.conversion if "translations only" in n]


def avionics_box():
    o = extrude(RectangleRounded(150, 100, 5.5), 40)
    s = o - Pos(0, 0, 3) * extrude(RectangleRounded(145, 95, 3), 40)
    for x in (-55, 55):
        for y in (-30, 30):
            s = s + cyl(4, 10, (x, y, 3))
            s = s - cyl(1.25, 8, (x, y, 13), (0, 0, -1))
    return one(s)


def test_thick_standoffs_are_chunks_and_rerun_without_them_lists_them():
    m = model(avionics_box())
    mid = m.midsurface()
    v_post = math.pi * (16 * 10 - 1.25**2 * 8)
    chunks = mid.report["excluded_chunky"]  # (were tube shells with t/R ~ 1)
    assert len(chunks) == 4 and all(c["volume"] == pytest.approx(v_post, rel=0.01) for c in chunks)
    plates = [p for p in mid.pairs]
    mid2 = mid.rerun(pairs=plates)
    lumps = [c for c in mid2.report["excluded_chunky"] if c.get("kind") == "lump"]
    assert len(lumps) == 4 and all(c["volume"] == pytest.approx(v_post, rel=0.01) for c in lumps)  # (were not listed)


class _FE:
    def __init__(self, flip):
        self.node_ids = np.arange(1, 7)
        self.xyz = np.array([[0, 0, 0], [1, 0, 0], [2, 0, 0], [0, 1, 0], [1, 1, 0], [2, 1, 0]], float)
        b = [4, 5, 2] if flip else [2, 5, 4]
        self.blocks = [("tri3", np.array([1, 2]), np.array([[1, 2, 4], b]), 1),
                       ("tri3", np.array([3]), np.array([[2, 3, 5]]), 1)]


def test_shells_facing_opposite_ways_in_one_plane_are_found():
    assert _flipped_shell_nodes(_FE(False)) == []
    assert _flipped_shell_nodes(_FE(True)) == [2, 4, 5]


# ---- friction -------------------------------------------------------------------------------------------------

def test_feature_lists_add_up():
    s = box(0, 0, 0, 60, 40, 10) - cyl(3, 10, (15, 20, 0)) - cyl(4, 10, (45, 20, 0)) - cyl(3, 10, (30, 30, 0))
    m = model(one(s))
    a, b = m.features.holes(diameter="6 mm"), m.features.holes(diameter="8 mm")
    u = a + b
    assert len(u) == 3 and len(a | b) == 3 and u.faces.recipe[0] == "or"  # (was a plain list / TypeError)
    m.fill_holes(u)
    assert not len(m.features.holes())


def test_write_shell_deck_names_a_missing_material(tmp_path):
    from gusset import fem
    from gusset.fem.problem import ProblemError

    m = model(one(box(0, 0, 0, 100, 40, 3)))
    mid = m.midsurface()
    with pytest.raises(ProblemError, match="no material 'steel'"):
        fem.write_shell_deck(mid, tmp_path / "x.bdf", "steel", size=10)
