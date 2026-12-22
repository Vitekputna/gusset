"""Round 19: the geometry review of 2026-12-21 (findings A3, B1-B3, C1, C2, C4, C6, D1-D4, S1 and friction).
Each test states the right answer from the part's own dimensions, not from an earlier run of gusset."""

import math
import subprocess
import sys
import time
import warnings

import numpy as np
import pytest
from build123d import (
    Align,
    Axis,
    Box,
    Cone,
    Cylinder,
    Plane,
    Pos,
    RectangleRounded,
    Rotation,
    SlotOverall,
    export_step,
    extrude,
    fillet,
)

import gusset as gs
from gusset import batch
from gusset.core import midsurface as MS
from gusset.core.features import RevisionWarning

pytestmark = pytest.mark.needs_gmsh


def cyl(r, h, at, d=(0, 0, 1)):
    return Plane(origin=at, z_dir=d) * Cylinder(r, h, align=(Align.CENTER, Align.CENTER, Align.MIN))


def cone(r0, r1, h, at, d=(0, 0, 1)):
    return Plane(origin=at, z_dir=d) * Cone(r0, r1, h, align=(Align.CENTER, Align.CENTER, Align.MIN))


def box(x0, y0, z0, x1, y1, z1):
    return Pos((x0 + x1) / 2, (y0 + y1) / 2, (z0 + z1) / 2) * Box(x1 - x0, y1 - y0, z1 - z0)


def drill(r, depth, at, d, tip=118):
    v = np.asarray(d, float) / np.linalg.norm(d)
    return cyl(r, depth, at, d) + cone(r, 0, r / math.tan(math.radians(tip / 2)), tuple(np.asarray(at) + v * depth), d)


def one(s):
    ss = s.solids()
    assert len(ss) == 1
    return ss[0]


def model(shape, name="p"):
    m = gs.Model(name, units="mm-t-s")
    m.import_cad(shape)
    return m


def save(shape, path):
    export_step(shape, str(path))
    return path


def callouts(m):
    return [h.callout for h in m.features.holes()] + [s.callout for s in m.features.slots()]


# ---- A3: callouts of bores with grooves, ports, seats; slots with a floor radius -------------------------------

def gland_bore():
    return box(0, 0, 0, 60, 60, 30) - cyl(6, 30, (30, 30, 0)) - cyl(8, 22, (30, 30, 8)) - cyl(9.75, 3, (30, 30, 17))


def test_a_gland_bore_with_a_radial_port_reads_as_one_counterbore():
    m = model(one(gland_bore() - cyl(2, 30, (30, 0, 12), (0, 1, 0))))
    got = callouts(m)
    assert "Ø12 THRU, CBORE Ø16 x 22 DEEP, groove Ø19.5 x 3 wide" in got  # (was: two cbores Ø16 x 10 and x 9)
    assert not [c for c in got if "far side" in c]


def test_a_blind_slot_with_a_floor_radius_has_its_depth_and_is_removed():
    sl = Pos(30, 30, 27) * extrude(SlotOverall(20, 5), 5)
    sl = fillet(sl.faces().sort_by(Axis.Z)[0].edges(), 0.5)
    s = one(box(0, 0, 0, 60, 60, 30) - sl)
    m = model(s)
    assert [x.callout for x in m.features.slots()] == ["slot 5 x 20 x 3 DEEP"]  # (was "THRU")
    v0 = m.geometry.volume()
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        r = m.make_mesh_ready("12 mm")
    assert not r.report["refused"] and not m.features.slots()  # (was: refused, no word; a second call removed it)
    assert m.geometry.volume() - v0 == pytest.approx(60 * 60 * 30 - s.volume, rel=1e-6)
    assert not [x for x in w if issubclass(x.category, RevisionWarning)]


def test_a_countersink_in_a_counterbore_floor_is_in_the_callout():
    s = box(0, 0, 0, 60, 60, 30) - cyl(2.75, 30, (30, 30, 0)) - cyl(6, 3, (30, 30, 27))
    s = s - cone(2.75, 5, 2.25, (30, 30, 24.75))
    assert callouts(model(one(s))) == ["Ø5.5 THRU, CBORE Ø12 x 3 DEEP, CSK Ø10 x 90°"]


def test_a_face_groove_around_a_port_is_a_groove_not_a_counterbore():
    ring = cyl(8, 1.8, (30, 30, 28.2)) - cyl(5.5, 1.8, (30, 30, 28.2))
    m = model(one(box(0, 0, 0, 60, 60, 30) - cyl(3, 30, (30, 30, 0)) - ring))
    assert callouts(m) == ["Ø6 THRU"]  # (was "Ø16 THRU")
    g = m.features.grooves()
    assert len(g) == 1 and g[0].callout == "face groove Ø16 / Ø11 x 1.8 DEEP"
    assert m.features.summary()["grooves"] == 1


def test_a_tapered_bore_is_listed_where_holes_are_looked_for():
    m = model(one(box(0, 0, 0, 60, 60, 20) - cone(4.5, 5, 20, (30, 30, 0))))
    assert not len(m.features.holes())
    t = m.features.tapered_bores()
    assert len(t) == 1 and t[0].callout.startswith("tapered bore Ø10 / Ø9")
    assert "tapered_bores()" in m.features.holes().table()  # the empty table says where else to look


# ---- B1, B2: seats and bores that other holes end in ---------------------------------------------------------

@pytest.mark.parametrize("d,D,t,n", [(4.5, 9, 4, 1), (5.5, 11, 8, 1), (6, 12, 8, 3), (3.3, 6.3, 2, 1)])
def test_fill_seats_fills_countersinks(d, D, t, n):
    s = box(0, 0, 0, 40 * n, 40, t)
    h = (D - d) / 2
    for i in range(n):
        s = s - cyl(d / 2, t, (20 + 40 * i, 20, 0)) - cone(d / 2, D / 2, h, (20 + 40 * i, 20, t - h))
    m = model(one(s))
    v0 = m.geometry.volume()
    m.fill_seats()
    cone_v = math.pi * h / 3 * (D * D + D * d + d * d) / 4 - math.pi * d * d / 4 * h
    assert m.geometry.volume() - v0 == pytest.approx(n * cone_v, rel=1e-6)  # (was: 0, seats kept)
    assert [x.callout for x in m.features.holes()] == [f"Ø{d:g} THRU"] * n


def manifold(gallery=True):
    s = box(0, 0, 0, 100, 60, 40)
    if gallery:
        s = s - drill(4, 85, (0, 30, 20), (1, 0, 0)) - cyl(6, 10, (0, 30, 20), (1, 0, 0))
    for x in (20, 45, 70):
        s = s - drill(3, 20, (x, 30, 40), (0, 0, -1)) - cyl(7, 12, (x, 30, 40), (0, 0, -1))
    return one(s)


def test_filling_a_gallery_leaves_the_risers_ending_at_it():
    m = model(manifold())
    r = m.fill_holes(m.features.holes(diameter="8 mm"))
    assert r.report["method"] == "cavity fill" and any("now end at its surface" in n for n in r.report["notes"])
    # no hole runs through the far wall (was: the risers were extended through the bottom, 3x Ø6 THRU)
    assert not [h for h in m.features.holes() if "THRU" in h.callout]
    risers = m.features.holes(diameter="6 mm")
    assert len(risers) == 3 and all("CBORE Ø14 x 12 DEEP" in h.callout for h in risers)
    # the risers are drilled 20 deep to the shoulder with a 118° tip, through the gallery wall: what is filled
    # is the gallery, minus nothing - the volume is the plain block minus the three risers as far as the gallery
    assert m.geometry.volume() > manifold(gallery=False).volume


# ---- C1, C2, C4: recorded query operations on a revision -----------------------------------------------------

def ring(change=None):
    s = cyl(100, 12, (0, 0, 0)) - cyl(80, 12, (0, 0, 0))
    for k in range(12):
        a = math.radians(30 * k + 7 * (k % 2))
        d = 8.5
        if k % 3 == 0 and change == "del":
            continue
        if k % 3 == 0 and isinstance(change, float):
            d = change
        s = s - cyl(d / 2, 12, (90 * math.cos(a), 90 * math.sin(a), 0))
    if change == "extra":
        s = s - cyl(4.25, 12, (90 * math.cos(math.radians(15)), 90 * math.sin(math.radians(15)), 0))
    return one(s)


def replayed(m, rev, tmp_path, tag):
    """(replay warnings, batch status, script exit code) on revision ``rev``."""
    scr = tmp_path / f"{tag}.py"
    m.save_script(scr)
    status = batch.run(m, [rev], tmp_path / tag)["reports"][0]["status"]
    q = subprocess.run([sys.executable, str(scr), str(rev)], capture_output=True, text=True)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        m.replace_geometry(rev)
    return [str(x.message) for x in w if issubclass(x.category, RevisionWarning)], status, q


@pytest.mark.parametrize("op", ["resize", "fill"])
@pytest.mark.parametrize("change", ["no", "4 now Ø9", "4 deleted", "1 more"])
def test_a_query_operation_on_a_revision_is_compared_with_what_it_did(tmp_path, op, change):
    a = save(ring(), tmp_path / "a.step")
    rev = save(ring({"no": None, "4 now Ø9": 9.0, "4 deleted": "del", "1 more": "extra"}[change]), tmp_path / "b.step")
    m = model(a)
    if op == "resize":
        m.resize_holes(m.features.holes(diameter="8.5 mm"), "8 mm")
    else:
        m.fill_holes(m.features.holes(diameter="8.5 mm"))
    said, status, q = replayed(m, rev, tmp_path, f"{op}{change[0]}")
    if change == "no":
        assert said == [] and status == "ok" and q.returncode == 0
    else:  # (was: nothing said, batch ok, script exit 0)
        assert said and status == "warn" and q.returncode == 0 and "check" in q.stderr + q.stdout
        key = {"4 now Ø9": "not taken", "4 deleted": "gone", "1 more": "also takes"}[change]
        assert any(key in s for s in said), said


# ---- C6: imprint_pad in a generated script follows the part ---------------------------------------------------

def pad_part(t=8):
    s = box(0, 0, 0, 120, 80, t)
    for x, y, r in ((10, 10, 3.3), (110, 70, 3.3), (30, 60, 5)):
        s = s - cyl(r, t, (x, y, 0))
    return one(s)


@pytest.mark.parametrize("how", ["shifted", "rotated"])
def test_a_scripted_pad_lands_where_replay_puts_it(tmp_path, how):
    a = save(pad_part(), tmp_path / "a.step")
    moved = Pos(15, 5, 0) * pad_part() if how == "shifted" else Pos(10, 20, 30) * Rotation(20, 30, 40) * pad_part()
    rev = save(one(moved), tmp_path / "b.step")
    m = model(a)
    m.imprint_pad(m.geometry.face_at((60, 40, 8)), (80, 40, 8), radius=8)
    m.patches.add("sensor", m.geometry.face_at((80, 40, 8)))
    scr = tmp_path / "p.py"
    m.save_script(scr)
    probe = tmp_path / "probe.py"
    probe.write_text(scr.read_text() + "\nft = m.geometry.face_table\nprint('PAD', [(list(map(float, "
                     "ft.centroid[i - 1])), float(ft.area[i - 1])) for i in m.patches['sensor'].ids])\n")
    q = subprocess.run([sys.executable, str(probe), str(rev)], capture_output=True, text=True)
    assert q.returncode == 0, q.stderr[-500:]  # (rotated: was exit 1)
    m.replace_geometry(rev)
    ft = m.geometry.face_table
    want = [(ft.centroid[i - 1], ft.area[i - 1]) for i in m.patches["sensor"].ids]
    got = eval(q.stdout.split("PAD", 1)[1])  # noqa: S307 - our own print
    assert len(got) == len(want) == 1
    assert np.allclose(got[0][0], want[0][0], atol=1e-6) and got[0][1] == pytest.approx(math.pi * 64, rel=1e-3)
    if how == "shifted":
        assert np.allclose(got[0][0], (95, 45, 8), atol=1e-6)  # (was: the old place, patch = whole top face)


# ---- D1-D4: midsurfaces of ribbed, boxed, finned and posted parts ---------------------------------------------

def test_crossing_ribs_are_counted_once():
    L, c = 600, 300
    s = one(box(0, 0, 0, L, L, 3) + box(c - 1.5, 0, 3, c + 1.5, L, 13) + box(0, c - 1.5, 3, L, c + 1.5, 13))
    mid = model(s).midsurface()
    assert mid.report["mass_ratio"] == pytest.approx(1.0, abs=0.01)  # (was 1.037: rib tops paired with the bottom)


def rib_block():
    s = box(0, 0, 0, 120, 80, 6)
    for x in (30, 60, 90):
        s = s + box(x - 2.5, 0, 6, x + 2.5, 80, 20)
    return one(s + box(0, 37.5, 6, 120, 42.5, 20))


def test_a_rib_grid_is_counted_once_and_kept_whole():
    m = model(rib_block())
    mid = m.midsurface()
    # plate at t 6 + ribs 5 thick from the plate's mid plane (z 3) to their tops (z 20): the shell's own idealisation
    assert mid.report["shell_volume"] == pytest.approx(120 * 80 * 6 + (3 * 80 + 120) * 17 * 5)  # (was 1.87 x solid)
    # the pieces of the long rib between the crossing ones are rib, not lugs (were left out as 4 chunky regions)
    assert mid.report["excluded_chunky"] == [] and not mid.report["checks"]["false_holes"]


def ebox(ri=2.0, ro=4.0):
    inner = Pos(0, 0, 2) * extrude(RectangleRounded(156, 116, ri), 38)
    return one(extrude(RectangleRounded(160, 120, ro), 40) - inner)


def free_edges_below_the_rim(mid):
    """Free mid edges anywhere but on the box's open top (z 40)."""
    g = mid.model.geometry
    ev = np.diff(g.adjacency.edge_faces.ptr)
    return [e + 1 for e in np.flatnonzero(ev == 1) if g.edge_table.bbox[e][2] < 40 - 1e-6]


@pytest.mark.parametrize("prep", [None, "4 mm"])
def test_box_walls_meet_at_rounded_corners(prep):
    m = model(ebox())
    if prep:
        m.make_mesh_ready(prep)  # takes the inner R2 off, keeps the outer R4
    mid = m.midsurface()
    assert free_edges_below_the_rim(mid) == []  # (was after make_mesh_ready: a slit down every corner, no word)
    assert mid.report["checks"]["open_corners"] == [] and mid.warnings == []


def test_an_open_corner_is_reported(monkeypatch):
    monkeypatch.setattr(MS, "_sharpened", lambda geo, pairs: None)  # the round-18 trim: walls stop short
    m = model(ebox())
    m.make_mesh_ready("4 mm")
    mid = m.midsurface()
    assert len(mid.report["checks"]["open_corners"]) == 4
    assert [w for w in mid.warnings if "do not meet" in w]


def test_fins_are_not_paired_across_the_air_between_them():
    s = box(0, 0, 0, 80, 60, 4)
    for k in range(12):
        s = s + box(3 + 6 * k, 0, 4, 5 + 6 * k, 60, 30)
    mid = model(one(s)).midsurface()
    assert mid.report["mass_ratio"] == pytest.approx(1.0, abs=0.06)  # (was 3.20: plates 7.5 thick across the gaps)


def test_solid_posts_are_listed_and_come_back_as_masses():
    from gusset import fem

    s = box(0, 0, 0, 240, 160, 3)
    for x, y in ((20, 20), (220, 20), (20, 140), (220, 140)):
        s = s + cyl(4, 20, (x, y, 3))
    s = one(s)
    m = model(s)
    mid = m.midsurface()
    lumps = [c for c in mid.report["excluded_chunky"] if c.get("kind") == "lump"]
    assert len(lumps) == 4 and sum(c["volume"] for c in lumps) == pytest.approx(4 * math.pi * 16 * 20, rel=0.01)
    assert [w for w in mid.warnings if "lump" in w]  # (was: 3.4 % of the mass gone without a word)
    m.materials.add("al", E="70 GPa", nu=0.33, rho="2700 kg/m^3")
    p = fem.Problem(m)
    p.solid_section("s", "al", m.geometry.solids)
    q = p.to_shells(mid, chunky_masses=True)
    assert len(q.masses) == 4
    assert mid.report["mass_ratio_with_chunks"] == pytest.approx(1.0, abs=0.005)


# ---- S1: the inside test, and time with many ribs, pockets and counterbores -----------------------------------

def test_the_ray_inside_test_agrees_with_occ():
    from OCP.BRepClass3d import BRepClass3d_SolidClassifier
    from OCP.gp import gp_Pnt
    from OCP.TopAbs import TopAbs_IN

    s = one(rib_block() - cyl(10, 6, (45, 20, 0)) - cyl(3, 20, (60, 40, 6)))
    m = model(s)
    cls = MS._Classifier(m.geometry.shape, 1e-6)
    rng = np.random.default_rng(1)
    lo, hi = np.array([-5.0, -5, -5]), np.array([125.0, 85, 25])
    pts = lo + rng.random((1500, 3)) * (hi - lo)
    occ = BRepClass3d_SolidClassifier(s.wrapped)
    ref = []
    for p in pts:
        occ.Perform(gp_Pnt(*map(float, p)), 1e-7)
        ref.append(occ.State() == TopAbs_IN)
    assert [bool(cls.inside(p)) for p in pts] == ref


@pytest.mark.slow
def test_midsurface_time_grows_about_linearly_with_ribs():
    def part(n):
        s = box(0, 0, 0, 12 * n, 100, 3)
        for k in range(n):
            s = s + box(12 * k + 5, 0, 3, 12 * k + 7, 100, 15)
        return one(s)

    t = []
    for n in (30, 120):
        m = model(part(n))
        t0 = time.perf_counter()
        m.midsurface(max_thickness=5)
        t.append(time.perf_counter() - t0)
    assert t[1] / t[0] < 10  # 4x the ribs: ~6.5x alone (was ~16x: n^1.9-2.1; 120 ribs 8 s, were ~60 s)


# ---- friction --------------------------------------------------------------------------------------------------

def test_selections_add_up_as_a_union():
    m = model(one(box(0, 0, 0, 10, 10, 10)))
    a = m.geometry.face_at((0, 5, 5))
    b = m.geometry.face_at((10, 5, 5))
    assert sorted((a + b).ids) == sorted((a | b).ids) and len(a + b) == 2  # (was TypeError)


def test_a_bent_channel_does_not_say_its_bend_radii_are_left_out():
    outer = fillet(box(0, 0, 0, 60, 40, 40).edges().filter_by(Axis.Y).group_by(Axis.Z)[-1], 6)
    inner = fillet(box(3, -1, -1, 57, 41, 37).edges().filter_by(Axis.Y).group_by(Axis.Z)[-1], 3)
    mid = model(one(outer - inner)).midsurface()
    assert "fillets_left_out" not in mid.report
    assert not [w for w in mid.warnings if "fillet" in w.lower()], mid.warnings  # (the R3 inside the R6 is in)


@pytest.mark.needs_solver("ccx")
def test_a_force_on_a_plate_end_face_survives_to_shells(tmp_path):
    from gusset import fem
    from gusset.fem.problem import ProblemError

    m = model(one(box(0, 0, 0, 100, 40, 3)))
    m.materials.add("al", E="70 GPa", nu=0.33, rho="2700 kg/m^3")
    p = fem.Problem(m)
    p.solid_section("s", "al", m.geometry.solids)
    p.fix("root", m.geometry.face_at((0, 20, 1.5)), "all")
    c = p.distributing_coupling("load", (100, 20, 1.5), m.geometry.face_at((100, 20, 1.5)))
    p.static("z", [p.force(c, (0, 0, "10 N"))])
    mid = m.midsurface()
    q = p.to_shells(mid)
    assert [n for n in q.conversion if "translations only" in n]
    mid.model.mesh_geometry(2, order=2, dim=2)
    r = q.run("calculix", tmp_path / "q")  # (was: "needs >= 3 non-collinear nodes")
    uz = r["z"].displacement.at([q.build().ref_nodes["load"][0]])[0][2]
    assert uz == pytest.approx(10 * 100**3 / (3 * 70000 * 40 * 27 / 12), rel=0.05)
    p.static("m", [p.moment(c, (0, "100 N*mm", 0))])  # a moment about the edge line cannot be averaged onto it
    with pytest.raises(ProblemError, match="rigid coupling"):
        p.to_shells(mid)
