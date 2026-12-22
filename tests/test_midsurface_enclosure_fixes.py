"""Midsurface fixes found on a two-body electronics enclosure (lid on a base, 2026-12-10).

1. A corner radius whose extension wraps a full turn was built with its seam at the face's own u0:
   OCC's Common then returned a scrap (8.7 instead of 832 mm^2) - three of four corners lost.
2. A mid cylinder split at a seam grew into two coincident full cylinders: the batch trim returned
   nothing for *every* face, and the run failed with "no mid-surface piece survived trimming".
3. Bodies that touch (lid on base) were trimmed against one compound tool: on the enclosure (bosses
   excluded) this crashed in BRepMesh on a degenerate piece where a lid wall's extension ran into
   the base. Each body is now trimmed against itself; test_lid_on_a_touching_base_plate guards the
   behaviour but did not reproduce the crash (the Onshape part did).
4. The batch trim can drop faces without failing: checked, and trimmed one by one if so.
5. A cut made only by another face's discarded extension (the disc a corner radius' full turn cuts
   out of the top plate around a boss) was dropped: a hole with free edges in solid plate.
"""

import numpy as np
import pytest

import gusset as gs
from gusset.core import midsurface as M

bd = pytest.importorskip("build123d")
C = (bd.Align.CENTER, bd.Align.CENTER, bd.Align.MIN)
L_, W_, H_, T_, R_OUT = 124.0, 82.0, 40.0, 3.0, 7.0


def _lid(boss: bool):
    """Open-bottom box: 3 mm walls and top, R7 outside / R4 inside vertical corners; optionally a
    counterbored Ø12 boss under the top near each corner."""
    outer = bd.fillet(bd.Box(L_, W_, H_, align=C).edges().filter_by(bd.Axis.Z), R_OUT)
    inner = bd.fillet(bd.Box(L_ - 2 * T_, W_ - 2 * T_, H_ - T_, align=C).edges().filter_by(bd.Axis.Z), R_OUT - T_)
    lid = outer - inner
    if boss:
        cx, cy = 0.5 * (L_ - 2 * T_) - 6.0, 0.5 * (W_ - 2 * T_) - 6.0
        for sx in (-1, 1):
            for sy in (-1, 1):
                lid = lid + bd.Pos(sx * cx, sy * cy, H_ - T_ - 6.0) * bd.Cylinder(6.0, 6.0, align=C)
                lid = lid - bd.Pos(sx * cx, sy * cy, H_ - 5.0) * bd.Cylinder(3.25, 5.0, align=C)
                lid = lid - bd.Pos(sx * cx, sy * cy, H_ - T_ - 6.0) * bd.Cylinder(1.6, 10.0, align=C)
    return lid


def _expected_top_area(holes: int) -> float:
    a, b, r = L_ - T_, W_ - T_, R_OUT - 0.5 * T_  # mid outline with R5.5 corners
    return a * b - 4 * r * r * (1 - np.pi / 4) - holes * np.pi * 3.25 ** 2


def _top_face(r):
    ft = r.geometry.face_table
    zs = [f for f in range(1, r.geometry.n_faces + 1)
          if ft.type[f - 1] == "plane" and abs(abs(ft.normal[f - 1][2]) - 1) < 1e-9]
    return max(zs, key=lambda f: ft.area[f - 1])


@pytest.mark.parametrize("q", [(1, 1), (-1, 1), (-1, -1), (1, -1)])
def test_corner_radius_with_seam_off_zero(q):
    """A Boolean-cut tube keeps the full tube's parametrisation (as Onshape/most CAD STEP does), so
    three of the four quadrants have u0 = pi/2, pi, 3pi/2. Their full-turn extension lost the corner."""
    sx, sy = q
    tube = (bd.Cylinder(7, 40, align=C) - bd.Cylinder(4, 40, align=C)) & \
        (bd.Pos(sx * 10, sy * 10, 20) * bd.Box(20, 20, 40))
    part = (tube + bd.Pos(-sx * 15, sy * 5.5, 20) * bd.Box(30, 3, 40)
            + bd.Pos(sx * 5.5, -sy * 15, 20) * bd.Box(3, 30, 40)
            + bd.Pos(sx * 5, sy * 5, 40) * bd.Box(40, 40, 3, align=C))
    m = gs.Model("corner", units="mm-t-s")
    m.import_cad(part)
    r = m.midsurface()
    ft = r.geometry.face_table
    cyl = [ft.area[f - 1] for f in range(1, r.geometry.n_faces + 1) if ft.type[f - 1] == "cylinder"]
    assert cyl == [pytest.approx(0.5 * np.pi * 5.5 * 41.5, rel=1e-6)]


def test_extend_full_turn_seam_at_zero():
    tube = bd.Cylinder(7, 40, align=C) - bd.Cylinder(4, 40, align=C)
    m = gs.Model("t", units="mm-t-s")
    g = m.import_cad(tube & (bd.Pos(-10, 10, 20) * bd.Box(20, 20, 40)))
    p = next(p for p in M.find_pairs(g) if p.kind == "cylinder")
    from OCP.BRepTools import BRepTools

    u0, u1, _, _ = BRepTools.UVBounds_s(M._extend(M._faces_of(p.mid)[0], "cylinder", 30.0))
    assert (u0, u1) == (pytest.approx(0.0), pytest.approx(2 * np.pi))


def test_box_lid_corner_radii_all_survive():
    m = gs.Model("lid", units="mm-t-s")
    m.import_cad(_lid(boss=False))
    r = m.midsurface()
    ft = r.geometry.face_table
    cyl = [f for f in range(1, r.geometry.n_faces + 1) if ft.type[f - 1] == "cylinder"]
    h = H_ - 0.5 * T_  # walls from the open bottom up to the top's mid plane
    assert len(cyl) == 4
    for f in cyl:  # each corner: a quarter of R5.5, full height - not a scrap
        assert ft.area[f - 1] == pytest.approx(0.5 * np.pi * (R_OUT - 0.5 * T_) * h, rel=1e-6)
    assert ft.area[_top_face(r) - 1] == pytest.approx(_expected_top_area(0), rel=1e-6)
    assert int((np.diff(r.geometry.adjacency.edge_faces.ptr) == 2).sum()) == 16  # conformal junctions


def test_bosses_excluded_leave_no_hole_around_the_corner():
    m = gs.Model("lid", units="mm-t-s")
    g = m.import_cad(_lid(boss=True))
    pairs = M.find_pairs(g)
    use = [p for p in pairs if np.sqrt(p.area) >= 4 * p.thickness]  # boss walls are chunky
    assert len(use) < len(pairs)
    r = M.extract(g, pairs=use)
    # the top keeps only the Ø6.5 counterbores; before the fix it lost a Ø11 disc at each corner
    ft = r.geometry.face_table
    assert ft.area[_top_face(r) - 1] == pytest.approx(_expected_top_area(4), rel=1e-6)


def test_bosses_paired_do_not_empty_the_whole_trim():
    m = gs.Model("lid", units="mm-t-s")
    m.import_cad(_lid(boss=True))
    r = m.midsurface()  # was: MidsurfaceError("no mid-surface piece survived trimming")
    assert len([f for f in r.thickness.values() if abs(f - T_) < 1e-9]) >= 9


def test_lid_on_a_touching_base_plate():
    lid = _lid(boss=False)
    base = bd.Pos(0, 0, -5) * bd.Box(L_ + 10, W_ + 10, 5, align=C)  # lid stands on it: shared plane
    m = gs.Model("asm", units="mm-t-s")
    m.import_cad(bd.Compound([lid, base]))
    r = m.midsurface()
    ts = sorted(round(t, 6) for t in r.thickness.values())
    assert 5.0 in ts and ts.count(3.0) == 9  # base plate + 4 walls, 4 corners, top
    base_mid = [f for f, t in r.thickness.items() if abs(t - 5) < 1e-9]
    assert r.geometry.face_table.area[base_mid[0] - 1] == pytest.approx((L_ + 10) * (W_ + 10), rel=1e-9)
