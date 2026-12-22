"""Fixes for the fifth P4 final review (7.5 / 6.5 / 6 / 7.5): each test is the reviewer's case."""
import os
import sys
import warnings

import numpy as np
import pytest

import gusset as gs
from gusset.core.geometry import Geometry

bd = pytest.importorskip("build123d")
C = (bd.Align.CENTER, bd.Align.CENTER, bd.Align.MIN)
MOVE = bd.Pos(400, 250, -90) * bd.Rot(15, -25, 70)


def _plate(holes, L=300, W=200, t=6):
    p = bd.Box(L, W, t, align=C)
    return p - bd.Compound([bd.Pos(x, y, 0) * bd.Cylinder(r, 4 * t) for x, y, r in holes]) if holes else p


def _run_script(code, path, *flags):
    ns, argv = {}, sys.argv
    sys.argv = ["prep.py", str(path), *flags]
    try:
        exec(compile(code, "prep.py", "exec"), ns)
    finally:
        sys.argv = argv
    return ns["m"]


def _faces_where(g, test):
    ft = g.face_table
    return [i + 1 for i in range(g.n_faces) if test(ft.type[i], np.asarray(ft.centroid[i]))]


def _step(tmp_path, shape, name):
    f = tmp_path / f"{name}.step"
    bd.export_step(shape, str(f))
    return f


# ---- picks written by position: scripts survive a file whose face order changed -----------------------

def test_a_picked_face_is_scripted_by_position_and_survives_another_face_order(tmp_path):
    m = gs.Model("s")
    m.import_cad(_plate([(100, 0, 4.5)]))
    end = _faces_where(m.geometry, lambda t, c: t == "plane" and abs(c[0] + 150) < 1e-6)
    m.patches.add("fixed_end", m.geometry.select("face", end))  # a GUI pick
    code = m.to_script()
    assert "select_at('face'" in code and "geo.select('face'" not in code
    with bd.BuildPart() as bp:  # the same part built another way: another face order
        with bd.BuildSketch():
            bd.Rectangle(300, 200)
            with bd.Locations((100, 0)):
                bd.Circle(4.5, mode=bd.Mode.SUBTRACT)
        bd.extrude(amount=6)
    ms = _run_script(code, _step(tmp_path, bp.part, "rebuilt"))
    (i,) = ms.patches["fixed_end"].ids
    assert ms.geometry.face_table.centroid[i - 1][0] == pytest.approx(-150)


def _rounded_block(order=0):
    b = bd.Box(100, 60, 20, align=C)
    for x in ((30, -30) if not order else (-30, 30)):
        b = b - bd.Pos(x, 0, 0) * bd.Cylinder(4, 60)
    e = [x for x in b.edges() if x.geom_type == bd.GeomType.LINE and abs(x.tangent_at(0).Z) > 0.9]
    return bd.fillet(e, 3)


@pytest.mark.parametrize("order", [0, 1], ids=["same", "other_build_order"])
def test_a_picked_round_removed_in_a_script_is_the_same_round(tmp_path, order):
    m = gs.Model("p")
    m.import_cad(_rounded_block())
    ids = [int(f) for f in m.features.fillets().nearest((50, 30, 10)).faces.ids]
    m.defeature(m.geometry.select("face", ids))
    ms = _run_script(m.to_script(), _step(tmp_path, _rounded_block(order), "rev"))
    left = sorted(tuple(np.round(f.location[:2]).tolist()) for f in ms.features.fillets())
    assert left == [(-49, -29), (-49, 29), (49, -29)]


# ---- revisions: what is the same face, what is lost ------------------------------------------------------

@pytest.mark.parametrize("t_new", [5.9, 8])
def test_a_picked_bore_on_a_thicker_plate_is_changed_not_lost(t_new):
    H = [(-100, 0, 4.5), (100, 0, 4.5)]
    m = gs.Model("p")
    m.import_cad(_plate(H, t=2))
    bore = [int(f) for f in m.features.holes().nearest((100, 0, 1)).faces.ids]
    m.patches.add("bolt_bore", m.geometry.select("face", bore))  # as a GUI pick gives it
    rep = m.replace_geometry(_plate(H, t=t_new))
    assert rep["bolt_bore"]["status"] == "changed" and len(m.patches["bolt_bore"]) == 1


@pytest.mark.parametrize("what", ["keep", "washers", "local"])
def test_a_picked_hole_that_is_gone_is_skipped_in_keep_washers_and_local_sizes(tmp_path, what):
    H = [(-100, 0, 4.5), (0, 0, 1.0), (100, 0, 4.5), (50, 50, 1.0)]
    m = gs.Model("p")
    m.import_cad(_plate(H))
    pick = m.features.holes().nearest((0, 0, 3))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if what == "keep":
            m.make_mesh_ready("4 mm", keep=pick)
        elif what == "washers":
            m.imprint_washers(pick, "4 mm")
        else:
            m.mesh_geometry("8 mm", local={pick: "0.5 mm"})  # a Feature as a local-size key
    code = m.to_script()
    f = _step(tmp_path, _plate([h for h in H if h[:2] != (0, 0)]), "gone")
    with pytest.warns(gs.RevisionWarning, match="gone"):
        m.replace_geometry(str(f), allow_lost=True)
    with pytest.warns(gs.RevisionWarning, match="gone"):  # (a lost keep= pick stops unless allowed)
        ms = _run_script(code, f, "--allow-lost")
    assert len(ms.features.holes()) == len(m.features.holes())


def test_a_shifted_hole_pattern_is_not_taken_for_a_moved_part(tmp_path):
    H = [(x, y, 3.4) for x in (-120, -60, 0, 60) for y in (-75, 25)]
    m = gs.Model("a")
    m.import_cad(_plate(H))
    end = _faces_where(m.geometry, lambda t, c: t == "plane" and abs(c[0] + 150) < 1e-6)
    m.patches.add("fixed_end", m.geometry.select("face", end))
    m.patches.add("bolt", m.features.holes().nearest((60, 25, 3)).faces)
    code = m.to_script()
    f = _step(tmp_path, _plate([(x + 2, y, r) for x, y, r in H]), "shift")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        rep = m.replace_geometry(str(f))
        ms = _run_script(code, f)
    assert not any("rigid" in i for v in rep.values() for i in v.get("info", []))
    assert rep["fixed_end"]["status"] == "ok" and rep["bolt"]["status"] == "changed"
    assert {n: len(ms.patches[n]) for n in ms.patches} == {"fixed_end": 1, "bolt": 1}


H2 = [(-100, -50, 4.5), (100, -50, 4.5), (-100, 50, 4.5), (100, 50, 4.5), (30, 20, 2.0)]


def _bolted():
    m = gs.Model("b")
    m.import_cad(_plate(H2))
    m.patches.add("bolt", m.features.holes(diameter="9 mm").nearest((100, 50, 3)).faces)
    m.fill_holes(m.features.holes(diameter=(0, 5)))
    return m


@pytest.mark.parametrize("rev", ["thick", "longer"])
def test_a_part_moved_and_changed_is_still_found(tmp_path, rev):
    m = _bolted()
    code = m.to_script()
    new = MOVE * (_plate(H2, t=8) if rev == "thick" else _plate(H2, L=320))
    f = _step(tmp_path, new, rev)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        rep = m.replace_geometry(str(f))
        ms = _run_script(code, f)
    assert rep["bolt"]["status"] in ("ok", "changed") and len(m.features.holes()) == 4
    assert len(ms.patches["bolt"]) == 1 and len(ms.features.holes()) == 4
    c = m.geometry.face_table.centroid[int(m.patches["bolt"].ids[0]) - 1]
    v = (MOVE * bd.Pos(100, 50, 3)).position
    assert np.linalg.norm(np.asarray(c) - [v.X, v.Y, v.Z]) < 5  # the moved corner hole, not another


def test_a_hole_opened_up_past_the_filter_it_was_picked_with_is_still_that_hole(tmp_path):
    m = _bolted()
    code = m.to_script()
    f = _step(tmp_path, _plate([(x, y, 5.5 if r > 4 else r) for x, y, r in H2]), "m10")
    rep = m.replace_geometry(str(f))
    assert rep["bolt"]["status"] == "changed"
    assert any("no longer passes the filter" in n for n in rep["bolt"]["notes"])
    with pytest.warns(gs.RevisionWarning, match="Ø9 -> Ø11"):
        ms = _run_script(code, f)
    assert len(ms.patches["bolt"]) == 1


def _bar(L=100, t=3):
    return _plate([(0, 0, 4.5)], L, 60, t)


@pytest.mark.parametrize("new", [dict(L=400), dict(t=0.7)], ids=["longer", "thinner"])
def test_a_picked_end_face_follows_the_part_getting_longer_or_thinner(tmp_path, new):
    m = gs.Model("e")
    m.import_cad(_bar())
    end = _faces_where(m.geometry, lambda t, c: t == "plane" and abs(c[0] + 50) < 1e-6)
    m.patches.add("end", m.geometry.select("face", end))
    code = m.to_script()
    assert "frame=X, outermost=(-1, 0, 0)" in code
    f = _step(tmp_path, _bar(**new), "rev")
    rep = m.replace_geometry(str(f))
    assert rep["end"]["status"] == "changed"
    x_new = -new.get("L", 100) / 2
    assert m.geometry.face_table.centroid[int(m.patches["end"].ids[0]) - 1][0] == pytest.approx(x_new)
    with pytest.warns(gs.RevisionWarning, match="outermost face"):
        ms = _run_script(code, f)
    assert ms.geometry.face_table.centroid[int(ms.patches["end"].ids[0]) - 1][0] == pytest.approx(x_new)


def test_a_bottom_face_that_is_still_there_does_not_jump_to_a_new_foot(tmp_path):
    m = gs.Model("e")
    m.import_cad(_bar())
    bot = _faces_where(m.geometry, lambda t, c: t == "plane" and abs(c[2]) < 1e-6)
    m.patches.add("bottom", m.geometry.select("face", bot))
    code = m.to_script()
    foot = _bar() + bd.Pos(40, 20, -5) * bd.Box(10, 10, 5, align=C)
    f = _step(tmp_path, foot, "foot")
    ms = _run_script(code, f)
    (i,) = ms.patches["bottom"].ids
    assert ms.geometry.face_table.centroid[i - 1][2] == pytest.approx(0)
    m.replace_geometry(str(f))
    assert [m.geometry.face_table.centroid[int(j) - 1][2] for j in m.patches["bottom"].ids] == [pytest.approx(0)]


def test_no_moved_hint_for_a_thicker_plate():
    m = gs.Model("p")
    m.import_cad(_plate([(0, 0, 4.5)], t=6))
    bb = m.geometry.bounding_box()
    assert m._moved_hint(Geometry(_plate([(0, 0, 4.5)], t=8).wrapped), "x", bb) == ""
    assert "looks moved" in m._moved_hint(Geometry((bd.Pos(50, 0, 0) * _plate([(0, 0, 4.5)])).wrapped), "x", bb)


# ---- recognition: countersinks --------------------------------------------------------------------------

def _csk(d=6.6, D=12.0, ang=90):
    b = bd.Box(80, 60, 10, align=C) - bd.Cylinder(d / 2, 40)
    h = (D - d) / 2 / np.tan(np.radians(ang / 2))
    return b - bd.Pos(0, 0, 10 - h) * bd.Cone(d / 2, D / 2, h, align=C)


def test_countersinks_are_called_out_filtered_and_kept_as_seats():
    m = gs.Model("c")
    m.import_cad(_csk())
    F = m.features
    assert [h.callout for h in F.holes()] == ["Ø6.6 THRU, CSK Ø12 x 90°"]
    assert len(F.holes(countersink=True)) == 1 and len(F.holes(countersink=False)) == 0
    small = gs.Model("c2").import_cad(_csk(D=7.6)).features
    assert [h.callout for h in small.holes()] == ["Ø6.6 THRU, C0.5 entry"] and not small.holes(countersink=True)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m.make_mesh_ready("2 mm")
    assert "cone" in set(m.geometry.face_table.type)  # the seat the screw head bears on stays


# ---- usability: features wherever a selection goes; touching solids ------------------------------------

def test_features_are_accepted_by_patches_sets_and_local_sizes():
    m = gs.Model("p")
    m.import_cad(_plate([(-100, 0, 4.5), (100, 0, 4.5)]))
    h = m.features.holes().nearest((100, 0, 3))
    m.patches.add("bolt", h)
    m.sets["bolt_set"] = h
    m.add_set("both", m.features.holes())
    assert len(m.patches["bolt"]) == len(h.faces.ids) and len(m.sets["bolt_set"]) == len(h.faces.ids)
    assert len(m.sets["both"]) == 2 * len(h.faces.ids)
    mesh = m.mesh_geometry("20 mm", local={h: "1 mm"})
    assert mesh.n_nodes > 0


def test_touching_solids_that_share_no_faces_are_flagged_before_meshing():
    plate = bd.Box(200, 120, 6, align=C)
    block = bd.Pos(0, 0, 6) * bd.Box(40, 30, 20, align=C)
    m = gs.Model("asm")
    m.import_cad(bd.Compound([plate, block]))
    with pytest.warns(UserWarning, match="touch but share no faces"):
        m.mesh_geometry("10 mm")
    m.glue()
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        m.mesh_geometry("10 mm")


# ---- scale: STEP cache, timed-out groups split by blend network ----------------------------------------

def test_a_step_file_is_translated_once_and_read_back_with_the_same_face_order(tmp_path, monkeypatch):
    monkeypatch.setenv("GUSSET_CACHE", str(tmp_path / "cache"))
    monkeypatch.delenv("GUSSET_STEP_CACHE", raising=False)
    f = _step(tmp_path, _rounded_block(), "part")
    g0 = Geometry.from_step(f, cache=False)
    assert not (tmp_path / "cache").exists()
    g1 = Geometry.from_step(f)
    (hit,) = (tmp_path / "cache" / "step").glob("*.brep")
    g2 = Geometry.from_step(f)
    assert g2.name == "part"
    for g in (g1, g2):
        assert np.allclose(g.face_table.centroid, g0.face_table.centroid)
        assert list(g.face_table.type) == list(g0.face_table.type)
    f.write_text(f.read_text().replace("100.", "100.000000001", 1))  # other content: other entry
    Geometry.from_step(f)
    assert len(list((tmp_path / "cache" / "step").glob("*.brep"))) == 2
    monkeypatch.setenv("GUSSET_STEP_CACHE", "0")
    os.remove(hit)
    Geometry.from_step(tmp_path / "part.step")
    assert not hit.exists()


def test_a_timed_out_group_is_split_into_its_blend_networks_first():
    from gusset.core.model import _connected_groups

    b = bd.Box(100, 60, 20, align=C)
    top = [e for e in b.edges() if abs(e.center().Z - 20) < 1e-6]
    b = bd.fillet(top, 2)  # one network round the top
    b = b - bd.Pos(30, 0, 0) * bd.Cylinder(5, 60)
    b = bd.fillet([e for e in b.edges() if e.geom_type == bd.GeomType.CIRCLE and abs(e.center().Z) < 1e-6],
                  1)  # a separate round at the hole's bottom
    m = gs.Model("n")
    m.import_cad(b)
    fl = m.features.fillets()
    grp = [(k, f) for k, f in enumerate(fl)]
    parts = _connected_groups(m.geometry, grp)
    assert len(parts) == 2 and sorted(len(p) for p in parts) == [1, len(fl) - 1]
