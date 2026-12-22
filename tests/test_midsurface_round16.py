"""Midsurface development list (2026-12-10 enclosure report, round 16): self-checks, stepped plates
with offsets, chunky regions, offset-surface pairs, tangent chains, contacts and merged assemblies,
springs and screws, shell-ready holes, pair editing, exports, environment checks."""

import json
import warnings

import numpy as np
import pytest

import gusset as gs
from gusset import fem
from gusset.core import midsurface as M
from gusset.core.select import Selection
from gusset.testing import refmodels as R

bd = pytest.importorskip("build123d")
C = (bd.Align.CENTER, bd.Align.CENTER, bd.Align.MIN)


def _model(name, **kw):
    m = gs.Model(name, units="mm-t-s")
    m.import_cad(R.get(name, **kw).path if kw else R.get(name).path)
    return m


def _mid(name, **kw):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return _model(name).midsurface(**kw)


def _valence(geo):
    ev = np.diff(geo.adjacency.edge_faces.ptr)
    return {int(k): int((ev == k).sum()) for k in np.unique(ev)}


# --------------------------------------------------------------------------------------- self-checks

def test_self_checks_report_the_enclosure_lid_failure_of_round_15(monkeypatch):
    """With the round-15 cylinder extension (seam at u0) and the plain 'over' rejoin, the checks name
    the lost corner radii (and the top plate's false holes); the current code reports nothing."""
    from OCP.BRep import BRep_Tool
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeFace
    from OCP.BRepTools import BRepTools
    from OCP.GeomAdaptor import GeomAdaptor_Surface

    geo = _model("enclosure_lid").geometry
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        good = M.extract(geo)
    assert good.report["checks"] == {"lost_area": [], "false_holes": [], "open_corners": []}

    new_extend = M._extend

    def old_extend(face, kind, delta, keep_sides=frozenset(), frame=None):
        if kind != "cylinder":
            return new_extend(face, kind, delta, keep_sides, frame)
        surf = BRep_Tool.Surface_s(face)
        u0, u1, v0, v1 = BRepTools.UVBounds_s(face)
        du = delta / GeomAdaptor_Surface(surf).Cylinder().Radius()
        uu0, uu1 = u0 - du, u1 + du
        if uu1 - uu0 >= 2 * np.pi:
            uu0, uu1 = u0, u0 + 2 * np.pi
        return BRepBuilderAPI_MakeFace(surf, uu0, uu1, v0 - delta, v1 + delta, 1e-7).Face()

    monkeypatch.setattr(M, "_extend", old_extend)
    monkeypatch.setattr(M, "_rejoin_cut_pieces",
                        lambda cand, over, pairs, tol, units, groups=(): {c for c in range(len(cand)) if over[c]})
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        bad = M.extract(geo, tangent_chains=False)
    checks = bad.report["checks"]
    assert len(checks["lost_area"]) >= 3  # three of the four corner radii
    assert checks["false_holes"]  # the top plate's holes where the corners were
    assert any("lost" in w for w in bad.warnings)


def test_snap_removes_round_off():
    assert M._snap(2.9999999999999942) == 3.0
    assert M._snap(0.30000000000000004) == 0.3
    assert M._snap(2.999543085) == 2.999543085
    assert M._snap(0.0) == 0.0


# -------------------------------------------------------------------------- report, chunky regions

def test_enclosure_report_per_body_and_junctions():
    r = _mid("enclosure")
    assert r.geometry.n_faces == 11
    assert set(r.report["bodies"]) == {1, 2}
    assert r.report["bodies"][1]["mass_ratio"] == pytest.approx(0.979, abs=0.01)  # lid (R3 round)
    assert r.report["bodies"][2]["mass_ratio"] == pytest.approx(0.989, abs=0.01)  # base
    assert r.report["checks"] == {"lost_area": [], "false_holes": [], "open_corners": []}
    assert _valence(r.geometry)[2] == 24
    assert "body 1" in repr(r) and "body 2" in repr(r)


def test_lid_bosses_are_listed_and_given_back_as_masses():
    r = _mid("enclosure_lid")
    chunks = r.report["excluded_chunky"]
    assert len(chunks) == 4
    vols = [c["volume"] for c in chunks]
    assert max(vols) == pytest.approx(min(vols), rel=1e-6)
    assert r.report["mass_ratio_with_chunks"] == pytest.approx(1.0, abs=0.02)
    assert any("chunky region(s) left out" in w for w in r.warnings)
    assert r.excluded and all(p.chunky for p in r.excluded)


def test_washer_on_a_plate_is_not_chunky():
    """A short plate standing on a bigger one (a washer pad) is judged with the plate it sits on."""
    plate = bd.Box(100, 60, 3, align=C) + bd.Pos(0, 0, 3) * bd.Cylinder(5, 1.5, align=C)
    plate = plate - bd.Cylinder(1.6, 10, align=C)
    m = gs.Model("w", units="mm-t-s")
    m.import_cad(plate)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = m.midsurface()
    assert not r.report["excluded_chunky"]


def test_exclude_pairs_and_rerun():
    r = _mid("stepped_plate")
    assert len(r.pairs) == 2
    thick = max(r.pairs, key=lambda p: p.thickness)
    r2 = r.rerun(exclude_pairs=[(thick.a, thick.b)])
    assert r2.geometry.n_faces == 1
    assert r2.model is not None and r2.excluded
    r3 = r2.rerun(exclude_pairs=())
    assert r3.geometry.n_faces == 2


# ------------------------------------------------------------------------- stepped plates, offsets

def test_stepped_plate_offsets_and_reference_choice():
    r = _mid("stepped_plate")
    groups = r.section_groups()
    assert sorted(groups) == [(4.0, 0.0), (6.0, 1.0)]
    assert r.report["mass_ratio"] == pytest.approx(1.0, abs=1e-6)
    r2 = r.rerun(step_reference="largest")
    assert sorted(r2.section_groups()) == [(4.0, 0.0), (6.0, 1.0)]  # the 4 mm part is the larger one too
    r3 = r.rerun(steps="ignore")
    assert not r3.offset and any("stepped thickness" in w for w in r3.warnings)


def test_offset_written_as_zoffs_and_calculix_offset(tmp_path):
    m = _model("stepped_plate")
    st = m.materials.add("st", E="210 GPa", nu=0.3, rho="7850 kg/m^3")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = m.midsurface()
    fem.write_shell_deck(r, tmp_path / "p.bdf", st, size=10, order=1)
    fem.write_shell_deck(r, tmp_path / "p.inp", st, size=10, order=1)
    bdf = (tmp_path / "p.bdf").read_text()
    inp = (tmp_path / "p.inp").read_text().upper()
    zoffs = {ln[56:64].strip() for ln in bdf.splitlines() if ln.startswith(("CQUAD4", "CTRIA3"))}
    assert zoffs <= {"", "1.", "-1."} and zoffs & {"1.", "-1."}  # ZOFFS on the 6 mm part only
    assert "OFFSET=" in inp
    vals = {round(float(x.split(",")[0].split()[0]), 4) for x in inp.split("OFFSET=")[1:]}
    assert vals & {-0.1667, 0.1667}  # -offset / thickness (1 / 6), sign per element orientation
    with pytest.raises(Exception, match="offset"):
        fem.write_shell_deck(r, tmp_path / "p.dat", st, backend="nastran", dialect="mystran")


@pytest.mark.slow
@pytest.mark.needs_solver("ccx")
def test_offset_plate_matches_solid_on_calculix(tmp_path):
    """Stepped cantilever (4 mm / 6 mm flush on one side): the offset shell model is within 2 % of
    the solid in bending and tension; without the offset the axial load bends it (> 10 % off)."""
    MIN = (bd.Align.MIN, bd.Align.CENTER, bd.Align.MIN)
    part = bd.Box(100, 50, 4, align=MIN) + bd.Pos(100, 0, 0) * bd.Box(100, 50, 6, align=MIN)
    m = gs.Model("st", units="mm-t-s")
    g = m.import_cad(part)
    al = m.materials.add("al", E="70 GPa", nu=0.33, rho="2700 kg/m^3")
    root, tip = g.face_at((0, 0, 2)), g.face_at((200, 0, 3))
    m.mesh_geometry(size=3, order=2)
    p = fem.Problem(m)
    p.solid_section("s", al, g.solids)
    c = p.distributing_coupling("tip", ref=(200, 0, 3), on=tip)
    p.fix("root", root, "xyz")
    p.static("Fz", loads=[p.force(c, (0, 0, "-100 N"))])
    p.static("Fx", loads=[p.force(c, ("1000 N", 0, 0))])
    rs = p.run("calculix", tmp_path / "solid")

    mid = m.midsurface()
    assert sorted(mid.section_groups()) == [(4.0, 0.0), (6.0, 1.0)]
    mid.model.mesh_geometry(size=4, order=2, dim=2)
    q = fem.Problem(mid.model)
    for (t, o), faces in mid.section_groups().items():
        q.shell_section(f"t{t:g}_{o:g}", al, thickness=t, region=faces, offset=o)
    c2 = q.distributing_coupling("tip", ref=(200, 0, 3), on=mid.map(tip)[1], dofs="123")
    q.fix("root", mid.map(root)[1], "all")
    q.static("Fz", loads=[q.force(c2, (0, 0, "-100 N"))])
    q.static("Fx", loads=[q.force(c2, ("1000 N", 0, 0))])
    rq = q.run("calculix", tmp_path / "shell")
    assert q.mass_properties()["mass"] == pytest.approx(p.mass_properties()["mass"], rel=1e-6)
    for step, comp in (("Fz", 2), ("Fx", 0)):
        us = rs[step].displacement.at([c.ref.node_id])[0][comp]
        uq = rq[step].displacement.at([c2.ref.node_id])[0][comp]
        assert uq == pytest.approx(us, rel=0.02), step

    q.sections["t6_1"].offset = 0.0
    q._fe_cache = None
    r0 = q.run("calculix", tmp_path / "shell0")
    us = rs["Fx"].displacement.at([c.ref.node_id])[0][0]
    assert abs(r0["Fx"].displacement.at([c2.ref.node_id])[0][0] / us - 1) > 0.1


# ---------------------------------------------------------------- offset-surface pairs, tangency

@pytest.mark.parametrize("draft", [1.0, 2.0])
def test_drafted_box_cones_and_draft(draft):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m = gs.Model("d", units="mm-t-s")
        m.import_cad(R.get("drafted_box", draft_deg=draft).path)
        r = m.midsurface()
    assert r.geometry.n_faces == 9
    assert r.report["mass_ratio"] == pytest.approx(1.0, abs=0.02)
    assert _valence(r.geometry)[2] == 16  # conformal junctions: walls, cones and top
    assert r.report["checks"] == {"lost_area": [], "false_holes": [], "open_corners": []}


def test_torus_elbow_joins_tube_and_flange():
    r = _mid("pipe_elbow")
    assert r.geometry.n_faces == 3
    assert r.report["mass_ratio"] == pytest.approx(1.0, abs=0.01)
    assert _valence(r.geometry).get(2) == 2
    assert r.report["checks"] == {"lost_area": [], "false_holes": [], "open_corners": []}
    assert "torus" in set(r.geometry.face_table.type)


def test_analytic_tube_is_one_mid_cylinder():
    tube = bd.Cylinder(20, 50, align=C) - bd.Cylinder(18, 50, align=C)
    m = gs.Model("t", units="mm-t-s")
    m.import_cad(tube)
    r = m.midsurface()
    ft = r.geometry.face_table
    assert r.geometry.n_faces == 1 and ft.type[0] == "cylinder"
    assert ft.radius[0] == pytest.approx(19.0)


# ------------------------------------------------------------------------------ contacts / merge

def test_contacts_and_merged_assembly_is_conformal():
    geo = _model("enclosure").geometry
    cs = M.find_contacts(geo)
    assert cs and all(set(c["bodies"]) == {1, 2} for c in cs)
    r = _mid("enclosure", connect="merge")
    assert r.report["checks"] == {"lost_area": [], "false_holes": [], "open_corners": []}
    v = _valence(r.geometry)
    assert v.get(2, 0) > 24  # the lid's walls now end on the base plate
    r.model.mesh_geometry(size=4, order=1, dim=2)
    mesh = r.model.mesh
    # one connected shell: element edges joined through shared nodes reach every element
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    rows = [np.asarray(b.conn) for b in mesh.blocks if b.dim == 2]
    el = np.vstack([np.pad(c, ((0, 0), (0, 4 - c.shape[1])), mode="edge") for c in rows])
    i = np.repeat(np.arange(len(el)), el.shape[1])
    a = coo_matrix((np.ones(i.size), (i, el.ravel())), shape=(len(el), int(el.max()) + 1)).tocsr()
    assert connected_components(a @ a.T, directed=False)[0] == 1


# ------------------------------------------------------------------------------ springs and screws

def _lap():
    a = bd.Box(60, 40, 3, align=C) - bd.Cylinder(3, 3, align=C)
    b = bd.Pos(0, 0, 3) * (bd.Box(60, 40, 3, align=C) - bd.Cylinder(3, 3, align=C))
    m = gs.Model("lap", units="mm-t-s")
    g = m.import_cad(bd.Compound([bd.Pos(-30, 0, 0) * a, bd.Pos(30, 0, 0) * bd.Pos(-60, 0, 0) * b]))
    st = m.materials.add("st", E="210 GPa", nu=0.3, rho="7850 kg/m^3")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        mid = m.midsurface()
    ft = g.face_table
    bores = [f for f in range(1, g.n_faces + 1) if ft.type[f - 1] == "cylinder"]
    ha = mid.map(Selection(g, "face", [f for f in bores if ft.centroid[f - 1][2] < 3], None)).edges
    hb = mid.map(Selection(g, "face", [f for f in bores if ft.centroid[f - 1][2] > 3], None)).edges
    return m, mid, st, ha, hb


def test_spring_must_be_zero_length():
    m, mid, st, ha, hb = _lap()
    mid.model.mesh_geometry(size=6, order=1, dim=2)
    q = fem.Problem(mid.model)
    with pytest.raises(fem.ProblemError, match="zero-length|same location"):
        q.spring("k", (0, 0, 0), (1, 0, 0), (1e3, 1e3, 1e3))


@pytest.mark.needs_solver("ccx")
def test_screw_spring_gives_f_over_k_on_calculix(tmp_path):
    m, mid, st, ha, hb = _lap()
    mm = mid.model
    mm.mesh_geometry(size=4, order=1, dim=2)
    q = fem.Problem(mm)
    for t, faces in mid.thickness_groups().items():
        q.shell_section(f"t{t:g}", st, thickness=t, region=faces)
    k = 5e4
    sc = q.screw("bolt", ha, hb, stiffness=k, rotational=1e9)
    q.fix("A", q.couplings["bolt_a"], "all")
    q.static("F", loads=[q.force(q.couplings["bolt_b"], (100.0, 0, 0))])
    res = q.run("calculix", tmp_path)
    u = res["F"].displacement.at([sc["refs"][1].node_id])[0]
    assert u[0] == pytest.approx(100.0 / k, rel=1e-3)


# ------------------------------------------------------------------------------ shell-ready holes

def test_fill_seats_and_imprint_washers():
    m = _model("enclosure_lid")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m.fill_seats()
        r = m.midsurface()
    assert "keep_seats=False" in m.to_script()
    g = m.geometry
    ft = g.face_table
    bores = Selection(g, "face", [f for f in range(1, g.n_faces + 1)
                                  if ft.type[f - 1] == "cylinder" and abs(ft.radius[f - 1] - 1.6) < 1e-6], None)
    holes = r.map(bores)
    assert len(holes.edges) == 4
    w = r.imprint_washers(holes, 5.0)
    areas = [r.geometry.face_table.area[f - 1] for f in w.ids]
    assert len(areas) == 4
    assert areas == pytest.approx([np.pi * (25 - 1.6 ** 2)] * 4, rel=1e-6)
    assert "washers" in r.model.patches


# ------------------------------------------------------------------------------ show and exports

def test_write_step_names_and_sidecar(tmp_path):
    r = _mid("stepped_plate")
    paths = r.write_step(tmp_path / "mid.step")
    text = paths[0].read_text(errors="ignore")
    assert "t=4" in text and "t=6 off=1" in text
    rows = json.loads(paths[2].read_text())["faces"]
    assert sorted((row["thickness"], row["offset"]) for row in rows) == [(4.0, 0.0), (6.0, 1.0)]
    back = gs.Model("b", units="mm-t-s").import_cad(paths[0])
    assert back.n_faces == 2


def test_show_dropped_pieces_offscreen(tmp_path):
    pytest.importorskip("pyvista")
    r = _mid("enclosure_lid")
    png = tmp_path / "mid.png"
    try:
        r.show(dropped=True, unpaired=True, screenshot=png)
    except Exception as exc:  # no offscreen rendering here
        pytest.skip(f"no offscreen rendering: {exc}")
    assert png.exists() and png.stat().st_size > 1000


# --------------------------------------------------------------------------------- environment

def test_environment_info_and_two_ocp_builds(monkeypatch):
    from gusset import environment as E

    info = E.info()
    assert info["occt"] and "occt_tested" in info
    monkeypatch.setattr(E, "ocp_builds", lambda: {"cadquery-ocp": "7.8.1", "cadquery-ocp-novtk": "8.0.1"})
    probs = E.problems()
    assert any("two OCP builds" in p for p in probs)
    with pytest.raises(RuntimeError, match="two OCP builds"):
        E.check(strict=True)


def test_missing_library_hint():
    from gusset.environment import missing_library_hint

    h = missing_library_hint("OSError: libGLU.so.1: cannot open shared object file: No such file or directory")
    assert "libglu1-mesa" in h and "apt-get" in h
    assert missing_library_hint("some other error") is None


def test_gmsh_import_error_becomes_engine_error(monkeypatch):
    import builtins

    eng = pytest.importorskip("gusset_gmsh.engine")
    real = builtins.__import__

    def fake(name, *a, **kw):
        if name == "gmsh":
            raise OSError("libXft.so.2: cannot open shared object file: No such file or directory")
        return real(name, *a, **kw)

    monkeypatch.delitem(__import__("sys").modules, "gmsh", raising=False)
    monkeypatch.setattr(builtins, "__import__", fake)
    with pytest.raises(eng.EngineError, match="libxft2"):
        eng._import_gmsh()
