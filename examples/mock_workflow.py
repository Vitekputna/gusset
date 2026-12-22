"""Mock end-to-end workflow — the target API, kept running as an integration test.

Each stage is tagged with the build phase that makes it real. ``tests/test_mock_workflow.py``
runs every stage whose phase is <= ``gusset.workflow_phase()`` (the phase the library declares
it has reached), so the script can't silently drift from the API.

Run directly:  python examples/mock_workflow.py [--upto P2] [--out DIR]
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import gusset as gs
from gusset.testing import refmodels

PHASES = ["P0", "P1", "P2", "P3", "P4", "P5", "P6", "P7"]


def run(upto: str = "P0", out: Path = Path("mock_out")) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    level = PHASES.index(upto)
    res: dict = {}

    # ---- [P0] import, units, mesh, view, save -------------------------------------
    m = gs.Model("bracket", units="mm-t-s")
    geo = m.import_cad(refmodels.get("bracket").path)
    res["faces"] = geo.n_faces
    if level < 1:
        return _finish(m, res, out, local=None)

    # ---- [P1] selection by query, patches, imprints, history ------------------------
    faces = geo.faces
    bolt_holes = faces.where(type="cylinder", radius=3.3)
    pin_hole = faces.where(type="cylinder", radius=5.0, axis=(1, 0, 0))
    bend = faces.where(type="cylinder", radius=(4.0, 8.0), axis=(0, 1, 0))  # robust to rev B
    base_bottom = geo.face_at((40, 25, 0))
    upright_back = geo.face_at((0, 25, 10))
    assert bolt_holes.similar() == bolt_holes          # identical-surface selection
    skin = base_bottom.grow("tangent")                  # stops at sharp edges
    assert len(skin) == 1
    m.patches.add("bolts", bolt_holes)
    m.patches.add("pin", pin_hole)
    m.patches.add("support", base_bottom)
    m.patches.add("back", upright_back)
    m.patches.add("bend", bend)
    m.patches.add("free", m.patches.unassigned())
    report = m.patches.check()
    assert report.ok, report
    imp = m.imprint_washers(m.patches["bolts"], outer_radius="6 mm")  # splits rim faces
    res["washers"] = len(imp.washers)
    m.patches.add("washers", imp.washers, move=True)  # take the annuli from support/free
    assert m.patches.check().ok, m.patches.check()
    rev = m.replace_geometry(refmodels.get("bracket", rev="B").path)  # CAD revision B
    res["revision_flags"] = {k: v["status"] for k, v in rev.items() if v["status"] != "ok"}
    m.patches.acknowledge()  # after reviewing the flagged patches
    m.patches.add("free", m.patches.unassigned() | m.patches["free"], replace=True)
    res["patches"] = {k: len(v) for k, v in m.patches.items()}
    if level < 2:
        return _finish(m, res, out, local={m.patches["pin"]: "1.5 mm"})

    # ---- [P2] FEM problem -> Nastran --------------------------------------------------
    # Neutral names; Nastran-flavoured aliases (rbe2/rbe3/spc) exist for Femap users.
    from gusset import fem

    geo = m.geometry  # current revision (imprints and the rev-B swap made new ones)
    m.mesh_geometry(size="4 mm", order=2, local={m.patches["pin"]: "1.5 mm"})
    steel = m.materials.add("steel", E="210 GPa", nu=0.3, rho="7850 kg/m^3")  # core: shared w/ CFD
    prob = fem.Problem(m)
    prob.solid_section("bracket", steel, geo.solids)
    pin = prob.distributing_coupling("pin_load", ref=(3.0, 25.0, 30.0), on=m.patches["pin"])  # RBE3
    prob.fix("clamp", m.patches["washers"] | m.patches["bolts"], dofs="xyz")
    prob.static("pull", loads=[prob.force(pin, ("0 N", "0 N", "-1 kN"))])
    prob.modal("modes", n_modes=6)
    issues = prob.validate("nastran")
    assert not issues.errors, issues
    deck = prob.export("nastran", out / "bracket.bdf")
    res["deck"] = [str(d) for d in deck]  # one deck per SPC set (MYSTRAN-compatible split)
    if level < 3:
        return res

    # ---- [P3] same problem on two solvers, compare, margins, review report ------------
    from gusset.post import Check, compare, margins, write_report

    results = prob.run("calculix", workdir=out / "ccx")
    if shutil.which("mystran"):  # the identical Problem on a Nastran-family solver
        other = prob.run("nastran", workdir=out / "mystran", dialect="mystran")
        res["solver_agreement"] = compare(other["pull"].displacement, results["pull"].displacement,
                                          components=("tx", "ty", "tz"), name="mystran vs ccx").worst()
    disp = results["pull"].displacement
    res["max_disp"] = disp.magnitude().max()
    res["f1"] = results["modes"].frequencies[0]
    al_yield = steel.yield_strength or 250.0  # demo value when the material card has none
    table = margins(prob, results, [
        Check("bracket yield", geo.solids, "von_mises", al_yield, fos=1.1, factors={"KMF": 1.1},
              exclude=m.patches["pin"] | m.patches["washers"] | m.patches["bolts"], exclude_distance="3 mm"),
    ])
    res["min_mos"] = table.min_margin
    res["report"] = str(write_report(prob, results, table, out / "bracket_report.html", figures=False))
    if level < 4:
        return res

    # ---- [P4] geometry editing: recognise, defeature, resize; midsurface of a plate part --------
    mb = gs.Model("machined", units="mm-t-s")
    mb.import_cad(refmodels.get("machined_bracket").path)
    res["hole_table"] = mb.features.holes().table("rows")  # drawing-style callouts
    mb.patches.add("bolt_bearing", mb.features.holes(diameter="9 mm").faces)
    blockers = mb.features.mesh_blockers("8 mm")  # target element size 8 mm
    res["blockers"] = {k: len(v) for k, v in blockers.items()}
    prep = mb.make_mesh_ready("8 mm")  # rule-based, one replayable step, report of what went
    res["prep"] = {k: prep.report[k] for k in ("removed", "kept", "refused", "volume_change_pct")}
    mb.fill_holes(mb.features.holes(diameter="6.8 mm"))  # tapping holes: not needed for stiffness
    mb.resize_holes(mb.features.holes(diameter="9 mm"), "9 mm", on_patch="drop")  # drop the counterbores
    res["mesh_ready"] = mb.features.summary(small="1 mm")
    mb.mesh_geometry("8 mm", order=2, merge="auto")
    panel = gs.Model("panel", units="mm-t-s")
    pg = panel.import_cad(refmodels.get("stiffened_panel").path)
    panel.materials.add("al", E="70 GPa", nu=0.33, rho="2700 kg/m^3")
    panel.mesh_geometry("4 mm", order=2)
    sp = fem.Problem(panel)
    sp.solid_section("solid", "al", pg.solids)
    sp.fix("clamp", pg.face_at((-100, 0, 1)), "xyz")
    sp.static("pressure", loads=[sp.pressure(pg.face_at((0, 0, 0)), "0.01 MPa")])
    mid = panel.midsurface()
    shells = sp.to_shells(mid)  # sections, supports, loads (right side!) carried to the shells
    mid.model.mesh_geometry("4 mm", order=2, dim=2)
    res["midsurface"] = {"faces": mid.geometry.n_faces, "thicknesses": sorted(set(mid.thickness.values())),
                         "area": mid.geometry.area(), "mass_ratio": mid.report["mass_ratio"],
                         "shell_problem": shells.conversion}
    if level < 5:
        return res

    # ---- [P5] CFD on the same patch API (sketch: not executed until P5) ------------------
    from gusset import cfd

    n = gs.Model("nozzle", units="SI")
    ng = n.import_cad(refmodels.get("flanged_nozzle").path)
    wall = ng.face_at((0.030, 0, 0.005)).grow("tangent")
    n.patches.add("wall", wall, role="wall")
    # ... fluid domain extraction, inlet/outlet patches, physics stack, OpenFOAM case ...
    flow = cfd.Problem(n, physics=["rhoCentral", "kOmegaSST"])
    flow.bc("inlet", total_pressure="2 MPa", total_temperature="300 K")
    res["case"] = str(flow.export("openfoam", out / "nozzle_case"))

    # ---- [P7] one-way coupling (sketch) ------------------------------------------------
    from gusset import couple

    iface = couple.Interface(source=flow, target=prob, patches=("wall", "wall"))
    pressure = couple.map(iface, "p", method="conservative")
    res["mapped_total_force"] = pressure.total()
    return res


def _finish(m, res: dict, out: Path, local) -> dict:
    """Common tail for the implemented phases: mesh, view, save, reload."""
    mesh = m.mesh_geometry(size="4 mm", order=2, local=local)
    res["mesh"] = mesh.summary()
    gs.viz.show(mesh, color_by="geom_id", screenshot=out / "mesh.png")
    m.save(out / "bracket.gus")
    res["reloaded_patches"] = len(gs.Model.load(out / "bracket.gus").patches)
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--upto", default=getattr(gs, "workflow_phase", lambda: "P0")())
    ap.add_argument("--out", default="mock_out", type=Path)
    a = ap.parse_args()
    print(run(a.upto, a.out))
