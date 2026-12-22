"""P3 post-processing: derived stresses, envelopes, comparison, element validity, body forces,
margins of safety and the review report."""
import shutil

import numpy as np
import pytest

import gusset as gs
from gusset import Field, fem
from gusset.core.mesh.mesh import ElementBlock, Mesh
from gusset.core.mesh.quality import invalid_elements, jacobian_ratio, straighten
from gusset.core.mesh.shape import TET10_NAT
from gusset.post import Check, compare, envelope, margins, stress_measures, write_report

bd = pytest.importorskip("build123d")
SOLVER = ("calculix", None) if shutil.which("ccx") else (("nastran", "mystran") if shutil.which("mystran") else None)
needs_solver = pytest.mark.skipif(SOLVER is None, reason="needs CalculiX or MYSTRAN")


def _stress(ids, rows):
    return Field("s", "node", ids, np.asarray(rows, float), ("xx", "yy", "zz", "xy", "yz", "zx"), quantity="stress")


def test_stress_measures_known_tensors():
    f = _stress([1, 2, 3], [[100, 0, 0, 0, 0, 0],      # uniaxial
                            [0, 0, 0, 50, 0, 0],       # pure shear: principal +-50
                            [-30, -30, -30, 0, 0, 0]])  # hydrostatic
    m = stress_measures(f)
    np.testing.assert_allclose(m["s1"], [100, 50, -30])
    np.testing.assert_allclose(m["s3"], [0, -50, -30])
    np.testing.assert_allclose(m["von_mises"], [100, 50 * np.sqrt(3), 0], atol=1e-12)
    np.testing.assert_allclose(m["tresca"], [100, 100, 0], atol=1e-12)
    assert m["signed_von_mises"][2] == 0 and m["signed_von_mises"][0] > 0


def test_envelope_modes_and_compare():
    a = Field("a", "node", [1, 2, 3], [[1.0], [-5.0], [2.0]])
    b = Field("b", "node", [2, 3, 4], [[3.0], [-1.0], [0.5]])
    e = envelope({"A": a, "B": b}, "value", "max")
    assert e.governing(2) == (3.0, "B") and e.worst() == (2, 3.0, "B")
    assert envelope({"A": a, "B": b}, "value", "min").worst() == (2, -5.0, "A")
    assert envelope({"A": a, "B": b}, "value", "absmax").worst() == (2, -5.0, "A")
    ref = Field("r", "node", [1, 2, 3], [[1.0, 0], [2.0, 0], [4.0, 1]], ("tx", "ty"))
    other = Field("o", "node", [1, 2, 3, 9], [[1.0, 0], [2.1, 0], [4.0, 1], [0, 0]], ("tx", "ty"))
    c = compare(ref, other)
    assert c.n_common == 3 and c.only_in_b == 1
    assert c.rel_max_diff[0] == pytest.approx(0.1 / 4.0)
    xyz_a, xyz_b = np.eye(3), np.eye(3)[[2, 0, 1]] + 1e-9  # same points, other numbering
    c2 = compare(ref, Field("p", "node", [7, 8, 9], ref.values[[2, 0, 1]], ("tx", "ty")),
                 by="position", ref_xyz=xyz_a, other_xyz=xyz_b)
    assert c2.rel_max_diff.max() < 1e-12


def _tet10_mesh(mid_shift=0.0):
    corners = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]], float)
    xyz = np.vstack([corners, [(TET10_NAT[k] @ np.vstack([corners[1] - corners[0], corners[2] - corners[0],
                                                           corners[3] - corners[0]])) for k in range(4, 10)]])
    xyz[9] += mid_shift * np.array([-1, -1, -1]) / np.sqrt(3)  # edge 2-3 mid node pushed inwards
    m = Mesh(np.arange(1, 11), xyz)
    m._append_block(ElementBlock("tet10", [1], np.arange(10)[None], None))
    return m


def test_curved_tet10_validity_and_straighten():
    ok, bad = _tet10_mesh(0.0), _tet10_mesh(0.6)
    assert jacobian_ratio(ok.xyz, ok.blocks[0])[0] == pytest.approx(1.0)
    assert jacobian_ratio(bad.xyz, bad.blocks[0])[0] <= 0  # positive at all nodes? no matter: invalid inside
    assert list(invalid_elements(bad)["tet10"]) == [1]
    assert any("non-positive Jacobian" in s for s in bad.validate())
    assert straighten(bad, [1]) == 6 and not invalid_elements(bad)


def _bar(size=5.0):
    m = gs.Model("bar", units="mm-t-s")
    g = m.import_cad(bd.Box(100, 10, 10, align=(bd.Align.MIN, bd.Align.CENTER, bd.Align.CENTER)))
    st = m.materials.add("steel", E="200 GPa", nu=0.3, rho="8000 kg/m^3", yield_strength="300 MPa",
                         ultimate_strength="450 MPa")
    m.mesh_geometry(size=size, order=2)
    p = fem.Problem(m)
    p.solid_section("bar", st, g.solids)
    end = p.distributing_coupling("end", ref=(100, 0, 0), on=g.face_at((100, 0, 0)))
    p.fix("root", g.face_at((0, 0, 0)), dofs="xyz")
    p.static("pull", loads=[p.force(end, ("10 kN", 0, 0))])
    p.static("pull2", loads=[p.force(end, ("5 kN", 0, 0))])
    return m, p, g


def test_body_force_and_mass_properties():
    from gusset.fem.body import body_force_nodal

    m, p, g = _bar(size=10.0)
    mp = p.mass_properties()
    assert mp["mass"] == pytest.approx(100 * 10 * 10 * 8e-9, rel=1e-12)
    np.testing.assert_allclose(mp["cg"], [50, 0, 0], atol=1e-9)
    f = body_force_nodal(p, (0, 0, -9806.65))
    assert sum(v[2] for v in f.values()) == pytest.approx(-mp["mass"] * 9806.65, rel=1e-12)
    root = m.mesh.nodes_on("face", g.face_at((0, 0, 0))).ids
    part = body_force_nodal(p, (0, 0, -1.0), nodes=root)
    assert set(part) == set(root.tolist())


@needs_solver
def test_margins_exclusion_and_report(tmp_path):
    m, p, g = _bar()
    res = p.run(SOLVER[0], tmp_path / "run", dialect=SOLVER[1])
    ends = g.face_at((0, 0, 0)) | g.face_at((100, 0, 0))
    chk = Check("bar yield", g.solids, "von_mises", "yield_strength", fos=1.25, factors={"KMF": 1.2},
                exclude=ends, exclude_distance="20 mm")
    t = margins(p, res, [chk])
    gov = t.governing()["bar yield"]
    assert gov.step == "pull" and len(t.rows) == 2
    sigma = 10000.0 / 100.0
    assert gov.applied == pytest.approx(sigma, rel=0.01)  # uniform far from the singular ends
    assert gov.mos == pytest.approx(300.0 / (1.5 * gov.applied) - 1.0, rel=1e-12)
    assert 20 <= gov.xyz[0] <= 80 and gov.n_excluded > 0
    # without the exclusion the clamp singularity governs and the margin drops
    raw = margins(p, res, [Check("raw", g.solids, "von_mises", 300.0, fos=1.5)]).governing()["raw"]
    assert raw.applied > 1.2 * sigma and raw.mos < gov.mos
    ult = margins(p, res, [Check("u", g.solids, "von_mises", "ultimate_strength", exclude=ends,
                                 exclude_distance=20.0)]).governing()["u"]
    assert ult.allowable == pytest.approx(450.0)
    with pytest.raises(ValueError, match="every node is excluded"):
        margins(p, res, [Check("x", g.solids, exclude=g.solids)])
    md = t.to_markdown(governing_only=True)
    assert "bar yield" in md and "+" in md and md.count("\n") == 2
    csv = t.to_csv(tmp_path / "mos.csv").read_text().splitlines()
    assert len(csv) == 3 and csv[0].startswith("Check,Load case")
    html = write_report(p, res, t, tmp_path / "r.html", figures=False, author="test").read_text()
    for s in ("Minimum margin of safety", "Equilibrium", "Force error", "Moment error", "Mass", "bar yield",
              "all margins positive", "Traceability", "sha256", "Prepared", "KMF 1.2", "Peak excluded"):
        assert s in html
    neg = margins(p, res, [Check("tight", g.solids, "von_mises", 50.0, exclude=ends, exclude_distance=20.0)])
    assert neg.min_margin < 0
    assert "NEGATIVE MARGINS PRESENT" in write_report(p, res, neg, tmp_path / "n.html", figures=False).read_text()
