"""G3: one script, two solvers. NAFEMS LE1, LE10 and FV52 must pass on CalculiX *and* MYSTRAN.

Targets (NAFEMS, as reproduced in the ANSYS/Altair verification manuals):
LE1  sigma_yy(D) = 92.7 MPa        LE10 sigma_yy(D) = -5.38 MPa
FV52 f4..f10 = 45.897, 109.44, 109.44, 167.89, 193.59, 206.19, 206.19 Hz (modes 1-3 rigid)
FV16 (clamped thin plate, shells) f1..f6 = 0.421, 1.029, 2.582, 3.306, 3.753, 6.555 Hz
FV12 (free thin plate, shells) f7..f12 = 1.622, 2.360, 2.922, 4.233, 4.233, 7.416 Hz (6 rigid modes)
"""
import shutil

import numpy as np
import pytest

import gusset as gs
from gusset import fem
from gusset.testing.refmodels import _quarter_ellipse_ring

bd = pytest.importorskip("build123d")
BACKENDS = [pytest.param("calculix", None, marks=pytest.mark.skipif(shutil.which("ccx") is None, reason="no ccx")),
            pytest.param("nastran", "mystran",
                         marks=pytest.mark.skipif(shutil.which("mystran") is None, reason="no mystran"))]
FV52 = np.array([45.897, 109.44, 109.44, 167.89, 193.59, 206.19, 206.19])
FV16 = np.array([0.421, 1.029, 2.582, 3.306, 3.753, 6.555])
FV12 = np.array([1.622, 2.360, 2.922, 4.233, 4.233, 7.416])


def le1():
    """Elliptic membrane, 100 mm thick solid (plane stress), outer edge 10 MPa tension."""
    face = _quarter_ellipse_ring(2000, 1000, 3250, 2750)
    m = gs.Model("le1", units="mm-t-s")
    g = m.import_cad(bd.extrude(face, 100))
    mat = m.materials.add("steel", E="210 GPa", nu=0.3)
    vD = g.vertex_at((2000, 0, 0))
    m.mesh_geometry(size=100, order=2, local={g.edge_at((2000, 0, 50)): 15})
    p = fem.Problem(m)
    p.solid_section("plate", mat, g.solids)
    p.fix("y0", g.faces.where(type="plane", normal=(0, -1, 0)), "y")
    p.fix("x0", g.faces.where(type="plane", normal=(-1, 0, 0)), "x")
    p.fix("z", vD, "z")
    outer = g.faces.where(type="extrusion").nearest((3250, 0, 50))
    p.static("tension", loads=[p.pressure(outer, "-10 MPa")])

    def evaluate(res):  # mid-thickness value on the edge through D (plane-stress benchmark)
        ids = m.mesh.nodes_on("edge", g.edge_at((2000, 0, 50))).ids
        z = m.mesh.coords(ids)[:, 2]
        s = res["tension"].stress_nodal.at(ids)[:, 1]
        k = np.argsort(z)
        return float(np.interp(50.0, z[k], s[k]))
    return p, evaluate, 92.7, 0.02


def le10():
    face = _quarter_ellipse_ring(2000, 1000, 3250, 2750)
    m = gs.Model("le10", units="mm-t-s")
    m.import_cad(bd.Compound([bd.Pos(0, 0, -300) * bd.extrude(face, 300), bd.extrude(face, 300)]))
    m.glue()
    g = m.geometry
    mat = m.materials.add("steel", E="210 GPa", nu=0.3)
    outer = g.faces.where(type="extrusion").nearest((3250, 0, 150)) | \
        g.faces.where(type="extrusion").nearest((3250, 0, -150))
    vD = g.vertex_at((2000, 0, 300))
    m.mesh_geometry(size=120, order=2, local={vD: 15, g.edge_at((2000, 0, 150)): 30})
    p = fem.Problem(m)
    p.solid_section("plate", mat, g.solids)
    p.fix("y0", g.faces.where(type="plane", normal=(0, -1, 0)), "y")
    p.fix("x0", g.faces.where(type="plane", normal=(-1, 0, 0)), "x")
    p.fix("outer", outer, "xy")
    p.fix("mid", outer.edges().where(z=0), "z")
    p.static("p1", loads=[p.pressure(g.faces.where(type="plane", z=300), "1 MPa")])

    def evaluate(res):
        return float(res["p1"].stress_nodal.at([m.mesh.nodes_on("vertex", vD).one()])[0, 1])
    return p, evaluate, -5.38, 0.02


def fv52():
    """As specified: uz = 0 on the four bottom edges only -> three rigid-body modes.

    The NAFEMS values are thick-plate (Mindlin) results; a converged 3D solid with this support
    sits a few % lower (vendor manuals: ANSYS SOLID187 -3.0 %, Fusion -2.8 % on mode 4). The
    in-plane mode 8 is support-independent and must match closely; see fv52_hss for accuracy."""
    m = gs.Model("fv52", units="mm-t-s")
    g = m.import_cad(bd.Box(10000, 10000, 1000))
    steel = m.materials.add("steel", E="200 GPa", nu=0.3, rho="8000 kg/m^3")
    m.mesh_geometry(size=1000, order=2)
    p = fem.Problem(m)
    p.solid_section("plate", steel, g.solids)
    p.fix("ss", g.edges.where(z=-500).where(type="line"), "z")
    p.modal("modes", n_modes=10)
    return p, lambda res: res["modes"].frequencies, FV52, 0.05


def fv52_hss():
    """Accuracy variant: Navier ("hard") simple support at the mid-plane (uz on the mid-plane
    edges, tangential displacement on the side faces) -> the flexural NAFEMS values exactly."""
    m = gs.Model("fv52h", units="mm-t-s")
    m.import_cad(bd.Compound([bd.Pos(0, 0, -250) * bd.Box(10000, 10000, 500),
                              bd.Pos(0, 0, 250) * bd.Box(10000, 10000, 500)]))
    m.glue()
    g = m.geometry
    steel = m.materials.add("steel", E="200 GPa", nu=0.3, rho="8000 kg/m^3")
    m.mesh_geometry(size=1000, order=2)
    p = fem.Problem(m)
    p.solid_section("plate", steel, g.solids)
    side = g.faces.where(type="plane")
    p.fix("ss", g.edges.where(z=0).where(type="line"), "z")
    p.fix("x", side.where(normal=(1, 0, 0)) | side.where(normal=(-1, 0, 0)), "y")
    p.fix("y", side.where(normal=(0, 1, 0)) | side.where(normal=(0, -1, 0)), "x")
    p.modal("modes", n_modes=6)

    def evaluate(res):
        f = res["modes"].frequencies  # flexural (1,1), (1,2)+(2,1), (2,2)
        return np.array([f[0], f[1], f[2], f[5]])
    return p, evaluate, FV52[[0, 1, 2, 3]], 0.01


def _thin_plate(clamped: bool, order: int, size: float):
    m = gs.Model("fv16" if clamped else "fv12", units="mm-t-s")
    g = m.import_cad(bd.Rectangle(10000, 10000, align=(bd.Align.MIN, bd.Align.MIN)).face())
    steel = m.materials.add("steel", E="200 GPa", nu=0.3, rho="8000 kg/m^3")
    m.mesh_geometry(size=size, order=order, dim=2)
    p = fem.Problem(m)
    p.shell_section("plate", steel, thickness=50, region=g.faces)
    if clamped:
        p.fix("clamp", g.edge_at((0, 5000, 0)), dofs="1235")  # ux = uy = uz = phi_y = 0 along x = 0
    p.modal("modes", n_modes=6 if clamped else 12)
    return p


def fv16(backend="calculix"):
    """Cantilevered thin square plate, shells (MYSTRAN has no CTRIA6: tri3 at half the size)."""
    p = _thin_plate(True, 2 if backend == "calculix" else 1, 500 if backend == "calculix" else 250)
    return p, lambda res: res["modes"].frequencies, FV16, 0.02


def fv12(backend="calculix"):
    """Free thin square plate (free-free: 6 rigid-body modes, then the targets)."""
    p = _thin_plate(False, 2, 1000)
    return p, lambda res: res["modes"].frequencies, FV12, 0.015


@pytest.mark.slow
@pytest.mark.parametrize("backend,dialect", BACKENDS)
@pytest.mark.parametrize("bench", [fv16, fv12], ids=["FV16", "FV12"])
def test_nafems_shells(tmp_path, bench, backend, dialect):
    p, evaluate, target, tol = bench(backend)
    if bench is fv12 and dialect == "mystran":  # refused up front instead of returning wrong modes
        assert any("free-free" in e for e in p.validate(backend, dialect).errors)
        return
    assert not p.validate(backend, dialect).errors
    res = p.run(backend, tmp_path / backend, dialect=dialect)
    got = evaluate(res)
    if bench is fv12:
        assert res.checks["modes"]["rigid_modes"] == 6
        got = got[6:12]
    np.testing.assert_allclose(got, target, rtol=tol)


@pytest.mark.slow
@pytest.mark.parametrize("backend,dialect", BACKENDS)
@pytest.mark.parametrize("bench", [le1, le10, fv52, fv52_hss], ids=["LE1", "LE10", "FV52", "FV52-HSS"])
def test_nafems(tmp_path, bench, backend, dialect):
    p, evaluate, target, tol = bench()
    assert not p.validate(backend, dialect).errors
    got = evaluate(p.run(backend, tmp_path / backend, dialect=dialect))
    if bench is fv52:
        assert np.all(np.abs(got[:3]) < 1.0), got  # three rigid-body modes
        assert got[7] == pytest.approx(target[4], rel=0.005)  # in-plane mode: support-independent
        np.testing.assert_allclose(got[3:10], target, rtol=tol)
    elif bench is fv52_hss:
        np.testing.assert_allclose(got, target, rtol=tol)
    else:
        assert got == pytest.approx(target, rel=tol)
