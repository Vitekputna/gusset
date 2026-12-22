"""Round 18: point masses on CalculiX: on an RBE3, with a full inertia tensor, on springs (bracket evaluation of
2026-12-21: F9). References: the exact 6 x 6 eigenproblem, equilibrium, MYSTRAN, and the same model written with
other dependent nodes."""

import time

import numpy as np
import pytest
from build123d import Box, Circle, Pos, Rectangle, Rotation

import gusset as gs
from gusset import fem
from gusset.backends import calculix as cc

pytestmark = pytest.mark.needs_gmsh
ccx = pytest.mark.needs_solver("ccx")
mystran = pytest.mark.needs_solver("mystran")
M, TENSOR = "0.5 kg", (50e-3, 80e-3, 120e-3, 10e-3, -15e-3, 5e-3)


def model(shape, E="70 GPa"):
    m = gs.Model("m")
    m.import_cad(shape)
    m.materials.add("al", E=E, nu=0.33, rho="2700 kg/m^3")
    return m


def bar(size=5, kind="distributing", inertia=TENSOR, at=(80, 7, 4), mass=True, **kw):
    """A cantilever 100 x 20 x 10 with a unit off its free end."""
    m = model(Box(100, 20, 10))
    m.mesh_geometry(size, order=2)
    f = m.geometry.faces
    p = fem.Problem(m)
    p.solid_section("s", "al", m.geometry.solids)
    p.fix("root", f.where(x=-50))
    make = p.distributing_coupling if kind == "distributing" else p.rigid_coupling
    c = make("unit", at, kw.pop("on", f.where(x=50)), **kw)
    if mass:
        p.point_mass("pm", c, M, inertia)
    return m, p, c


def loads(p, c):
    p.static("s", [p.force(c, (3, 5, 10)), p.moment(c, (100, 200, -50))])
    p.static("g", [p.gravity((1e4, 2e4, -3e4))])
    p.modal("mo", 6)
    return p


def at_ref(p, r, step, name="unit"):
    return r[step].displacement.at([p.build().ref_nodes[name][0]])[0]


def same(p, a, b, name="unit", rtol=1e-5, ftol=1e-6):
    for s in ("s", "g"):
        u, v = at_ref(p, a, s, name), at_ref(p, b, s, name)
        assert np.allclose(u[:3], v[:3], atol=rtol * np.abs(v[:3]).max()), s
        assert np.allclose(u[3:], v[3:], atol=rtol * np.abs(v[3:]).max()), s
        assert max(a.checks[s]["force_error"], a.checks[s]["moment_error"]) < 1e-5
    assert np.allclose(a["mo"].frequencies, b["mo"].frequencies, rtol=ftol)


# ------------------------------------------------------------------- the equations themselves

@pytest.mark.parametrize("n, m, held", [(4, 6, 0), (25, 6, 3), (400, 6, 0), (400, 12, 40), (60, 3, 0)])
def test_the_staged_average_is_the_average(n, m, held):
    """Whatever the nodes that do not follow do, the equations give r = C u; and none of them is long."""
    rng = np.random.default_rng(n + m)
    X, w = rng.uniform(-10, 10, (n, 3)), rng.uniform(0.5, 2, n)
    rows = []
    for k in range(max(1, m // 6)):
        A, B = cc.rbe3_kinematics(X, w if k == 0 else rng.uniform(0.5, 2, n), np.array([5.0 + k, 3, 20]))
        rows += [np.hstack(list(B)), np.hstack(list(A)) * 10]
    Cm = np.vstack(rows)[:m]
    free = np.ones(n, bool)
    free[rng.permutation(n)[:held]] = False
    eqs, ns = cc._averages(Cm, free, X)
    dep = [e[0][:2] for e in eqs]
    var = sorted({t[:2] for e in eqs for t in e} | {("u", k) for k in range(3 * n)} | {("r", k) for k in range(m)})
    assert len(set(dep)) == len(dep) and not any(k == "r" for k, _ in dep)  # the reference never follows
    assert all(free[k // 3] for kind, k in dep if kind == "u")
    assert len([v for v in var if v[0] == "s"]) == ns == len(dep) - m
    col = {v: i for i, v in enumerate(var)}
    K = np.zeros((len(eqs), len(var)))
    for i, e in enumerate(eqs):
        for kind, k, c in e:
            K[i, col[kind, k]] += c
    di = [col[d] for d in dep]
    rest = np.setdiff1d(np.arange(len(var)), di)
    x = np.zeros(len(var))
    x[rest] = rng.normal(size=len(rest))
    x[di] = np.linalg.solve(K[:, di], -K[:, rest] @ x[rest])
    u, r = x[[col["u", k] for k in range(3 * n)]], x[[col["r", k] for k in range(m)]]
    assert np.allclose(Cm @ u, r, atol=1e-8 * np.abs(r).max())
    assert max(len(e) for e in eqs) <= 3 * max(10, m) + m + 3 * held


def test_too_few_nodes_to_follow_is_said():
    m, p, c = bar()
    p.fix("end", m.geometry.faces.where(x=50), "x")
    loads(p, c)
    assert any("too few to follow" in e and "'unit'" in e for e in p.validate("calculix").errors)
    m, p, c = bar()  # two units on the same nodes with the same weights are one body
    p.point_mass("pm2", p.distributing_coupling("other", (60, 0, 30), m.geometry.faces.where(x=50)), M)
    loads(p, c)
    assert any("move as one body" in e and "'other'" in e for e in p.validate("calculix").errors)


# ------------------------------------------------------------------- against theory and MYSTRAN

@ccx
def test_a_unit_on_bushes_has_the_frequencies_of_the_6x6_problem(tmp_path):
    """Mass and full tensor on a spring on an RBE3 on a block that hardly gives."""
    m = model(Box(40, 40, 40), E="70000 GPa")
    m.mesh_geometry(12, order=2)
    f = m.geometry.faces
    p = fem.Problem(m)
    p.solid_section("s", "al", m.geometry.solids)
    p.fix("base", f.where(z=-20))
    a = p.distributing_coupling("seat", (0, 0, 30), f.where(z=20))
    b = p._ref((0, 0, 30), "unit")
    k = np.array([200.0, 300, 100, 5e4, 4e4, 3e4])
    p.spring("bush", a, b, tuple(k))
    inertia = (5.0, 8.0, 12.0, 1.0, -1.5, 0.5)
    p.point_mass("pm", b, M, inertia)
    p.modal("mo", 6)
    A = np.diag([5e-4] * 3 + list(inertia[:3]))
    A[3, 4] = A[4, 3] = inertia[3]
    A[4, 5] = A[5, 4] = inertia[4]
    A[3, 5] = A[5, 3] = inertia[5]
    exact = np.sqrt(np.sort(np.linalg.eigvals(np.linalg.solve(A, np.diag(k))).real)) / 2 / np.pi
    assert np.allclose(p.run("calculix", tmp_path)["mo"].frequencies, exact, rtol=2e-4)


@ccx
@mystran
@pytest.mark.parametrize("kind, inertia", [("distributing", TENSOR), ("distributing", (80e-3,) * 3),
                                           ("distributing", None), ("rigid", TENSOR)])
def test_a_unit_off_the_end_agrees_with_mystran(tmp_path, kind, inertia):
    _m, p, c = bar(kind=kind, inertia=inertia)
    loads(p, c)
    same(p, p.run("calculix", tmp_path / "c"), p.run("nastran", tmp_path / "n", dialect="mystran"))


@ccx
@mystran
@pytest.mark.parametrize("case", ["ground spring", "partly fixed", "shared nodes", "two units on one face"])
def test_combinations_agree_with_mystran(tmp_path, case):
    if case == "partly fixed":  # the spider's face touches the clamp
        m = model(Box(100, 20, 10))
        m.mesh_geometry(5, order=2)
        p = fem.Problem(m)
        p.solid_section("s", "al", m.geometry.solids)
        p.fix("root", m.geometry.faces.where(x=-50))
        c = p.distributing_coupling("unit", (0, 0, 40), m.geometry.faces.where(z=5))
        p.point_mass("pm", c, M, TENSOR)
    else:
        m, p, c = bar()
    f = m.geometry.faces
    if case == "ground spring":
        g = p._ref((80, 7, 4), "ground")
        p.fix("ground", g, "all")
        p.spring("k", c, g, (200, 300, 100, 5e3, 4e3, 3e3))
    if case == "shared nodes":
        p.distributing_coupling("probe", (0, 0, 30), f.where(z=5))
    if case == "two units on one face":
        d = p.distributing_coupling("other", (60, 0, 30), f.where(x=50), weighting="area")
        p.point_mass("pm2", d, "1 kg", (1e-2, 2e-2, 2.5e-2))
    loads(p, c)
    same(p, p.run("calculix", tmp_path / "c"), p.run("nastran", tmp_path / "n", dialect="mystran"))


# ------------------------------------------------------------------- shells; which nodes follow

def sheet(offset=0.0, z=2.0, tilt=(0, 0, 0), inertia=(5.0, 8.0, 12.0, 1.0, -1.5, 0.5), kind="distributing"):
    T = Rotation(*tilt)
    m = model(T * (Pos(0, 0, z) * Rectangle(100, 40) - Pos(40, 0, z) * Circle(8)))
    m.mesh_geometry(4, order=2, dim=2)
    g = m.geometry
    p = fem.Problem(m)
    up = 1.0 if tilt != (0, 0, 0) else float(g.face_table.normal[0][2])
    p.shell_section("s", "al", 6, g.faces, offset=offset * up)
    p.fix("root", g.edges.nearest(tuple((T * Pos(-50, 0, z)).position)), "all")
    make = p.distributing_coupling if kind == "distributing" else p.rigid_coupling
    c = make("unit", tuple((T * Pos(40, 0, 20)).position), g.edges.nearest(tuple((T * Pos(48, 0, z)).position)))
    p.point_mass("pm", c, M, inertia)
    p.modal("mo", 5)
    return p


@ccx
@pytest.mark.parametrize("make", [lambda: sheet(), lambda: sheet(inertia=(8.0,) * 3), lambda: sheet(tilt=(30, 20, 10)),
                                  lambda: (lambda q: (q[1].modal("mo", 5), q[1])[1])(bar())],
                         ids=["tensor", "isotropic", "tilted", "solid"])
def test_any_nodes_may_follow(tmp_path, monkeypatch, make):
    """CalculiX looks up the x-y, x-z and y-z terms of a mass but reserves them only by chance: about one choice of
    dependent nodes in three stopped with "add_sm_ei: coefficient should be 0"."""
    import scipy.linalg

    qr, rng, p = scipy.linalg.qr, np.random.default_rng(1), make()

    def mixed(A, **kw):
        if kw.get("pivoting") and A.shape[0] < A.shape[1]:
            A = A * rng.uniform(0.05, 1, A.shape[1]) ** 2
        return qr(A, **kw)

    f0 = p.run("calculix", tmp_path / "0")["mo"].frequencies
    monkeypatch.setattr(scipy.linalg, "qr", mixed)
    for k in range(6):
        assert np.allclose(p.run("calculix", tmp_path / str(k + 1))["mo"].frequencies, f0, rtol=1e-6)


@ccx
@pytest.mark.parametrize("kind", ["distributing", "rigid"])
def test_a_unit_on_an_offset_sheet_is_the_unit_on_the_sheet_at_its_true_height(tmp_path, kind):
    a, b = sheet(kind=kind), sheet(offset=2.0, z=0.0, kind=kind)
    fa, fb = (p.run("calculix", tmp_path / n)["mo"].frequencies for n, p in (("a", a), ("b", b)))
    assert np.allclose(fa, fb, rtol=2e-3)


@ccx
def test_a_unit_on_a_large_area_does_not_fill_the_matrix(tmp_path):
    """The whole sheet on one point: every node would be coupled to every other (over a minute, against 3 s)."""
    m = model(Pos(0, 0, 0) * Rectangle(100, 40))
    m.mesh_geometry(4, order=2, dim=2)
    p = fem.Problem(m)
    p.shell_section("s", "al", 6, m.geometry.faces)
    p.fix("root", m.geometry.edges.where(x=-50), "all")
    c = p.distributing_coupling("unit", (0, 0, 20), m.geometry.faces)
    p.point_mass("pm", c, M, (5.0, 8.0, 12.0))
    p.modal("mo", 3)
    path, _rot = cc.write_inp(p.build(), p, tmp_path / "x.inp", "x")
    t = path.read_text()
    lines, i, longest = t[t.index("*EQUATION") + 10:].splitlines(), 0, 0
    while not lines[i].startswith("*"):
        k = int(lines[i])
        longest, i = max(longest, k), i + 1 - (-k // 4)
    assert longest < 3 * 10 + 6 + 3 * 45  # (nodes on the fixed edge stay in the last equations)
    t0 = time.time()
    assert p.run("calculix", tmp_path / "r").checks["mo"]["rigid_modes"] == 0
    assert time.time() - t0 < 60


# ------------------------------------------------------------------- what is refused, and the user's view

def test_what_a_mass_cannot_have_on_calculix():
    m, p, c = bar(kind="rigid")
    p.fix("turn", c, "6")
    loads(p, c)
    assert any("not the same about all axes" in e for e in p.validate("calculix").errors)
    m, p, c = bar(kind="rigid", inertia=(80e-3,) * 3)  # one value for all axes: any may be fixed
    p.fix("turn", c, "6")
    loads(p, c)
    assert not p.validate("calculix").errors
    m, p, c = bar(inertia=(1e-2, 2e-2, 3e-2, 5e-2, 0, 0))
    loads(p, c)
    assert any("no inertia tensor" in e for e in p.validate("calculix").errors)


@ccx
def test_no_helper_node_reaches_the_results(tmp_path):
    m, p, c = bar()
    loads(p, c)
    r = p.run("calculix", tmp_path)
    own = set(p.build().node_ids.tolist()) | {n for n, _ in p.build().ref_nodes.values()}
    for f in (r["s"].displacement, r["g"].displacement, *r["mo"].modes):
        assert set(f.ids.tolist()) <= own
    # the reference is the average of the face, as an RBE3 has it
    fe = p.build()
    _e, _ref, _d, deps, w = fe.distributing[0]
    X = np.array([fe.xyz[list(fe.node_ids).index(int(n))] for n in deps])
    A, B = cc.rbe3_kinematics(X, np.asarray(w, float), np.array([80.0, 7, 4]))
    u = r["s"].displacement.at(deps)[:, :3]
    got = np.r_[np.einsum("nij,nj->i", np.asarray(B), u), np.einsum("nij,nj->i", np.asarray(A), u)]
    want = at_ref(p, r, "s")
    assert np.allclose(got[:3], want[:3], atol=1e-5 * np.abs(want[:3]).max())
    assert np.allclose(got[3:], want[3:], atol=1e-4 * np.abs(want[3:]).max())


def test_a_mass_on_a_bush_is_held_only_where_the_bush_is_stiff():
    m, p, c = bar(mass=False)
    b = p._ref((80, 7, 4), "unit2")
    p.spring("k", c, b, (200, 300, 0, 5e3, 4e3, 3e3))
    p.point_mass("pm", b, M)
    p.modal("mo", 3)
    for be in (("calculix",), ("nastran", "mystran")):
        errs = p.validate(*be).errors
        assert any("pm" in e and "z" in e for e in errs), be
    p.springs["k"].k = (200, 300, 100, 5e3, 4e3, 3e3)
    assert not p.validate("calculix").errors


@ccx
def test_boss_masses_on_averaging_spiders_run_on_calculix(tmp_path):
    from gusset.testing import refmodels

    m = gs.Model("lid", units="mm-t-s")
    m.import_cad(refmodels.get("enclosure_lid").path)
    m.materials.add("al", E="70 GPa", nu=0.33, rho="2700 kg/m^3")
    p = fem.Problem(m)
    p.solid_section("s", "al", m.geometry.solids)
    p.fix("rim", m.geometry.faces.where(z=float(np.ravel(m.geometry.bounding_box())[2])), "xyz")
    p.modal("mo", 3)
    mid, f = m.midsurface(), {}
    for kind in ("rigid", "distributing"):
        k = p.to_shells(mid, chunky_masses=kind)
        assert len(k.masses) == 4 and {c.kind for c in k.couplings.values()} == {kind}
        mid.model.mesh_geometry(4, order=2, dim=2)
        f[kind] = k.run("calculix", tmp_path / kind)["mo"].frequencies
    assert np.all(f["distributing"] < f["rigid"]) and np.allclose(f["distributing"], f["rigid"], rtol=0.04)
