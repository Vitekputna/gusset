"""CalculiX backend: neutral problem -> one .inp (all steps), runner, FRD/DAT -> Fields.

Couplings are written as explicit linear MPCs (``*EQUATION``) with the same formulation as
Nastran's RBE2/RBE3, so both backends solve the same constraint equations:

- rigid (RBE2):        u_i = u_ref + theta x (x_i - x_ref)          for the coupled DOFs
- distributing (RBE3): u_ref = sum w_i u_i / W + theta x (x_ref - x_c),
                       theta = S^-1 sum w_i r_i x u_i,  S = sum w_i (|r_i|^2 I - r_i r_i^T)

Solid-element nodes carry no rotations in CalculiX, so every reference point gets an auxiliary
*rotation node* whose translational DOFs 1-3 hold theta (as CalculiX's own *RIGID BODY does);
moments are applied there. Loads use the same consistent nodal forces as the Nastran backend.

Point masses (:func:`mass_plan`): CalculiX cannot assemble an element on a dependent node ("add_sm_st:
coefficient should be 0"), and in an RBE3 the reference is the dependent one. Where a reference carries a mass
the same six equations are solved for DOFs of the spider instead (:func:`_averages`, in stages so that the matrix
stays sparse), and the reference stays free. A MASS element is the same in all directions, so a full inertia tensor
I = V diag(I_k) V^T sits on an extra node q with theta = V diag(sqrt(I_1 / I_k)) q / L: the energy of one mass
I_1 / L^2 on q is that of the tensor on theta, and with L the arm of the coupling q is of the size of a displacement.

CalculiX ties a shell node to the mean of the plate's two faces, so an averaging spider on a shell edge takes its load
in at two lines instead of over the thickness: in the plane of the plate it is softer by about 1.3 q / E (q: load per
length of edge) than on the solid or on MYSTRAN (measured on a 6 mm plate with a unit on one Ø16 hole: turning about
the hole's axis +11 % displacement, -5 % frequency; other directions within 1 %, along the plate 6 %).
Rigid spiders are not affected (their rims are closed, :func:`rim_fans`).
"""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import numpy as np

from ...fem.problem import FEData, Problem, ProblemError

_TYPES = {"tet4": "C3D4", "tet10": "C3D10", "hex8": "C3D8", "hex20": "C3D20", "wedge6": "C3D6",
          "tri3": "S3", "tri6": "S6", "quad4": "S4", "quad8": "S8"}
_PERM = {"wedge6": [0, 2, 1, 3, 5, 4]}


def _g(x) -> str:
    """CalculiX fields are at most 20 characters."""
    s = f"{float(x):.12g}"
    return s if len(s) <= 20 else f"{float(x):.10e}"


SHELL_TYPES = ("tri3", "tri6", "quad4", "quad8")


def _shell_nodes(fe: FEData) -> set[int]:
    out: set[int] = set()
    for t, _e, conn, _s in fe.blocks:
        if t in SHELL_TYPES:
            out.update(int(n) for n in np.unique(conn))
    return out


def _tilted_clamped_shell_nodes(fe: FEData, fix_names, shell_nodes: set[int]) -> set[int]:
    """Shell nodes with a fixed rotation whose shell normal is tilted out of the global z axis and
    the xy plane. CalculiX's reaction output there is wrong in its z component (a plate tilted in 3D:
    reaction Fz 2935 N for 163 N applied; x and y, and the displacements, are right - checked against
    the solid and MYSTRAN). A local ``*TRANSFORM`` on those nodes balances the reactions but moves the
    displacements by 0.5-2 %, so the solution is kept and that component is reported unknown."""
    want = set()
    for fname in fix_names:
        dofs, nids = fe.fixes[fname]
        if any(c in "456" for c in dofs):
            want.update(int(n) for n in nids if int(n) in shell_nodes)
    if not want:
        return set()
    pos = {int(n): i for i, n in enumerate(fe.node_ids)}
    acc: dict[int, list[np.ndarray]] = {n: [] for n in want}
    for t, _e, conn, _s in fe.blocks:
        if t not in SHELL_TYPES:
            continue
        corners = conn[:, :3] if t.startswith("tri") else conn[:, :4]
        for r in np.flatnonzero(np.isin(conn, list(want)).any(axis=1)):
            X = np.array([fe.xyz[pos[int(n)]] for n in corners[r]])
            nrm = np.cross(X[1] - X[0], X[2] - X[0]) if len(X) == 3 else np.cross(X[2] - X[0], X[3] - X[1])
            nrm = nrm / max(np.linalg.norm(nrm), 1e-300)
            for n in conn[r]:
                if int(n) in acc:
                    acc[int(n)].append(nrm)
    out = set()
    for n, ns in acc.items():
        if any(1e-6 < abs(v[2]) < 1 - 1e-6 for v in ns):
            out.add(n)
    return out


def _boundary_lines(fe: FEData, fix_names, rot_of: dict[int, int], shell_nodes: set[int]) -> list[str]:
    """Solid-only nodes have no rotational DOFs (validate warns); shell nodes do (CalculiX knots)."""
    out = []
    for fname in fix_names:
        dofs, nids = fe.fixes[fname]
        for n in (int(x) for x in nids):
            for di in (int(d) for d in dofs):
                if n in rot_of and di > 3:
                    out.append(f"{rot_of[n]},{di - 3},{di - 3},0.")
                elif di <= 3 or n in shell_nodes:
                    out.append(f"{n},{di},{di},0.")
    return out


_TET4_IP = np.array([[0.25, 0.25, 0.25]])
_A, _B = 0.585410196624968, 0.138196601125011
_TET10_IP = np.array([[_B, _B, _B], [_A, _B, _B], [_B, _A, _B], [_B, _B, _A]])


def _element_node_stress(fe: FEData, ip: np.ndarray, name: str, unit: str):
    """Integration-point stresses (rows: elem, ip, xx yy zz xy xz yz) -> unaveraged values at the
    element nodes: linear fit through the 4 points of a C3D10 (exact for its linear stress field),
    constant for a C3D4."""
    from ...core.fields import Field
    from ...core.mesh.shape import TET10_NAT
    from ...post.recover import von_mises

    by_el: dict[int, list] = {}
    for row in ip:
        by_el.setdefault(int(row[0]), []).append(row)
    ids, vals = [], []
    P = np.column_stack([np.ones(4), _TET10_IP])
    Pinv = np.linalg.inv(P)
    nodes_P = np.column_stack([np.ones(10), TET10_NAT])
    for t, eids, conn, _s in fe.blocks:
        if t not in ("tet4", "tet10"):
            continue
        for e, row in zip(eids.tolist(), conn, strict=True):
            pts = by_el.get(e)
            if pts is None:
                continue
            S = np.array(sorted(pts, key=lambda r: r[1]))[:, 2:8][:, [0, 1, 2, 3, 5, 4]]  # -> xx yy zz xy yz zx
            if t == "tet10" and len(S) == 4:
                at_nodes = nodes_P @ (Pinv @ S)
            else:
                at_nodes = np.repeat(S.mean(axis=0, keepdims=True), len(row), axis=0)
            for n, v in zip(row.tolist(), at_nodes, strict=True):
                ids.append((e, n))
                vals.append(v)
    if not ids:
        return None
    v = np.array(vals)
    return Field(name, "element_node", np.array(ids, np.int64), np.column_stack([v, von_mises(v)]),
                 ("xx", "yy", "zz", "xy", "yz", "zx", "von_mises"), quantity="stress", unit=unit,
                 meta={"source": "CalculiX integration points, extrapolated per element"})


FAN_STIFFNESS = 1e3  # Young's modulus of a rim fan relative to the plate it closes


def rim_fans(fe: FEData) -> tuple[dict, list[tuple[int, np.ndarray]], list[tuple[int, list[tuple]]]]:
    """Stiff shell triangles that close the hole rims held by rigid couplings.

    CalculiX ignores rotations of shell nodes in ``*EQUATION`` (and in ``*RIGID BODY``), without a message: a
    spider ties the rim's translations only and the plate hinges round the hole (a two-bolt plate deflects 51 %
    too much). A fan of shell triangles from the rim to its centre, same thickness, offset and orientation as
    the plate and ``FAN_STIFFNESS`` x its modulus, keeps the rim plane: 0.1 % from the solid. Built for every
    closed, flat, free rim whose nodes a coupling with rotations holds; not where the coupling already holds
    whole elements next to it (a washer ring).

    Returns ({coupling eid: [rims closed, rims left open]}, [(node, xyz)] and [(section id, [connectivity])]);
    node numbers are relative (0, 1, ...): the writer puts them after its own."""
    from ...fem import surface

    pos = {int(n): i for i, n in enumerate(fe.node_ids)}
    info, nodes, els = {}, [], {}
    shells = [b for b in fe.blocks if b[0] in SHELL_TYPES]
    if not shells:
        return info, nodes, []
    for eid, _ref, dofs, deps in fe.rigid:
        if not set("123") <= set(dofs) or not set(dofs) & set("456"):
            continue
        D = np.asarray(deps, np.int64)
        edges: dict[frozenset, list] = {}
        for t, _eids, conn, sid in shells:
            nc = 3 if t.startswith("tri") else 4
            hit = np.isin(conn, D)
            for r in np.flatnonzero(hit[:, :nc].sum(axis=1) >= 2):
                full = bool(hit[r].all())
                nrm = None
                for i in range(nc):
                    j = (i + 1) % nc
                    if not (hit[r, i] and hit[r, j]) or (conn.shape[1] > nc and not hit[r, nc + i]):
                        continue
                    if nrm is None:
                        X = fe.xyz[[pos[int(n)] for n in conn[r]]]
                        nrm = surface.normals_at_centre(t, X[None])[0]
                    mid = int(conn[r, nc + i]) if conn.shape[1] > nc else None
                    edges.setdefault(frozenset((int(conn[r, i]), int(conn[r, j]))), []).append(
                        (int(conn[r, i]), int(conn[r, j]), mid, sid, nrm, full))
        rim = [v[0] for v in edges.values() if len(v) == 1]
        after: dict[int, list] = {}
        for e in rim:
            for n in e[:2]:
                after.setdefault(n, []).append(e)
        closed = opened = 0
        left = {id(e): e for e in rim}
        while left:
            loop, todo = [], [next(iter(left.values()))]
            while todo:
                e = todo.pop()
                if left.pop(id(e), None) is None:
                    continue
                loop.append(e)
                todo += [x for n in e[:2] for x in after[n] if id(x) in left]
            if any(e[5] for e in loop):  # whole elements are held here: they carry the rotation
                closed += 1
                continue
            P = np.array([fe.xyz[pos[e[0]]] for e in loop])
            c = P.mean(axis=0)
            n = np.sum([e[4] for e in loop], axis=0)
            n = n / max(np.linalg.norm(n), 1e-300)
            size = float(np.linalg.norm(P - c, axis=1).max())
            flat = np.abs((P - c) @ n).max() <= 1e-3 * size and min(float(np.dot(e[4], n)) for e in loop) > 0.999
            if len(loop) < 3 or not all(len(after[k]) == 2 for e in loop for k in e[:2]) or not flat:
                opened += 1
                continue
            closed += 1
            hub = len(nodes)
            nodes.append((hub, c))
            spoke = {}
            for a, b, mid, sid, _n, _f in loop:
                if mid is None:  # linear rims: linear triangles
                    els.setdefault((sid, "S3"), []).append((b, a, ("new", hub)))
                    continue
                for q in (a, b):
                    if q not in spoke:
                        spoke[q] = len(nodes)
                        nodes.append((spoke[q], 0.5 * (fe.xyz[pos[q]] + c)))
                els.setdefault((sid, "S6"), []).append(
                    (b, a, ("new", hub), mid, ("new", spoke[a]), ("new", spoke[b])))
        info[int(eid)] = [closed, opened]
    return info, nodes, [(k, v) for k, v in els.items()]


def rbe3_kinematics(X: np.ndarray, w: np.ndarray, xref: np.ndarray, rotations: bool = True):
    """RBE3 (Nastran definition): theta_ref = sum A_i u_i, u_ref = sum B_i u_i (3x3 blocks).

    S = sum w_i (|r_i|^2 I - r_i r_i^T) about the weighted centroid; A_i = w_i S^-1 [r_i]x;
    B_i = (w_i / W) I - [x_ref - x_c]x A_i. The force/moment applied at the reference is carried
    to node i as B_i^T F + A_i^T M (virtual work)."""
    W = float(w.sum())
    xc = (w[:, None] * X).sum(axis=0) / W
    R = X - xc
    S = sum(wi * (np.dot(ri, ri) * np.eye(3) - np.outer(ri, ri)) for wi, ri in zip(w, R, strict=True))
    if rotations and np.linalg.matrix_rank(S) < 3:
        raise ProblemError("distributing coupling with rotations needs >= 3 non-collinear nodes")
    Sinv = np.linalg.pinv(S)
    A = [wi * Sinv @ _cross(ri) for wi, ri in zip(w, R, strict=True)]
    dxr = xref - xc
    B = [(wi / W) * np.eye(3) - _cross(dxr) @ Ai for wi, Ai in zip(w, A, strict=True)]
    return A, B


INERTIA_FLOOR = 1e-6  # smallest principal inertia carried, relative to the largest (a slender body has 0)


def _clusters(X: np.ndarray, size: int) -> list[np.ndarray]:
    """Split points into compact groups of at most ``size`` (halved across the longest side)."""
    todo, out = [np.arange(len(X))], []
    while todo:
        k = todo.pop()
        if len(k) <= size:
            out.append(k)
            continue
        k = k[np.argsort(X[k, int(np.argmax(np.ptp(X[k], axis=0)))], kind="stable")]
        todo += [k[len(k) // 2:], k[:len(k) // 2]]
    return out


def _averages(C: np.ndarray, free: np.ndarray, X: np.ndarray, nodes: int = 10, branch: int = 5):
    """Equations for ``r = C u`` that leave ``r`` independent. ``free``: nodes that may follow; ``X``: node positions.

    Solving ``r = C u`` for a few of the ``u`` would couple every node of the spider to every other: a dense block
    of 3 N DOFs in the stiffness (3600 for the bolt faces of one small unit: more than 10 minutes per load step). So
    the average is taken in stages, exactly: a cluster of ``nodes`` nodes has generalised displacements ``s = Q^T u``
    (orthonormal, at most one per row of ``C``), ``branch`` neighbouring clusters again, and so on up to ``r``; no
    equation has more than some 40 terms. Returns ``(equations, number of s)`` or None if too few nodes are free; an
    equation is a list of ``(kind, index, coefficient)``, kind "u", "s" or "r", the first term the dependent one."""
    from scipy.linalg import qr

    m = C.shape[0]
    fr, held = np.flatnonzero(free), np.flatnonzero(~free)
    if 3 * len(fr) < m:
        return None
    # a block: (position, its variables, its columns of r = C u)
    blocks = [(X[i], [("u", int(3 * i + d)) for d in range(3)], C[:, 3 * i:3 * i + 3]) for i in fr]
    groups, ns = [], 0  # (variables, dependent ones, the others, coefficients of the average, of the others, average)
    size = max(nodes, m)
    while True:
        up = []
        for k in _clusters(np.array([bl[0] for bl in blocks]), size):
            var = [v for i in k for v in blocks[i][1]]
            Cg = np.hstack([blocks[i][2] for i in k])
            Q, R, _p = qr(Cg.T, mode="economic", pivoting=True)
            d = np.abs(np.diag(R))
            Q = Q[:, :int((d > 1e-10 * max(d[0], 1e-300)).sum())]
            _q, _r, piv = qr(Q.T, mode="economic", pivoting=True)
            dep, rest = piv[:Q.shape[1]], np.sort(piv[Q.shape[1]:])
            G = np.linalg.inv(Q[dep].T)
            size_ = np.abs(G).max(axis=0)  # an average of 1 moves its nodes by 1: SPOOLES pivots badly otherwise
            own = [("s", ns + j) for j in range(len(dep))]
            ns += len(own)
            groups.append((var, dep, rest, G / size_, G @ Q[rest].T, own))
            up.append((np.mean([blocks[i][0] for i in k], axis=0), own, Cg @ Q / size_))
        blocks, size = up, branch
        if len(blocks) == 1:
            break
    _x, top, Ct = blocks[0]
    if len(top) < m or not np.linalg.cond(Ct) < 1e8:
        return None
    ns -= m  # the last average is r itself, less the part of the nodes that cannot follow
    Ci = np.linalg.inv(Ct)
    hc = [("u", int(3 * i + d)) for i in held for d in range(3)]
    Ch = Ci @ C[:, [k for _u, k in hc]] if hc else np.zeros((m, 0))
    eqs = []
    for var, dep, rest, G, cn, own in groups:
        for i, j in enumerate(dep):
            eq = [(*var[q], v) for q, v in zip(rest, cn[i], strict=True)]
            if own is top:
                eq += [("r", k, -v) for k, v in enumerate(G[i] @ Ci)]
                eq += [(*h, v) for h, v in zip(hc, G[i] @ Ch, strict=True)]
            else:
                eq += [(*s, -v) for s, v in zip(own, G[i], strict=True)]
            tiny = 1e-11 * max([1.0, *(abs(v) for *_, v in eq)])
            eqs.append([(*var[j], 1.0), *(term for term in eq if abs(term[2]) > tiny)])
    return eqs, ns


def mass_plan(fe: FEData) -> dict:
    """How the point masses are written: ``{"inertia": {ref: I}, "turn": {ref: T}, "pivot": [...], "errors": [...]}``.

    ``turn``: the rotations of the point are ``theta = T q`` of an extra node, whose DOFs are principal axes in units
    of displacement (radians next to mm make SPOOLES pivot: 10 times slower); ``inertia`` is the MASS on ``q``, or on
    the rotation node itself where the point has no ``turn`` (rotations fixed in some step).
    ``pivot``: distributing couplings whose reference carries a mass or a spring, in groups that share nodes (two
    units on the same holes are solved together): their equations by :func:`_averages`, solved for DOFs of the
    spider's nodes that are not fixed and not held by a rigid coupling."""
    out: dict = {"inertia": {}, "turn": {}, "pivot": [], "errors": []}
    names = {nid: nm for nm, (nid, _x) in fe.ref_nodes.items()}
    loaded = {int(m[1]) for m in fe.masses} | {int(n) for sp in fe.springs for n in sp[1:3]}
    # rotary inertia, summed per reference point
    tensor: dict[int, np.ndarray] = {}
    for _eid, nid, _mass, inertia in fe.masses:
        if inertia is not None:
            a, b, c, ab, bc, ca = (float(v) for v in inertia)
            tensor[int(nid)] = tensor.get(int(nid), 0.0) + np.array([[a, ab, ca], [ab, b, bc], [ca, bc, c]])
    held: dict[int, list[set]] = {}  # reference -> its fixed rotations, per step
    for st in fe.steps:
        for nid in loaded:
            fx = {int(d) for fn in st["fix_names"] for d in fe.fixes[fn][0] if nid in fe.fixes[fn][1] and int(d) > 3}
            held.setdefault(nid, []).append(fx)
    pos = {int(n): i for i, n in enumerate(fe.node_ids)}
    xref = {int(nid): np.asarray(x, float) for nid, x in fe.ref_nodes.values()}
    arm: dict[int, float] = {}  # typical distance of the coupled nodes from the point
    for cp in [*fe.rigid, *fe.distributing]:
        ref, deps = int(cp[1]), cp[3]
        if len(deps):
            X = np.array([fe.xyz[pos[int(n)]] for n in deps]) - xref[ref]
            arm[ref] = max(arm.get(ref, 0.0), float(np.sqrt((X**2).sum(1).mean())))
    for nid, T in tensor.items():
        ev, V = np.linalg.eigh(T)
        if not ev[-1] > 0:
            continue
        if ev[0] < -1e-6 * ev[-1]:
            out["errors"].append(f"calculix: rotary inertia at {names.get(nid, nid)!r} is no inertia tensor (principal "
                                 f"values {', '.join(f'{v:.4g}' for v in ev)}): check the signs of the products")
            continue
        hs = held.get(nid, [])
        if hs and all(h == {4, 5, 6} for h in hs):
            continue  # the point cannot turn: its rotary inertia does nothing
        if any(hs):
            if ev[-1] - ev[0] <= 1e-9 * ev[-1]:
                out["inertia"][nid] = float(ev[-1])
                continue
            out["errors"].append(f"calculix: rotary inertia at {names.get(nid, nid)!r} is not the same about all axes "
                                 "and some of the point's rotations are fixed (or only in some steps): fix all three "
                                 "everywhere or none, or give one value for all axes")
            continue
        L = arm.get(nid) or float(np.sqrt(ev[-1]))
        out["turn"][nid] = V / (np.sqrt(np.maximum(ev / ev[-1], INERTIA_FLOOR)) * L)
        out["inertia"][nid] = float(ev[-1]) / L**2
    # RBE3s whose reference must stay independent
    todo = [cp for cp in fe.distributing if int(cp[1]) in loaded and len(cp[3])]
    if not todo:
        return out
    from ...fem.checks import action_points

    acts = action_points(fe, "calculix")
    taken = {int(n) for _d, nids in fe.fixes.values() for n in nids} | \
        {int(n) for _e, _r, _d, deps in fe.rigid for n in deps}
    root = list(range(len(todo)))

    def find(i):
        while root[i] != i:
            root[i] = root[root[i]]
            i = root[i]
        return i

    first: dict[int, int] = {}  # node -> first spider that holds it
    for i, cp in enumerate(todo):
        for n in cp[3]:
            root[find(i)] = find(first.setdefault(int(n), i))
    groups: dict[int, list] = {}
    for i, cp in enumerate(todo):
        groups.setdefault(find(i), []).append(cp)
    for cps in groups.values():
        nodes = np.unique(np.concatenate([np.asarray(cp[3], np.int64) for cp in cps]))
        size = max(float(np.ptp(np.array([fe.xyz[pos[int(n)]] for n in nodes]), axis=0).max()), 1e-300)
        C, refs, scale = [], [], []
        for _eid, ref, dofs, deps, w in cps:
            X = np.array([acts.get(int(n), fe.xyz[pos[int(n)]]) for n in deps])
            rows = [int(c) - 1 for c in dofs]
            A, B = rbe3_kinematics(X, np.asarray(w, float), xref[int(ref)], rotations=any(r > 2 for r in rows))
            c = np.zeros((6, 3 * len(nodes)))  # reference = c u
            col = np.searchsorted(nodes, np.asarray(deps, np.int64))
            for j, a_, b_ in zip(col, A, B, strict=True):
                c[:3, 3 * j:3 * j + 3], c[3:, 3 * j:3 * j + 3] = b_, a_
            C.append(c[rows])
            refs += [(int(ref), r) for r in rows]
            scale += [1.0 if r < 3 else size for r in rows]
            if {3, 4, 5} <= set(rows) and not any(held.get(int(ref), [])) and arm.get(int(ref)):
                out["turn"].setdefault(int(ref), np.eye(3) / arm[int(ref)])
        scale = np.array(scale)
        free = np.array([int(n) not in taken for n in nodes])
        X = np.array([acts.get(int(n), fe.xyz[pos[int(n)]]) for n in nodes])
        got = _averages(scale[:, None] * np.vstack(C), free, X)
        if got is None:
            who = ", ".join(repr(names.get(int(cp[1]), cp[1])) for cp in cps)
            if len(cps) > 1 and np.linalg.matrix_rank(scale[:, None] * np.vstack(C), tol=1e-8) < len(refs):
                out["errors"].append(f"calculix: distributing couplings {who} are on the same nodes with the same "
                                     "weights, so their points move as one body and cannot each carry a mass or a "
                                     "spring: put the combined mass and inertia on one of them, or use nastran")
                continue
            out["errors"].append(f"calculix: distributing coupling(s) {who} carry a mass or a spring on {len(nodes)} "
                                 f"nodes, of which {int(free.sum())} are free (not fixed, not in a rigid coupling): "
                                 "too few to follow the reference point(s); couple a larger area or use nastran")
            continue
        out["pivot"].append({"eids": {int(cp[0]) for cp in cps}, "nodes": nodes, "refs": refs, "scale": scale,
                             "eqs": got[0], "helpers": -(-got[1] // 3), "at": X.mean(axis=0)})
    return out


def find_executable(executable: str | None = None) -> str:
    for c in (executable, shutil.which("ccx"), shutil.which("ccx_2.21"), shutil.which("ccx_2.22")):
        if c and (Path(c).exists() or shutil.which(c)):
            return shutil.which(c) or c
    raise FileNotFoundError("CalculiX (ccx) not found: pass executable= or put ccx on PATH")


def _cross(r) -> np.ndarray:
    x, y, z = r
    return np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]], float)


def _write_eq(L: list[str], terms: list[tuple[int, int, float]]) -> None:
    terms = [t for t in terms if abs(t[2]) > 1e-14 or t is terms[0]]
    L.append(str(len(terms)))
    for k in range(0, len(terms), 4):  # at most 4 terms (12 entries) per line
        L.append(",".join(f"{n},{d},{_g(c)}" for n, d, c in terms[k:k + 4]))


def write_inp(fe: FEData, prob: Problem, path: Path, title: str) -> tuple[Path, dict[int, int]]:
    """Write the deck. Returns (path, {reference node -> rotation node})."""
    L = [f"** written by gusset — {title}", "*HEADING", title[:70]]
    raw = fe.raw.get("calculix", {"bulk": [], "case": [], "executive": []})
    L += raw["executive"]
    # shells are expanded to solids by CalculiX: OUTPUT=2D maps results back to the shell nodes
    # (U and RF exact; stresses become mid-surface values, flagged by run())
    shell_nodes = _shell_nodes(fe)
    out2d = ", OUTPUT=2D" if shell_nodes else ""
    tet_ids = [e for t, eids, _c, _s in fe.blocks if t in ("tet4", "tet10") for e in eids.tolist()]
    tet_sets = "ETET" if tet_ids else ""
    all_ids = [int(fe.node_ids.max())] + [nid for nid, _ in fe.ref_nodes.values()]
    rot_of = {nid: max(all_ids) + k + 1 for k, (nid, _) in enumerate(fe.ref_nodes.values())}
    xyz_of = {int(n): x for n, x in zip(fe.node_ids, fe.xyz, strict=True)}
    plan = mass_plan(fe)
    if plan["errors"]:
        raise ProblemError("; ".join(plan["errors"]))
    q_of = {nid: max([*all_ids, *rot_of.values()]) + 1 + k for k, nid in enumerate(plan["turn"])}
    next_node = max([*all_ids, *rot_of.values(), *q_of.values()]) + 1
    for g in plan["pivot"]:  # nodes that carry the cluster averages, 3 per node
        g["first"], next_node = next_node, next_node + g["helpers"]
    carriers = [nid for _e, nid, _m, _i in fe.masses] + [
        q_of.get(nid, rot_of[nid]) for nid in plan["inertia"]]
    twin = {n: next_node + k for k, n in enumerate(dict.fromkeys(carriers))}  # see the zero springs below
    next_node += len(twin)
    L.append("*NODE, NSET=NALL")
    for n, x in zip(fe.node_ids, fe.xyz, strict=True):
        L.append(f"{int(n)},{_g(x[0])},{_g(x[1])},{_g(x[2])}")
    for nid, x in fe.ref_nodes.values():
        xyz_of[nid] = x
        L.append(f"{nid},{_g(x[0])},{_g(x[1])},{_g(x[2])}")
        L.append(f"{rot_of[nid]},{_g(x[0])},{_g(x[1])},{_g(x[2])}")
        if nid in q_of:
            L.append(f"{q_of[nid]},{_g(x[0])},{_g(x[1])},{_g(x[2])}")
    for g in plan["pivot"]:
        L += [f"{g['first'] + k},{_g(g['at'][0])},{_g(g['at'][1])},{_g(g['at'][2])}" for k in range(g["helpers"])]
    at = {n: xyz_of[nid] for nid in rot_of for n in (nid, rot_of[nid], q_of.get(nid)) if n is not None}
    L += [f"{b},{_g(at[n][0] + 1.0)},{_g(at[n][1])},{_g(at[n][2])}" for n, b in twin.items()]
    # elements per section
    for tname, eids, conn, sid in fe.blocks:
        if tname not in _TYPES:
            raise ProblemError(f"CalculiX backend cannot write {tname}")
        c = conn if tname not in _PERM else conn[:, _PERM[tname]]
        L.append(f"*ELEMENT, TYPE={_TYPES[tname]}, ELSET=SEC{sid}")
        for e, row in zip(eids, c, strict=True):
            ids = [str(int(n)) for n in row]
            lines = [ids[k:k + 15] for k in range(0, len(ids), 15)]  # ccx: <= 16 entries per line
            L.append(f"{int(e)}," + ",".join(lines[0]) + ("," if len(lines) > 1 else ""))
            for ln in lines[1:]:
                L.append(",".join(ln))
    if tet_ids:
        L.append("*ELSET, ELSET=ETET")
        L += [",".join(str(e) for e in tet_ids[k:k + 16]) for k in range(0, len(tet_ids), 16)]
    L.append("*ELSET, ELSET=EALL")
    L += [f"SEC{s.id}" for s in fe.sections]
    for m in fe.materials:
        L += [f"*MATERIAL, NAME=M{m.id}", "*ELASTIC", f"{_g(m.E)},{_g(m.nu)}"]
        if m.rho is not None:
            L += ["*DENSITY", _g(m.rho)]
        if m.alpha is not None:
            L += ["*EXPANSION", _g(m.alpha)]
    for s in fe.sections:
        if s.kind == "solid":
            L.append(f"*SOLID SECTION, ELSET=SEC{s.id}, MATERIAL=M{s.material.id}")
        else:
            # CalculiX (as Abaqus): OFFSET is where the nodes (reference surface) lie relative to the
            # material mid-surface, in units of the thickness, along the element normal - the opposite
            # sense of gusset's offset (material mid-plane relative to the nodes, = Nastran ZOFFS)
            off = -float(s.offset or 0.0) / float(s.thickness) if s.offset else 0.0
            L += [f"*SHELL SECTION, ELSET=SEC{s.id}, MATERIAL=M{s.material.id}, OFFSET={_g(off)}",
                  _g(s.thickness)]
    # point masses; rotary inertia on the node of the principal rotations (or on the rotation node)
    next_eid = fe.max_eid + 1
    for k, (_eid, nid, mass, _inertia) in enumerate(fe.masses):
        L += [f"*ELEMENT, TYPE=MASS, ELSET=PM{k}", f"{next_eid},{nid}", f"*MASS, ELSET=PM{k}", _g(mass)]
        next_eid += 1
    for k, (nid, inertia) in enumerate(plan["inertia"].items()):
        L += [f"*ELEMENT, TYPE=MASS, ELSET=PI{k}", f"{next_eid},{q_of.get(nid, rot_of[nid])}", f"*MASS, ELSET=PI{k}",
              _g(inertia)]
        next_eid += 1
    # CalculiX looks up x-y, x-z and y-z of a mass's node in the matrix but reserves them only if some element happens
    # to link them through the equations ("add_sm_ei: coefficient should be 0"): a spring of zero stiffness to a node
    # that moves with it reserves them always
    if twin:
        L.append("*ELEMENT, TYPE=SPRINGA, ELSET=ZTWIN")
        L += [f"{next_eid + k},{n},{b}" for k, (n, b) in enumerate(twin.items())]
        L += ["*SPRING, ELSET=ZTWIN", "", "0."]
        next_eid += len(twin)
    # springs: SPRING2 per direction; rotations between the reference points' rotation nodes
    for j, (_eid0, na, nb, k) in enumerate(fe.springs):
        for d, kd in enumerate(k):
            if kd <= 0:
                continue
            a_, b_, dof = (na, nb, d + 1) if d < 3 else (rot_of[na], rot_of[nb], d - 2)
            kv = _g(kd)
            kv = kv if any(c in kv for c in ".eE") else kv + "."  # CalculiX rejects "50000" here ("card without data")
            L += [f"*ELEMENT, TYPE=SPRING2, ELSET=SP{j}_{d}", f"{next_eid},{a_},{b_}",
                  f"*SPRING, ELSET=SP{j}_{d}", f"{dof},{dof}", kv]
            next_eid += 1
    # hole rims under rigid spiders: closed by stiff fans, which carry the rotation the MPCs cannot
    _info, fan_nodes, fan_els = rim_fans(fe)
    if fan_els:
        n0 = next_node
        sec_of = {s.id: s for s in fe.sections}
        L += ["** rim fans: stiff discs in the holes that rigid couplings hold (gusset)", "*NODE"]
        L += [f"{n0 + k},{_g(x[0])},{_g(x[1])},{_g(x[2])}" for k, x in fan_nodes]
        for j, ((sid, etype), rows) in enumerate(fan_els):
            s = sec_of[sid]
            L.append(f"*ELEMENT, TYPE={etype}, ELSET=FAN{j}")
            for row in rows:
                L.append(f"{next_eid}," + ",".join(str(n0 + n[1] if isinstance(n, tuple) else n) for n in row))
                next_eid += 1
            off = -float(s.offset or 0.0) / float(s.thickness) if s.offset else 0.0
            L += [f"*MATERIAL, NAME=MFAN{j}", "*ELASTIC", f"{_g(FAN_STIFFNESS * s.material.E)},{_g(s.material.nu)}",
                  "*DENSITY", _g(1e-12 * (s.material.rho or 1.0)),
                  f"*SHELL SECTION, ELSET=FAN{j}, MATERIAL=MFAN{j}, OFFSET={_g(off)}", _g(s.thickness)]
    # couplings as MPCs; a spider's arms go to where CalculiX ties the node: an offset shell's mid-plane
    from ...fem.checks import action_points

    xyz_of.update(action_points(fe, "calculix"))
    if fe.rigid or fe.distributing or twin:
        L.append("*EQUATION")
    for n, b in twin.items():
        for d in (1, 2, 3):
            _write_eq(L, [(b, d, 1.0), (n, d, -1.0)])
    for nid, q in q_of.items():
        for j, row in enumerate(plan["turn"][nid]):
            tiny = 1e-12 * np.abs(row).max()
            _write_eq(L, [(rot_of[nid], j + 1, 1.0)] + [(q, k + 1, -v) for k, v in enumerate(row) if abs(v) > tiny])
    for _eid, ref, dofs, deps in fe.rigid:
        xr, rot = np.asarray(xyz_of[ref]), rot_of[ref]
        for n in deps:
            r = np.asarray(xyz_of[int(n)]) - xr
            C = _cross(r)  # (theta x r) = -[r]x theta
            for d in (int(c) for c in dofs if c in "123"):
                k = d - 1
                terms = [(int(n), d, 1.0), (ref, d, -1.0)]
                terms += [(rot, j + 1, C[k, j]) for j in range(3)]  # u_i - u_ref + [r]x theta = 0
                _write_eq(L, terms)

    for g in plan["pivot"]:  # solved for DOFs of the spider: the references carry elements
        def dof(kind, k, c, g=g):
            if kind == "u":
                return int(g["nodes"][k // 3]), k % 3 + 1, c
            if kind == "s":
                return g["first"] + k // 3, k % 3 + 1, c
            ref, r = g["refs"][k]
            return (ref, r + 1, c * g["scale"][k]) if r < 3 else (rot_of[ref], r - 2, c * g["scale"][k])

        for eq in g["eqs"]:
            _write_eq(L, [dof(*term) for term in eq])
    pivoted = {e for g in plan["pivot"] for e in g["eids"]}
    for _eid, ref, dofs, deps, w in fe.distributing:
        if int(_eid) in pivoted:
            continue
        A, B = rbe3_kinematics(np.array([xyz_of[int(n)] for n in deps]), w, np.asarray(xyz_of[ref]),
                               rotations=any(c in "456" for c in dofs))
        rotdofs = [int(c) - 3 for c in dofs if c in "456"]
        rot = rot_of[ref]
        for d in (int(c) for c in dofs if c in "123"):
            k = d - 1
            terms = [(ref, d, -1.0)] + [(int(n), j + 1, Bi[k, j]) for n, Bi in zip(deps, B, strict=True)
                                        for j in range(3)]
            _write_eq(L, terms)
        for k in (r - 1 for r in rotdofs):
            terms = [(rot, k + 1, -1.0)] + [(int(n), j + 1, Ai[k, j]) for n, Ai in zip(deps, A, strict=True)
                                            for j in range(3)]
            _write_eq(L, terms)
    refset = sorted(set(rot_of) | set(rot_of.values()))
    if refset:
        L.append("*NSET, NSET=REFPTS")
        L += [",".join(str(n) for n in refset[k:k + 16]) for k in range(0, len(refset), 16)]
    # constraints: identical in every step -> model level. CalculiX turns rotational constraints of
    # shell nodes into MPCs once; a later "*BOUNDARY, OP=NEW" drops them (clamp becomes a hinge)
    same_fixes = len({tuple(sorted(st["fix_names"])) for st in fe.steps}) <= 1
    if same_fixes and fe.steps:
        L.append("*BOUNDARY")
        L += _boundary_lines(fe, fe.steps[0]["fix_names"], rot_of, shell_nodes)
    L += raw["bulk"]
    # steps
    for st in fe.steps:
        L += ["*STEP", f"** {st['name']}"]
        L.append("*STATIC" if st["kind"] == "static" else "*FREQUENCY")
        if st["kind"] == "modal":
            L.append(f"{int(st['n_modes'])}" + (f",{_g(st['f_min'] or 0)},{_g(st['f_max'])}" if st["f_max"] else ""))
        if not same_fixes:
            L.append("*BOUNDARY, OP=NEW")
            L += _boundary_lines(fe, st["fix_names"], rot_of, shell_nodes)
        if st["kind"] == "static":
            L.append("*CLOAD, OP=NEW")
            for n, v in sorted(st["nodal"].items()):
                for d in range(6):
                    if v[d] != 0:
                        if d < 3:
                            L.append(f"{int(n)},{d + 1},{_g(v[d])}")
                        elif int(n) in rot_of:
                            L.append(f"{rot_of[int(n)]},{d - 2},{_g(v[d])}")
                        elif int(n) in shell_nodes:
                            L.append(f"{int(n)},{d + 1},{_g(v[d])}")
                        else:
                            raise ProblemError("calculix: moments only on reference points and shell nodes")
            L.append("*DLOAD, OP=NEW")
            for g in st["gravity"]:
                a = float(np.linalg.norm(g))
                if a > 0:  # point masses get gravity too; rotary-inertia MASS elements (PI*) must not
                    for es in ["EALL"] + [f"PM{k}" for k in range(len(fe.masses))]:
                        L.append(f"{es},GRAV,{_g(a)},{_g(g[0] / a)},{_g(g[1] / a)},{_g(g[2] / a)}")
            L += [f"*NODE FILE{out2d}", "U, RF", f"*EL FILE{out2d}", "S"]
            if tet_sets:  # integration-point stresses: unaveraged per-element values (material interfaces)
                L += [f"*EL PRINT, ELSET={tet_sets}", "S"]
            if refset:  # reference/rotation nodes are not element nodes: FRD omits them
                L += ["*NODE PRINT, NSET=REFPTS", "U, RF"]
        else:
            L += [f"*NODE FILE{out2d}", "U"]
            if refset:
                L += ["*NODE PRINT, NSET=REFPTS", "U"]
        L += raw["case"]
        L.append("*END STEP")
    path.write_text("\n".join(L) + "\n")
    return path, rot_of


def write_model(prob: Problem, path, dialect: str | None = None) -> list[Path]:
    """The model only (nodes, elements, materials, sections, couplings; no steps)."""
    return export(prob, path, dialect)


def export(prob: Problem, path, dialect: str | None = None) -> list[Path]:
    fe = prob.build()
    path = Path(path).with_suffix(".inp")
    path.parent.mkdir(parents=True, exist_ok=True)
    write_inp(fe, prob, path, prob.model.name)
    return [path]


def run(prob: Problem, workdir, dialect: str | None = None, executable: str | None = None,
        stem: str | None = None, timeout: float | None = None):
    from ...fem.results import Results, stamp_results, zero_nonstructural_rotations
    from .frd import read_results

    exe = find_executable(executable)
    workdir = Path(workdir)
    workdir.mkdir(parents=True, exist_ok=True)
    fe = prob.build()
    deck, rot_of = write_inp(fe, prob, workdir / f"{stem or prob.model.name}.inp", prob.model.name)
    proc = subprocess.run([exe, deck.stem], cwd=workdir, capture_output=True, text=True, timeout=timeout)
    log = proc.stdout + proc.stderr
    frd = deck.with_suffix(".frd")
    errs = [ln.strip() for ln in log.splitlines() if "*ERROR" in ln]
    if errs or not frd.exists() or "Job finished" not in log:
        raise RuntimeError("CalculiX failed: " + ("; ".join(errs[:5]) or log[-500:]) + f" — see {workdir}")
    results = Results()
    fix_nodes = {st["name"]: np.unique(np.concatenate([fe.fixes[f][1] for f in st["fix_names"]] or
                                                      [np.empty(0, np.int64)])) for st in fe.steps}
    steps_fe = {st["name"]: st for st in fe.steps}
    _fi, fan_n, fan_e = rim_fans(fe)
    rims = np.unique([n for _k, rows in fan_e for row in rows for n in row if not isinstance(n, tuple)] or [0])
    from .frd import parse_dat_ip_stress

    ip_tables = parse_dat_ip_stress(deck.with_suffix(".dat"), [st["name"] for st in fe.steps])
    shell_nodes = _shell_nodes(fe)
    solid_nodes = np.unique(np.concatenate([c.ravel() for t, _e, c, _s in fe.blocks if t not in SHELL_TYPES]
                                           or [np.empty(0, np.int64)]))
    for name, res in read_results(frd, deck.with_suffix(".dat"), list(prob.steps.values()), prob.model,
                                  rot_of).items():
        if fan_n or fe.masses or fe.springs:
            # helper nodes are not the user's; the stress at a stiff disc's rim is not the plate's
            own = np.concatenate([fe.node_ids, np.array([n for n, _ in fe.ref_nodes.values()], np.int64)])
            for attr in ("displacement", "spc_force", "stress"):
                f_ = getattr(res, attr)
                if f_ is not None:
                    mine = np.isin(f_.ids, own)
                    if attr == "stress":
                        mine &= ~np.isin(f_.ids, rims)
                    setattr(res, attr, f_.subset(f_.ids[mine]))
            res.modes = [f_.subset(f_.ids[np.isin(f_.ids, own)]) for f_ in res.modes]
        if res.spc_force is not None:
            res.spc_force = _true_reactions(prob, fe, steps_fe[name], res.spc_force, fix_nodes[name])
        zero_nonstructural_rotations(fe, res)
        if shell_nodes:  # OUTPUT=2D gives no shell rotations / moment reactions: unknown, not zero
            sn_arr = np.fromiter(shell_nodes, np.int64)
            for fld in [res.displacement, *res.modes]:
                if fld is not None:
                    v = fld.values.copy()
                    v[np.isin(fld.ids, sn_arr), 3:6] = np.nan
                    fld.values = v
                    fld.meta["note"] = "shell-node rotations not available from CalculiX (NaN)"
            if res.spc_force is not None:  # moment reactions exist (unknown) only where rotations are fixed
                st = steps_fe[name]
                v = res.spc_force.values.copy()
                rows = {int(n): i for i, n in enumerate(res.spc_force.ids)}
                for fname in st["fix_names"]:
                    dofs, nids = fe.fixes[fname]
                    for n in (int(x) for x in nids):
                        if n in shell_nodes and n in rows:
                            for d in (int(c) for c in dofs if c in "456"):
                                v[rows[n], d - 1] = np.nan
                for n in shell_nodes & set(rows):
                    v[rows[n], 3:6] = np.where(np.isnan(v[rows[n], 3:6]), np.nan, 0.0)
                note = "moment reactions at rotation-constrained shell nodes unknown (NaN)"
                tilted = _tilted_clamped_shell_nodes(fe, st["fix_names"], shell_nodes) & set(rows)
                if tilted:
                    for n in tilted:
                        v[rows[n], 2] = np.nan
                    note += (f"; Fz unknown (NaN) at {len(tilted)} rotation-constrained shell node(s) whose "
                             "normal is tilted out of z and the xy plane - CalculiX reports it wrongly there "
                             "(Fx, Fy and the displacements are right); MYSTRAN reports all components")
                res.spc_force.values = v
                res.spc_force.meta["note"] = note
        if res.stress is not None:
            if shell_nodes:
                res.stress.meta["location"] = "shell mid-surface only (CalculiX OUTPUT=2D): no bending stress"
            # CalculiX's own nodal stresses (extrapolated from the integration points, averaged):
            # recovering from FRD displacements (6 significant digits) is noisy on stiff/slender parts
            keep = np.intersect1d(res.stress.ids, solid_nodes)
            if len(keep):
                sn = res.stress.subset(keep)
                sn.name = f"{name}.stress_nodal"
                sn.meta = {**sn.meta, "source": "CalculiX nodal stress (extrapolated, averaged)"}
                res.stress_nodal = sn
            ip = ip_tables.get(name)
            if ip is not None and len(ip):
                res.stress_element_node = _element_node_stress(fe, ip, f"{name}.stress_element_node",
                                                               prob.model.units.unit("stress"))
        results[name] = res
    from ...fem.checks import check_solution, deck_meta

    version = next((ln.split("Version")[-1].split(",")[0].strip() for ln in log.splitlines() if "Version" in ln), "")
    results.meta = deck_meta("CalculiX ccx", version, [deck], workdir, "calculix", None)
    stamp_results(prob, results)
    for res in results.values():
        for fld in res.fields():
            prob.model.add_field(fld)
    check_solution(prob, fe, results, "CalculiX")
    return results


def _true_reactions(prob: Problem, fe: FEData, st: dict, rf, fixed: np.ndarray):
    """True reactions at the constrained nodes from CalculiX's RF (= internal force).

    * at a constrained node: R = RF - f_ext (loads applied directly to constrained nodes - gravity
      share, pressure next to a clamp, a force on the node - are otherwise missing);
    * at a constrained RBE2 reference (no elements, RF = 0): the force/moment its MPCs carry,
      i.e. the sum over the dependent nodes of (RF - f_ext), moved to the reference point.
    """
    from ...fem.body import body_force_nodal

    fixed_set = set(int(n) for n in fixed)
    rigid = [(int(ref), str(dofs), np.asarray(deps, np.int64)) for _e, ref, dofs, deps in fe.rigid
             if int(ref) in fixed_set]
    need = np.unique(np.concatenate([np.asarray(fixed, np.int64)] + [d for *_, d in rigid]))
    ext = {int(n): np.zeros(6) for n in need}
    for n, v in st["nodal"].items():
        if int(n) in ext:
            ext[int(n)] += v
    if st["gravity"]:
        acc = np.sum(np.asarray(st["gravity"], float), axis=0)
        for n, f in body_force_nodal(prob, acc, nodes=need).items():
            if n in ext:
                ext[n][:3] += f
    row = {int(n): i for i, n in enumerate(rf.ids)}
    net = {n: (rf.values[row[n]] if n in row else np.zeros(6)) - e for n, e in ext.items()}
    from ...fem.checks import action_points

    xyz_of = {int(nid): np.asarray(x, float) for nid, x in fe.ref_nodes.values()}
    pos = {int(n): i for i, n in enumerate(fe.node_ids)}
    acts = action_points(fe, "calculix")

    def at(ids_):
        return np.array([acts.get(int(d), fe.xyz[pos[int(d)]]) for d in ids_])

    # RBE3: the load at the reference reaches the spider nodes through the MPCs, not the elements;
    # at a constrained spider node that share never shows up in RF
    for _e, ref, dofs, deps, w in fe.distributing:
        hit = [k for k, d in enumerate(deps) if int(d) in net]
        load = np.asarray(st["nodal"].get(int(ref), st["nodal"].get(ref, np.zeros(6))), float).copy()
        for pm in prob.masses.values():  # gravity on a point mass sitting on the reference
            if st["gravity"] and pm.at.node_id == int(ref):
                load[:3] += pm.mass * np.sum(np.asarray(st["gravity"], float), axis=0)
        if not hit or not np.any(load):
            continue
        A, B = rbe3_kinematics(at(deps), np.asarray(w, float), xyz_of[int(ref)], rotations=False)
        F = np.where([str(k) in dofs for k in (1, 2, 3)], load[:3], 0.0)
        M = np.where([str(k) in dofs for k in (4, 5, 6)], load[3:], 0.0)
        for k in hit:
            net[int(deps[k])][:3] -= B[k].T @ F + A[k].T @ M
    for ref, dofs, deps in rigid:
        F = np.sum([net[int(d)][:3] for d in deps], axis=0)
        r = at(deps) - xyz_of[ref]
        M = np.cross(r, np.array([net[int(d)][:3] for d in deps])).sum(axis=0)
        mask_t = np.array([str(k) in dofs for k in (1, 2, 3)])
        mask_r = np.array([str(k) in dofs for k in (4, 5, 6)])
        net[ref][:3] += np.where(mask_t, F, 0.0)
        net[ref][3:] += np.where(mask_r, M, 0.0)
    from ...core.fields import Field

    ids = np.array(sorted(fixed_set), np.int64)
    return Field(rf.name, "node", ids, np.array([net[int(n)] for n in ids]), rf.components,
                 quantity=rf.quantity, unit=rf.unit, extensive=True, meta=dict(rf.meta))


__all__ = ["export", "find_executable", "run", "write_inp"]
