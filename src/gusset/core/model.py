"""``Model``: the neutral, solver-agnostic container everything hangs off."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from . import ops as _ops
from .cs import CoordinateSystem, CSRegistry
from .features import RevisionLog, RevisionLost, RevisionWarning, fmt_pt, revision_warn  # noqa: F401
from .fields import Field
from .geometry.shape import Geometry
from .history import HistoryMap, Operation, OpHistory
from .materials import MaterialRegistry
from .mesh.engine import LocalSize, MeshSpec, get_engine
from .mesh.mesh import Mesh
from .patches import PatchRegistry
from .select import Frame as _Frame
from .select import ReplayContext, Selection, replay
from .sets import GEOMETRY_KINDS, EntitySet
from .units import UnitSystem, get_system, ureg

API_VERSION = "0.1"


class RevisionReport(dict):
    """What :meth:`Model.replace_geometry` returns: ``{name: {"status", "notes", "info"}}`` plus
    ``transform`` - the 4x4 matrix that takes old coordinates into the new part's (None: not moved)."""

    transform: np.ndarray | None = None


class RevisionError(RuntimeError):
    pass


def _kabsch(A: np.ndarray, B: np.ndarray):
    """Rotation R and shift t with R a + t ~ b for paired rows (least squares, proper rotation)."""
    ca, cb = A.mean(axis=0), B.mean(axis=0)
    U, _s, Vt = np.linalg.svd((A - ca).T @ (B - cb))
    D = np.diag([1.0, 1.0, np.sign(np.linalg.det(Vt.T @ U.T)) or 1.0])
    R = Vt.T @ D @ U.T
    return R, cb - R @ ca


def _touching_unglued(g: Geometry, gap: float = 0.0) -> list[tuple[int, int, float]]:
    """Pairs of solids that touch (or are closer than ``gap``: a CAD gap far below the mesh size)
    without a shared face, with their distance: meshed apart, silently disconnected - unless glued."""
    if g.n_solids < 2 or g.n_solids > 200:
        return []
    from OCP.BRepExtrema import BRepExtrema_DistShapeShape

    from .select import _solid_bbox

    a = g.adjacency
    shared = set()
    for f in range(1, g.n_faces + 1):
        ss = sorted(int(x) for x in a.face_solids.row(f).tolist())
        if len(ss) == 2:
            shared.add((ss[0], ss[1]))
    tol = max(1e-6 * max(g.size, 1e-12) + 1e-9, float(gap))
    bb = np.array([_solid_bbox(g, i) for i in range(1, g.n_solids + 1)])
    out = []
    for i in range(g.n_solids):
        for j in range(i + 1, g.n_solids):
            if (i + 1, j + 1) in shared:
                continue
            if np.any(bb[i, :3] > bb[j, 3:] + tol) or np.any(bb[j, :3] > bb[i, 3:] + tol):
                continue
            d = BRepExtrema_DistShapeShape(g.shape_of("solid", i + 1), g.shape_of("solid", j + 1))
            if d.IsDone() and d.Value() <= tol:
                dist = float(d.Value())
                if dist <= 1e-6 * max(g.size, 1e-12) + 1e-9:  # touching - or overlapping?
                    v = _common_volume(g.shape_of("solid", i + 1), g.shape_of("solid", j + 1))
                    if v > 1e-9 * max(g.size, 1e-12) ** 3:
                        dist = -v  # (negative: they overlap by this volume)
                out.append((i + 1, j + 1, dist))
    return out


def _common_volume(a, b) -> float:
    from OCP.BRepAlgoAPI import BRepAlgoAPI_Common
    from OCP.BRepGProp import BRepGProp
    from OCP.GProp import GProp_GProps

    c = BRepAlgoAPI_Common(a, b)
    if not c.IsDone():
        return 0.0
    gp = GProp_GProps()
    BRepGProp.VolumeProperties_s(c.Shape(), gp)
    return max(float(gp.Mass()), 0.0)


def _fingerprint(g: Geometry, n_max: int = 1024) -> dict:
    """What a rigid-move check needs of a part: centre of mass, inertia matrix, size and (a spread
    subsample of) its vertices."""
    c, I = g.inertia_frame()
    P = np.asarray(g.vertex_xyz, float)
    complete = len(P) <= n_max
    if not complete:  # the distinctive vertices first (rare distances to the centre: an odd hole), then spread
        d = np.round(np.linalg.norm(P - c, axis=1) / max(1e-6 * g.size, 1e-12)).astype(np.int64)
        _u, inv, cnt = np.unique(d, return_inverse=True, return_counts=True)
        rare = np.argsort(cnt[inv], kind="stable")[: n_max // 2]
        rest = np.setdiff1d(np.arange(len(P)), rare)
        spread = rest[np.linspace(0, len(rest) - 1, n_max - len(rare)).round().astype(int)] if len(rest) else rest
        P = P[np.unique(np.concatenate([rare, spread]))]
    def r(x):
        return float(f"{float(x):.10g}")

    V = np.asarray(g.vertex_xyz, float)
    hull = np.zeros((0, 3))
    try:  # the outer corners: a part that kept them did not move, whatever happened inside
        from scipy.spatial import ConvexHull

        hull = V[np.unique(ConvexHull(V).vertices)][:256] if len(V) >= 4 else V
    except Exception:  # noqa: BLE001 - flat or degenerate: no hull
        pass
    ft = g.face_table
    keep = np.flatnonzero(np.isin(ft.type, ("plane", "cylinder")))
    keep = keep[np.argsort(-ft.area[keep], kind="stable")][:400]
    faces = []
    for i in keep:  # supports: plane (point, normal) / cylinder (axis point, axis, radius)
        if ft.type[i] == "plane":
            faces.append([0, r(ft.area[i]), *map(r, ft.point[i]), *map(r, ft.axis_dir[i]), 0.0])
        else:
            faces.append([1, r(ft.area[i]), *map(r, ft.axis_origin[i]), *map(r, ft.axis_dir[i]), r(ft.radius[i])])
    return {"centre": [r(x) for x in c], "inertia": [[r(x) for x in row] for row in I], "size": r(g.size),
            "unit": g.length_unit, "vertices": [[r(x) for x in q] for q in P], "complete": complete,
            "hull": [[r(x) for x in q] for q in hull], "faces": faces}


def _support_count(ref_faces, n: Geometry, R, t, tol: float) -> float:
    """Share of the recorded planes and cylinders that lie on a plane / cylinder of ``n`` after the
    move (R, t): a part moved and thickened keeps most supports where its vertices moved. Holes and
    other cylinders count twice: they are what a drawing dimensions from (a part made shorter keeps
    its holes where they were, not its end faces)."""
    if not ref_faces:
        return 0.0
    F = np.asarray(ref_faces, float)
    ft = n.face_table
    pl = np.flatnonzero(ft.type == "plane")
    cy = np.flatnonzero(ft.type == "cylinder")
    hit, total = 0.0, 0.0
    for row in F:
        w = 2.0 if row[0] == 1 else 1.0
        total += w
        p = R @ row[2:5] + t
        d = R @ row[5:8]
        if row[0] == 0:
            ok = (np.abs(ft.axis_dir[pl] @ d) > 1 - 1e-6) & (np.abs((ft.point[pl] - p) @ d) <= tol)
        else:
            dd = ft.axis_dir[cy]
            par = np.abs(dd @ d) > 1 - 1e-6
            v = ft.axis_origin[cy] - p
            off = np.linalg.norm(v - np.outer(v @ d, d), axis=1)
            on_axis = par & (off <= tol)
            ok = on_axis & (np.abs(ft.radius[cy] - row[8]) <= tol)
            if not np.any(ok) and np.any(on_axis):  # the same axis, another bore: a hole re-drilled in place
                hit += 0.75 * w
                continue
        hit += w * bool(np.any(ok))
    return hit / total


def _triplet_guesses(P0, c0, P1, c1, tol: float, cap: int = 300) -> list[tuple[np.ndarray, np.ndarray]]:
    """Rotations from matching three distinctive vertices (rare distances to the centre of mass, a
    wide triangle) to new vertices at the same distances whose mutual distances agree - for parts whose
    principal axes are not unique (square plates, round flanges)."""
    d0 = np.linalg.norm(P0 - c0, axis=1)
    d1 = np.linalg.norm(P1 - c1, axis=1)
    s0 = np.sort(d0)
    w = 10 * tol
    rare = np.searchsorted(s0, d0 + w, "right") - np.searchsorted(s0, d0 - w, "left")
    order = [int(i) for i in np.lexsort((-d0, rare)) if d0[i] > 1e3 * tol]
    if len(order) < 3:
        return []
    a = order[0]
    b = max(order[1:40], key=lambda i: float(np.linalg.norm(P0[i] - P0[a])))
    c = max((i for i in order[1:80] if i != b), default=None,
            key=lambda i: float(np.linalg.norm(np.cross(P0[b] - P0[a], P0[i] - P0[a]))))
    if c is None or np.linalg.norm(np.cross(P0[b] - P0[a], P0[c] - P0[a])) <= 1e3 * tol * np.linalg.norm(P0[b] - P0[a]):
        return []
    M = [np.flatnonzero(np.abs(d1 - d0[i]) <= w) for i in (a, b, c)]
    dab, dac, dbc = (float(np.linalg.norm(P0[x] - P0[y])) for x, y in ((a, b), (a, c), (b, c)))
    out = []
    for ja in M[0][:cap]:
        for jb in M[1][:cap]:
            if abs(np.linalg.norm(P1[jb] - P1[ja]) - dab) > w:
                continue
            for jc in M[2][:cap]:
                if abs(np.linalg.norm(P1[jc] - P1[ja]) - dac) > w or abs(np.linalg.norm(P1[jc] - P1[jb]) - dbc) > w:
                    continue
                out.append(_kabsch(np.array([c0, P0[a], P0[b], P0[c]]), np.array([c1, P1[ja], P1[jb], P1[jc]])))
                if len(out) >= 24:
                    return out
    return out


def _axis_pair_guesses(ref_faces, n: Geometry, tol: float, pairs: int = 12, cap: int = 40,
                       rratio: float | None = None) -> list[tuple]:
    """Placements from two cylinders on crossing axes (a hole in the base and one in the flange): the
    axes fix the rotation, their closest points the translation - exact even when the part also got
    longer or thicker, which moves its vertices and its centre of mass."""
    if not ref_faces:
        return []
    F = np.asarray(ref_faces, float)
    C0 = F[F[:, 0] == 1]
    if len(C0) < 2:
        return []
    ft = n.face_table
    cy = np.flatnonzero(ft.type == "cylinder")
    if len(cy) < 2:
        return []
    P1, D1, R1 = ft.axis_origin[cy], ft.axis_dir[cy], ft.radius[cy]
    rtol = max(10 * tol, 1e-9)

    def closest(p, d, q, e):  # midpoint of the closest points of two crossing lines, their distance
        w = p - q
        b = float(d @ e)
        den = 1 - b * b
        s_ = (b * float(e @ w) - float(d @ w)) / den
        u = (float(e @ w) - b * float(d @ w)) / den
        a, c = p + s_ * d, q + u * e
        return 0.5 * (a + c), float(np.linalg.norm(a - c))

    # rare radii first (a lone flange hole), then far apart
    rad = C0[:, 8]
    count = np.array([int(np.sum(np.abs(rad - x) <= rtol)) for x in rad])
    order = np.lexsort((-C0[:, 1], count))[:24]
    old_pairs, used = [], {}
    for i_ in range(len(order)):  # varied pairs: a feature that moved with the edit (a root fillet
        for j_ in range(i_ + 1, len(order)):  # of a flange that got shifted) spoils only its own pairs
            a, b = int(order[i_]), int(order[j_])
            if used.get(a, 0) >= 2 or used.get(b, 0) >= 2:
                continue
            if abs(float(C0[a, 5:8] @ C0[b, 5:8])) < 0.95:
                old_pairs.append((a, b))
                used[a], used[b] = used.get(a, 0) + 1, used.get(b, 0) + 1
    out = []
    for a, b in old_pairs[:pairs]:
        pa, da, ra = C0[a, 2:5], C0[a, 5:8], C0[a, 8]
        pb, db, rb = C0[b, 2:5], C0[b, 5:8], C0[b, 8]
        cosab = abs(float(da @ db))
        m0, gap0 = closest(pa, da, pb, db)
        ia = np.flatnonzero(_same_radius(R1, ra, rtol, rratio))[:cap]
        ib = np.flatnonzero(_same_radius(R1, rb, rtol, rratio))[:cap]
        for i in ia:
            for j in ib:
                if i == j or abs(abs(float(D1[i] @ D1[j])) - cosab) > 1e-6:
                    continue
                m1, gap1 = closest(P1[i], D1[i], P1[j], D1[j])
                if abs(gap1 - gap0) > rtol:
                    continue
                for sa in (1, -1):
                    for sb in (1, -1):
                        A = np.array([da, db, np.cross(da, db)])
                        B = np.array([sa * D1[i], sb * D1[j], np.cross(sa * D1[i], sb * D1[j])])
                        R, _ = _kabsch(A, B)
                        if np.linalg.norm(A @ R.T - B) > 1e-6:
                            continue
                        out.append((R, m1 - R @ m0))
        if len(out) >= 96:
            break
    return out


def _same_radius(R1, r, rtol, rratio):
    """Radii equal to ``r`` - or, with ``rratio``, within that factor (a hole re-drilled)."""
    if rratio is None:
        return np.abs(R1 - r) <= rtol
    return (R1 <= r * rratio + rtol) & (R1 >= r / rratio - rtol)


def _parallel_pair_guesses(ref_faces, n: Geometry, tol: float, pairs: int = 3, cap: int = 120,
                           rratio: float | None = None) -> list[tuple]:
    """Placements for a part whose holes are all parallel (a plate): two holes fix the rotation about
    their axes and the position across them; a large face square to the axes (top or bottom) fixes the
    position along them - exact even when the plate also got longer."""
    if not ref_faces:
        return []
    F = np.asarray(ref_faces, float)
    C0, P0 = F[F[:, 0] == 1], F[F[:, 0] == 0]
    if len(C0) < 2 or not len(P0):
        return []
    ft = n.face_table
    cy = np.flatnonzero(ft.type == "cylinder")
    pl = np.flatnonzero(ft.type == "plane")
    if len(cy) < 2 or not len(pl):
        return []
    P1, D1, R1 = ft.axis_origin[cy], ft.axis_dir[cy], ft.radius[cy]
    rtol = max(10 * tol, 1e-9)
    rad = C0[:, 8]
    count = np.array([int(np.sum(np.abs(rad - x) <= rtol)) for x in rad])
    order = [int(i) for i in np.lexsort((-C0[:, 1], count))[:12]]
    old_pairs = []
    for i_ in range(len(order)):
        for j_ in range(i_ + 1, len(order)):
            a, b = order[i_], order[j_]
            da = C0[a, 5:8]
            v = C0[b, 2:5] - C0[a, 2:5]
            vp = v - (v @ da) * da
            if abs(float(da @ C0[b, 5:8])) > 1 - 1e-6 and np.linalg.norm(vp) > 100 * rtol:
                old_pairs.append((a, b, vp))
    old_pairs.sort(key=lambda x: -float(np.linalg.norm(x[2])))  # far apart first
    out = []
    for a, b, vp in old_pairs[:pairs]:
        da, pa, gap0 = C0[a, 5:8], C0[a, 2:5], float(np.linalg.norm(vp))
        u0 = vp / gap0
        sq = P0[np.abs(P0[:, 5:8] @ da) > 1 - 1e-6]
        if not len(sq):
            continue
        refs = sq[np.argsort(-sq[:, 1])][:2]  # the largest faces square to the axes (top and bottom)
        ia = np.flatnonzero(_same_radius(R1, C0[a, 8], rtol, rratio))[:60]
        ib = np.flatnonzero(_same_radius(R1, C0[b, 8], rtol, rratio))[:60]
        for i in ia:
            for j in ib:
                if i == j or abs(float(D1[i] @ D1[j])) < 1 - 1e-6:
                    continue
                w = P1[j] - P1[i]
                wp = w - (w @ D1[i]) * D1[i]
                if abs(float(np.linalg.norm(wp)) - gap0) > rtol:
                    continue
                u1 = wp / np.linalg.norm(wp)
                sq1 = pl[np.abs(ft.normal[pl] @ D1[i]) > 1 - 1e-6]
                sq1 = sq1[np.argsort(-ft.area[sq1])][:2]
                for s_ in (1, -1):
                    d1 = s_ * D1[i]
                    A = np.array([da, u0, np.cross(da, u0)])
                    B = np.array([d1, u1, np.cross(d1, u1)])
                    R, _ = _kabsch(A, B)
                    if np.linalg.norm(A @ R.T - B) > 1e-6:
                        continue
                    t_perp = P1[i] - R @ pa
                    t_perp = t_perp - (t_perp @ d1) * d1
                    for ref_pl in refs:
                        for q in sq1:
                            along = float((ft.point[q] - R @ ref_pl[2:5] - t_perp) @ d1)
                            out.append((R, t_perp + along * d1))
                            if len(out) >= cap:
                                return out
    return out


def _rigid_candidates(old, new: Geometry, length_unit: str) -> list[tuple]:
    """Distinct rigid placements of ``old`` (a Geometry or its :func:`_fingerprint`) onto ``new``, as
    (share of the old vertices that land on a new vertex, 4x4, vertices left over), best first.
    Starting guesses: the principal axes of inertia (when unique), a plain translation of the centre
    of mass, and three distinctive vertices matched by distance; each is refined by a least-squares fit
    on the vertices it pairs up."""
    from scipy.spatial import cKDTree

    try:
        ref = old if isinstance(old, dict) else _fingerprint(old, n_max=10**9)
        f = float(ureg().Quantity(1.0, new.length_unit).to(length_unit).magnitude)
        n = new.scaled(f, length_unit) if abs(f - 1) > 1e-12 else new
        L = max(float(ref["size"]), 1e-300)
        c0, I0 = np.asarray(ref["centre"], float), np.asarray(ref["inertia"], float)
        c1, I1 = n.inertia_frame()
        P0, P1 = np.asarray(ref["vertices"], float).reshape(-1, 3), n.vertex_xyz
        if not len(P0) or not len(P1):
            return []
        tol = max(1e-6 * L, 1e-9)
        guesses = [(np.eye(3), np.zeros(3)), (np.eye(3), c1 - c0)]  # not moved / moved without turning
        w0, V0 = np.linalg.eigh(I0)
        w1, V1 = np.linalg.eigh(I1)
        unique = all(np.min(np.diff(w_)) > 1e-3 * max(abs(w_).max(), 1e-300) for w_ in (w0, w1))
        if unique:
            for sx in (1, -1):
                for sy in (1, -1):
                    S = np.diag([sx, sy, sx * sy * np.linalg.det(V0) * np.linalg.det(V1)])
                    R = V1 @ S @ V0.T
                    guesses.append((R, c1 - R @ c0))
        guesses += _triplet_guesses(P0, c0, P1, c1, tol)
        tree = cKDTree(P1)
        fits: list[tuple] = []  # (share, 4x4, leftover, hull share, support share)
        fits = _evaluate_guesses(guesses, ref, n, P0, P1, tree, L, tol, fits)
        if not fits or max(f_[0] for f_ in fits) < 0.8:  # moved and changed: crossing hole axes tell,
            more = _axis_pair_guesses(ref.get("faces"), n, tol)  # or parallel ones and the face they cross
            more += _parallel_pair_guesses(ref.get("faces"), n, tol)
            fits = _evaluate_guesses(more, ref, n, P0, P1, tree, L, tol, fits, refine=False)
            if not fits or max(f_[4] for f_ in fits) < 0.7:  # and the holes may have been re-drilled too
                more = _axis_pair_guesses(ref.get("faces"), n, tol, rratio=1.5)
                more += _parallel_pair_guesses(ref.get("faces"), n, tol, rratio=1.5)
                fits = _evaluate_guesses(more, ref, n, P0, P1, tree, L, tol, fits, refine=False)
        # best first: the outer corners kept (a hole pattern that moved inside a plate that did not is
        # not a moved part), then fewest vertices left over, then the largest share
        return sorted(fits, key=lambda x: (-round(x[3], 2), x[2], -x[0]))
    except Exception:  # noqa: BLE001 - only a convenience: the plain replay decides
        return []


def _evaluate_guesses(guesses, ref, n, P0, P1, tree, L, tol, fits, refine: bool = True):
    """Score placements (R, t) of the recorded part on ``n``: appended to ``fits`` as (share of the
    recorded vertices on a new vertex, 4x4, vertices left over, hull share, support share). With
    ``refine`` each guess is also refined by least squares on the vertices it pairs up."""
    from scipy.spatial import cKDTree

    for R0, t0 in guesses:
        R, t = R0, t0
        if refine:
            for thr in (0.05 * L, 0.01 * L):  # refine on the pairs that fit ...
                d, j = tree.query(P0 @ R.T + t)
                ok = d <= thr
                if ok.sum() < 3:
                    break
                R, t = _kabsch(P0[ok], P1[j[ok]])
            for _it in range(6):  # ... then on the better half: the part of it that did not change
                d, j = tree.query(P0 @ R.T + t)
                ok = d <= max(float(np.quantile(d, 0.5)), 10 * tol)
                if ok.sum() < 3:
                    break
                R, t = _kabsch(P0[ok], P1[j[ok]])
        for Rc, tc in ((R, t), (R0, t0)) if refine else ((R0, t0),):  # the guess itself too: "not moved"
            d, _ = tree.query(P0 @ Rc.T + tc)                         # is not refined away
            T = np.eye(4)
            T[:3, :3], T[:3, 3] = Rc, tc
            if any(np.allclose(T[:3, :3], f_[1][:3, :3], atol=1e-6) and
                   np.linalg.norm(T[:3, 3] - f_[1][:3, 3]) <= 10 * tol for f_ in fits):
                continue  # (converged twice: one answer)
            miss = int(np.sum(d > tol))
            if ref.get("complete"):  # all old vertices known: count the new ones left over too
                back, _ = cKDTree(P0 @ Rc.T + tc).query(P1)
                miss += int(np.sum(back > tol))
            H = np.asarray(ref.get("hull") or [], float).reshape(-1, 3)
            hull = float(np.mean(tree.query(H @ Rc.T + tc)[0] <= tol)) if len(H) else 0.0
            sup = _support_count(ref.get("faces") or [], n, Rc, tc, 10 * tol)
            fits.append((float(np.mean(d <= tol)), T, miss, hull, sup))
    return fits


def _rigid_move(old, new: Geometry, length_unit: str):
    """(4x4 transform, share of the old vertices that land on a new vertex) if ``new`` is ``old``
    moved rigidly - possibly also changed (a hole deleted, a boss added) - else None: one candidate
    of :func:`_rigid_candidates` must map at least 80 % of the vertices exactly and clearly better than
    any other (all of them, or 25 points more than the next). A symmetric part, which fits in more
    than one way, is left alone (see :func:`_placement_hint`)."""
    fits = _rigid_candidates(old, new, length_unit)
    if not fits:
        return None
    L = float(old["size"]) if isinstance(old, dict) else old.size
    tol = max(1e-6 * L, 1e-9)

    def unmoved(T_):
        return np.allclose(T_[:3, :3], np.eye(3), atol=1e-9) and np.linalg.norm(T_[:3, 3]) <= tol

    best, T, miss = fits[0][:3]
    if unmoved(T):
        return None  # it kept its outer corners where they were: not moved, edited inside
    second = fits[1][0] if len(fits) > 1 else 0.0  # (a box's corners fit a wrong flip half the time)
    miss2 = fits[1][2] if len(fits) > 1 else None
    alts: list = []
    if best < 0.8:
        # moved *and* reshaped (thicker, longer, holes resized): judge by the supports - planes and
        # cylinders that are where they were - which a thickness change leaves mostly in place
        # (score: supports, plus half the share of vertices that fit exactly - a placement that lands
        # no vertex at all is not the part, however many of its symmetric supports it lines up)
        def score(f_):
            return f_[4] + 0.25 * f_[0]

        by_sup = sorted(fits, key=lambda x: -score(x))
        s1, T1 = by_sup[0][4], by_sup[0][1]
        other = [f_ for f_ in by_sup[1:] if not (np.allclose(f_[1][:3, :3], T1[:3, :3], atol=1e-3)
                                                  and np.linalg.norm(f_[1][:3, 3] - T1[:3, 3]) <= 1e-3 * L)]
        c2 = score(other[0]) if other else 0.0  # (the unrefined guess of the same placement is not a rival)
        n_f = len(old.get("faces") or []) if isinstance(old, dict) else len(_fingerprint(old)["faces"])
        need = (max(1.0, 0.05 * n_f) - 1e-9) / max(n_f, 1)
        if s1 >= 0.6 and score(by_sup[0]) - c2 >= need and not unmoved(T1):
            return T1, by_sup[0][0], []
        # rivals that turn the part the same way and only shift it (a plate made thicker: top or bottom
        # where it was) - the holes and side faces land the same; take the shift that keeps the centre
        # of mass nearest where it went
        tied = [f_ for f_ in by_sup if score(f_) >= score(by_sup[0]) - need]
        if s1 >= 0.6 and len(tied) > 1 and all(np.allclose(f_[1][:3, :3], T1[:3, :3], atol=1e-6) for f_ in tied):
            ref = old if isinstance(old, dict) else _fingerprint(old)
            c0 = np.asarray(ref["centre"], float)
            c1 = np.asarray(new.inertia_frame()[0], float)
            dist = sorted(((float(np.linalg.norm(f_[1][:3, :3] @ c0 + f_[1][:3, 3] - c1)), i)
                           for i, f_ in enumerate(tied)))
            best_ = tied[dist[0][1]]
            # two shifts that keep it equally centred are a tie: harmless along the holes' axes (a plate made
            # thicker - its holes land the same either way), not guessed across them (a part grown at both
            # ends: one more bay - the holes land on their neighbours)
            cyl_axes = [np.asarray(f_[5:8], float) for f_ in ref.get("faces") or [] if f_[0] == 1]

            def harmful(dt):
                n_ = float(np.linalg.norm(dt))
                if n_ <= 1e-3 * L:
                    return False
                u_ = dt / n_
                return any(abs(float((T1[:3, :3] @ a_) @ u_)) < 1 - 1e-6 for a_ in cyl_axes)

            rival = [tied[i] for d_, i in dist[1:] if d_ <= dist[0][0] + 1e-3 * L
                     and harmful(tied[i][1][:3, 3] - best_[1][:3, 3])]
            if not unmoved(best_[1]) and not rival:
                return best_[1], best_[0], []
        return None
    # unique: it maps everything and no other does; or (all vertices known) it leaves at most half as
    # many vertices over as the next (a near-symmetric part moved and edited); or it fits clearly more
    clear = (second < best) if best >= 1.0 else (second <= best - 0.25)
    if miss2 is not None and miss2 > 0 and (miss <= 0.5 * miss2 or miss2 - miss >= 3):
        clear = True  # (fewer leftovers by at least a feature's few vertices: the edit itself tells)
    if not clear:
        # a symmetric part: several placements fit. One that only translates is what a CAD revision
        # usually is - taken, and reported with the others; otherwise nothing is guessed
        top = [(f_[0], f_[1]) for f_ in fits if f_[0] >= best - 1e-9]
        plain = [x for x in top if np.allclose(x[1][:3, :3], np.eye(3), atol=1e-9)]
        if len(plain) != 1:
            return None
        best, T = plain[0]
        alts = [f_[1] for f_ in fits if f_[0] >= 0.8 and f_[1] is not T]
    if np.allclose(T[:3, :3], np.eye(3), atol=1e-9) and np.linalg.norm(T[:3, 3]) <= max(1e-6 * L, 1e-9):
        return None  # not moved
    return T, best, alts


def _placement_hint(old, new: Geometry, length_unit: str) -> str | None:
    """When several rigid placements fit (a symmetric part moved), say so and list them."""
    allf = _rigid_candidates(old, new, length_unit)
    if not allf:
        return None
    L = float(old["size"]) if isinstance(old, dict) else old.size

    def code(T):
        return "[" + ", ".join("[" + ", ".join(f"{c:.6g}" for c in row) + "]" for row in T) + "]"

    def unmoved(T):
        return np.allclose(T[:3, :3], np.eye(3), atol=1e-9) and np.linalg.norm(T[:3, 3]) <= max(1e-6 * L, 1e-9)

    fits = [(f_[0], f_[1]) for f_ in allf if f_[0] >= 0.8]
    if len(fits) >= 2:
        if unmoved(allf[0][1]):
            return None  # it did not move: nothing to hint
        alts = "; ".join(f"transform={code(T)} ({100 * sh:.0f} % fit)" for sh, T in fits[:4])
        return (f"the part looks moved rigidly, but {len(fits)} placements fit (it is symmetric): not guessed. "
                f"Replay with the right one: {alts}")
    # moved *and* changed, and more than one placement lines up the recorded faces about as well
    good = sorted((f_ for f_ in allf if f_[4] >= 0.6 and not unmoved(f_[1])), key=lambda f_: -(f_[4] + 0.25 * f_[0]))
    # (in place, most of the recorded faces still where they were: taken as not moved - a thicker base
    # lines up as well shifted by the added thickness, but nothing moved)
    if any(unmoved(f_[1]) and ((good and f_[4] >= good[0][4]) or f_[4] >= 0.6) for f_ in allf):
        return None
    if len(good) < 2:  # no placement lines up most of it (moved *and* changed a lot): the best found, said
        best = sorted((f_ for f_ in allf if not unmoved(f_[1])), key=lambda f_: -(f_[4] + 0.25 * f_[0]))
        idn = max([f_[4] for f_ in allf if unmoved(f_[1])] + [0.0])
        if not best or best[0][4] < 0.15 or idn >= 0.3:
            return None
        alts = "; ".join(f"transform={code(f_[1])} ({100 * f_[4]:.0f} % of the recorded faces in place)"
                         for f_ in best[:3] if f_[4] >= 0.15)
        return ("no placement lines up most of the part (moved and much changed?): not guessed - if it moved, "
                f"give the move with transform=; the best found: {alts}")
    alts = "; ".join(f"transform={code(f_[1])} ({100 * f_[4]:.0f} % of the recorded faces in place)"
                     for f_ in good[:3])
    return ("the part looks moved and changed, and more than one placement lines it up about as well: not "
            f"guessed - what is lost below may only be misplaced. Replay with the right one: {alts}")


class RecordedFrame(_Frame):
    """Maps points recorded on the original part to this part: identity, unless this part is the
    recorded one moved rigidly (then its ``transform``). Generated scripts wrap every recorded
    coordinate in it, so a script reproduces the preparation on a part placed elsewhere in the
    assembly, as ``Model.replace_geometry`` does."""

    def __init__(self, transform=None, share: float = 1.0):
        super().__init__(transform)
        self.share = share

    def __repr__(self):
        return "RecordedFrame(identity)" if self.transform is None else \
            f"RecordedFrame(moved, {100 * self.share:.0f} % of the vertices fit)"


def _pack_ref(ref: dict) -> str:
    import base64
    import json
    import zlib

    return base64.b64encode(zlib.compress(json.dumps(ref, separators=(",", ":")).encode(), 9)).decode()


def _unpack_ref(ref) -> dict:
    if isinstance(ref, dict):
        return ref
    import base64
    import json
    import zlib

    return json.loads(zlib.decompress(base64.b64decode(ref)).decode())


def recorded_frame(geometry: Geometry, reference) -> RecordedFrame:
    """:class:`RecordedFrame` for ``geometry`` against a recorded part's :func:`_fingerprint`
    (embedded in generated scripts as ``REF``)."""
    import logging

    if not reference:
        return RecordedFrame()
    reference = _unpack_ref(reference)
    unit = reference.get("unit", geometry.length_unit)
    found = _rigid_move(reference, geometry, unit)
    if found is None:
        hint = _placement_hint(reference, geometry, unit)
        if hint:
            revision_warn(f"{geometry.name}: {hint} - recorded coordinates are used as they are", stacklevel=2)
        return RecordedFrame()
    T, share, alts = found
    how = "the recorded part moved rigidly" if share >= 1.0 else \
        f"the recorded part moved rigidly and changed ({100 * share:.0f} % of its vertices fit)"
    if alts:
        revision_warn(f"{geometry.name}: symmetric part - taken as moved by translation "
                      f"{np.round(T[:3, 3], 6).tolist()}; {len(alts)} other placement(s) fit too: check",
                      stacklevel=2)
    logging.getLogger("gusset.revision").info("%s: %s - recorded coordinates mapped with transform %s",
                                              geometry.name, how, np.round(T, 6).tolist())
    if share < 0.8:  # (as the replay marks what it placed so: check)
        revision_warn(f"{geometry.name}: {how} - recorded coordinates placed through a partial fit: check "
                      "what is defined on them", stacklevel=2)
    return RecordedFrame(T, share)


LEFT_FACTOR = 1e3  # make_mesh_ready records the features its size rule left up to this many times the limit
LEFT_MAX = 5000  # (the smallest ones, at most): a revision that removes one says so


def _pack_rows(rows) -> str:
    """Rows of (kind, x, y, z, size) for a generated script, packed (``gs.unpack_rows``)."""
    return _pack_ref({"rows": [list(r) for r in rows]})


def unpack_rows(packed: str, X=None) -> list:
    """Rows packed by a generated script; points mapped by ``X`` (a :class:`RecordedFrame`)."""
    rows = _unpack_ref(packed)["rows"]
    if X is None or not rows:
        return rows
    pts = np.asarray(X([r[1:4] for r in rows]), float).reshape(-1, 3)
    return [[r[0], *map(float, p), *r[4:]] for r, p in zip(rows, pts, strict=True)]


MESH_READY_OCC_BUDGET = 240.0  # s of timed-out OCC calls one make_mesh_ready may spend before giving up


def _split_group(geo: Geometry, grp: list) -> list[list]:
    """Two groups to retry a timed-out group as. Blend networks are kept whole: if one network is
    bigger than every other (a fillet chain looping round a pocket - the usual reason OCC does not
    finish), it goes alone, after the rest; otherwise the networks are shared out evenly (halving: a
    bad feature among many separate ones is found in about log2(n) calls)."""
    parts = _connected_groups(geo, grp)
    if len(parts) < 2:
        mid = len(grp) // 2
        return [grp[:mid], grp[mid:]]

    def nf(p):
        return sum(len(ft.faces.ids) for _k, ft in p)

    parts.sort(key=nf, reverse=True)
    if nf(parts[0]) > nf(parts[1]):
        return [[it for p in parts[1:] for it in p], parts[0]]
    a: list = []
    b: list = []
    for p in parts:
        (a if nf(a) <= nf(b) else b).extend(p)
    return [a, b]


def _feature_size(ft) -> float:
    """A feature's own size for matching it again: its largest radius (holes: counterbore included),
    else its width or height."""
    from .features import _feature_scale

    try:
        return float(_feature_scale(ft))
    except Exception:  # noqa: BLE001
        p = ft.params
        return float(p.get("radius") or p.get("width") or p.get("height") or 0.0)


def _as_drillings(geo: Geometry, todo: list, removed: list) -> list:
    """Report rows of removed holes as the drillings the chart lists (one drill in pieces across a bore
    is one row with its drawing callout), where all its pieces were removed."""
    from .features import _drilling

    holes = [(i, ft) for i, (k, ft) in enumerate(todo) if k == "hole"]
    if len(holes) < 2:
        return removed
    gone = {frozenset(int(f) for f in ft.faces.ids): i for i, ft in holes}
    out_rows, skip = [], set()
    for grp in geo.features.holes().drillings:
        if len(grp) < 2:
            continue
        idx = [gone.get(frozenset(int(f) for f in h.faces.ids)) for h in grp]
        if any(i is None for i in idx):
            continue
        skip.update(idx)
        text, ep, _ax = _drilling(list(grp))
        out_rows.append({"kind": "hole", "callout": text, "at": [round(float(c), 6) for c in ep]})
    if not skip:
        return removed
    return [r for i, r in enumerate(removed) if i not in skip] + out_rows


def _inner_shells(geo: Geometry) -> list[list[int]]:
    """Face ids of each inner shell (sealed internal void) of the geometry's solids."""
    from OCP.BRepClass3d import BRepClass3d
    from OCP.TopAbs import TopAbs_FACE, TopAbs_SHELL

    from .geometry import _occ

    out = []
    for i in range(1, geo.n_solids + 1):
        sol = geo.shape_of("solid", i)
        outer = BRepClass3d.OuterShell_s(_occ.DOWNCAST["solid"](sol))
        for sh in _ops._explore(sol, TopAbs_SHELL):
            if sh.IsSame(outer):
                continue
            out.append(sorted({geo.id_of("face", f) for f in _ops._explore(sh, TopAbs_FACE)} - {0}))
    return out


def _fill_new_voids(old: Geometry, res, limit: float | None):
    """Holes filled into a sealed internal drilling (a plugged gallery whose ports went) leave a void no
    one can see: one that is new, and thinner than the holes rule (4 V / A, a bore's diameter), is
    filled too; others are returned to be said. Returns (result, filled [(D, V)], left [(D, V)])."""
    from OCP.BRep import BRep_Builder
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeSolid
    from OCP.BRepClass3d import BRepClass3d
    from OCP.BRepGProp import BRepGProp
    from OCP.GProp import GProp_GProps
    from OCP.TopAbs import TopAbs_FACE, TopAbs_SHELL, TopAbs_SOLID
    from OCP.TopoDS import TopoDS_Compound

    from .geometry import _occ

    def shell(x):
        return _occ.DOWNCAST["shell"](x)

    new = res.geometry
    voids = _inner_shells(new)
    if not voids:
        return res, [], []
    before = {int(j) for sh in _inner_shells(old) for f in sh for j in res.maps["face"].forward([f])[0]}
    fresh = [sh for sh in voids if not set(sh) & before]
    if not fresh:
        return res, [], []
    filled, left, drop = [], [], set()
    for sh in fresh:
        a = float(new.face_table.area[np.asarray(sh, np.int64) - 1].sum())
        # the void's volume: the enclosed volume of its shell (its faces bound it)
        vol = 0.0
        for s_ in _ops._explore(new.shape, TopAbs_SHELL):
            ids = sorted({new.id_of("face", f) for f in _ops._explore(s_, TopAbs_FACE)} - {0})
            if ids == sh:
                g_ = GProp_GProps()
                BRepGProp.VolumeProperties_s(BRepBuilderAPI_MakeSolid(shell(s_)).Solid(), g_)
                vol = abs(g_.Mass())
                break
        D = 4.0 * vol / a if a > 0 else 0.0
        if limit is not None and 0 < D < limit:
            filled.append((D, vol))
            drop.update(sh)
        else:
            left.append((D, vol))
    if not drop:
        return res, filled, left
    bb = BRep_Builder()
    comp = TopoDS_Compound()
    bb.MakeCompound(comp)
    for i in range(1, new.n_solids + 1):
        sol = _occ.DOWNCAST["solid"](new.shape_of("solid", i))
        outer = BRepClass3d.OuterShell_s(sol)
        mk = BRepBuilderAPI_MakeSolid(outer)
        for sh in _ops._explore(sol, TopAbs_SHELL):
            if sh.IsSame(outer):
                continue
            ids = {new.id_of("face", f) for f in _ops._explore(sh, TopAbs_FACE)}
            if not ids & drop:
                mk.Add(shell(sh))
        bb.Add(comp, mk.Solid())
    shape = comp if new.n_solids > 1 else _ops._explore(comp, TopAbs_SOLID)[0]
    g2 = Geometry(shape, name=new.name, length_unit=new.length_unit)
    maps2 = {}
    from .history import HistoryMap

    for kind in ("solid", "face", "edge", "vertex"):
        hm = HistoryMap(kind, new.count(kind), g2.count(kind))
        for i in range(1, new.count(kind) + 1):
            j = g2.id_of(kind, new.shape_of(kind, i))
            if j:
                hm.modified[i] = [j]
            elif kind != "solid":
                hm.deleted.add(i)
        if kind == "solid":  # (the solid is rebuilt: the same one)
            for i in range(1, new.count(kind) + 1):
                hm.modified.setdefault(i, [min(i, g2.count(kind))])
        maps2[kind] = hm
    maps = {k: res.maps[k].compose(maps2[k]) for k in res.maps}
    rep = dict(res.report, faces=f"{old.n_faces} -> {g2.n_faces}", volume_change=float(g2.volume() - old.volume()))
    return _ops.ImprintResult(g2, maps, dict(res.created), rep), filled, left


def _check_was_kept(geo: Geometry, remove: list, was_kept, allow_lost: bool) -> None:
    """Features the recorded run kept must not be removed silently on a revision (their protecting
    patch or keep pick no longer covers them)."""
    tol = 1e-6 * max(geo.size, 1.0)
    hits = []
    for kind, ft in remove:
        loc = np.asarray(ft.location, float)
        for w in was_kept:
            k, p, sz = w[0], np.asarray(w[1:4] if len(w) > 4 else w[1], float), float(w[-1])
            if k == kind and float(np.linalg.norm(loc - p)) <= max(sz, tol):
                hits.append(f"{ft.callout} at {fmt_pt(loc, geo.size)}")
                break
    if not hits:
        return
    msg = (f"make_mesh_ready: {len(hits)} feature(s) the recorded run kept would be removed now - what "
           f"protected them (a patch, keep=) no longer covers them on this revision: {'; '.join(hits[:4])}")
    if not allow_lost:
        raise RevisionError(msg + " - nothing was removed (allow_lost=True / --allow-lost to go on)")
    revision_warn(msg, lost=True, stacklevel=4)


def _check_was_left(geo: Geometry, remove: list, was_left) -> None:
    """Features the recorded run's size rule left in place that are removed now - the revision took
    them below the limit: said, as a revision change to check (not stopped: the rule holds)."""
    tol = 1e-6 * max(geo.size, 1.0)
    by_kind: dict = {}
    for w in was_left:
        p = w[1:4] if len(w) > 4 else w[1]
        by_kind.setdefault(w[0], []).append([*map(float, p), max(float(w[-1]), tol)])
    by_kind = {k: np.asarray(v, float) for k, v in by_kind.items()}
    hits = []
    for kind, ft in remove:
        arr = by_kind.get(kind)
        if arr is None:
            continue
        loc = np.asarray(ft.location, float)
        if np.any(np.linalg.norm(arr[:, :3] - loc, axis=1) <= arr[:, 3]):
            hits.append(f"{ft.callout} at {fmt_pt(loc, geo.size)}")
    if hits:
        revision_warn(f"make_mesh_ready: {len(hits)} feature(s) removed now that the recorded run left in place "
                      f"(the revision took them below the limit): {'; '.join(hits[:4])} - check", stacklevel=4)


def _rows(rows) -> list:
    """Recorded rows as [x, y, z, size, radius]: a leading kind (packed script rows) dropped."""
    return [list(r[1:]) if r and isinstance(r[0], str) else list(r) for r in rows]


def _check_recorded_holes(geo: Geometry, op_name: str, found: list, was_at, verb: str) -> bool:
    """A recorded hole operation defined by a query (``holes(diameter="8.5 mm")``), replayed: the holes
    it takes now against those it took (``was_at``: [x, y, z, size, radius] per hole). A recorded hole
    the query no longer takes (now Ø9), one that is gone, or one it now takes that the recorded run did
    not have (a new port) is said - a revision change to check. Returns whether anything was said."""
    from .features import match_feature

    def key(h):
        return frozenset(int(f) for f in h.faces.ids)

    taken = {key(h) for h in found}
    seen, outside, gone = set(), [], []
    for row in _rows(was_at):
        q = np.asarray(row[:3], float)
        f, _info = match_feature(geo, "holes", {}, q, row[3] if len(row) > 3 else None,
                                 recorded_radius=row[4] if len(row) > 4 else None)
        if f is None:
            gone.append(fmt_pt(q, geo.size))
        elif key(f) in taken:
            seen.add(key(f))
        else:
            outside.append(f"{f.callout} at {fmt_pt(f.entry_point, geo.size)}")
    extra = [h for h in found if key(h) not in seen]
    msgs = []
    if outside:
        msgs.append(f"{len(outside)} hole(s) it {verb} in the recorded run are not taken by its query any more "
                    f"and stay as they are ({'; '.join(outside[:3])})")
    if gone:
        msgs.append(f"{len(gone)} hole(s) it {verb} are gone (at {'; '.join(gone[:3])})")
    if extra:
        msgs.append(f"it now also takes {len(extra)} hole(s) the recorded run did not have (" + "; ".join(
            f"{h.callout} at {fmt_pt(h.entry_point, geo.size)}" for h in extra[:3]) + ")")
    if msgs:
        revision_warn(f"{op_name}: " + "; ".join(msgs) + f" - check (recorded {len(_rows(was_at))} hole(s), "
                      f"now {len(found)})", stacklevel=4)
    return bool(msgs)


_FINDER = {"hole": "holes", "slot": "slots", "fillet": "fillets", "chamfer": "chamfers", "step": "steps",
           "spotface": "spotfaces"}


def _pool(geo: Geometry, kind: str) -> list:
    """Every feature of ``kind`` (a plan kind or a finder name) on ``geo``, unfiltered."""
    fn = _FINDER.get(kind, kind)
    F = geo.features
    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if fn in ("steps", "spotfaces"):  # (these finders take a limit: all of them)
            return list(getattr(F, fn)(geo.size))
        if fn in ("holes", "slots", "fillets", "chamfers", "notches", "grooves", "tapered_bores"):
            return list(getattr(F, fn)())
    return []


def _feature_kinds(recipe) -> list[str]:
    """Finder names of the feature queries in a selection recipe (``fillets(max_radius=2.5).faces`` and
    unions of such)."""
    out: list[str] = []

    def walk(r):
        if isinstance(r, (list, tuple)) and r:
            if r[0] == "feature" and len(r) > 1 and isinstance(r[1], str):
                out.append(r[1])
                return
            for x in r[1:]:
                walk(x)

    walk(recipe)
    return list(dict.fromkeys(out))


def _rows_taken(geo: Geometry, kinds: list[str], faces) -> list:
    """[kind, x, y, z, size] of every feature of ``kinds`` whose faces all lie in ``faces``."""
    fs = {int(f) for f in faces}
    rows = []
    for k in kinds:
        for ft in _pool(geo, k):
            ids = {int(f) for f in ft.faces.ids}
            if ids and ids <= fs:
                rows.append([k, *[round(float(c), 9) for c in ft.location], round(float(_feature_size(ft)), 9)])
    return rows


def _check_no_longer(geo: Geometry, op_name: str, taken_faces, was_removed) -> bool:
    """Features the recorded run removed that the operation does not remove now although they are still
    there (a fillet that grew from R2 to R3 past a ``max_radius=2.5`` query or a size rule; one a patch now
    covers): said, as a revision change to check. A feature the revision deleted is not. Returns whether
    anything was said."""
    tol = 1e-6 * max(geo.size, 1.0)
    taken = {int(f) for f in taken_faces}
    pools: dict[str, list] = {}
    stay = []
    for w in was_removed or []:
        kind = w[0]
        p = np.asarray(w[1:4] if len(w) > 4 else w[1], float)
        sz = max(float(w[-1]), tol)
        if kind not in pools:
            pools[kind] = _pool(geo, kind)
        best, bd = None, np.inf
        for ft in pools[kind]:
            d = float(np.linalg.norm(np.asarray(ft.location, float) - p))
            if d < bd:
                best, bd = ft, d
        if best is None or bd > sz:
            continue  # gone from the revision: nothing to remove
        if not {int(f) for f in best.faces.ids} <= taken:
            stay.append(f"{best.callout} at {fmt_pt(best.location, geo.size)}")
    if stay:
        revision_warn(f"{op_name}: {len(stay)} feature(s) it removed in the recorded run stay now - the revision "
                      f"took them out of its rule or query: {'; '.join(stay[:4])} - check", stacklevel=4)
    return bool(stay)


def _check_now_takes(geo: Geometry, op_name: str, kinds: list[str], faces, was_removed) -> bool:
    """Features a recorded query takes now that the recorded run did not have (a fillet a revision made
    small enough): said. Returns whether anything was said."""
    tol = 1e-6 * max(geo.size, 1.0)
    rec = np.asarray([[*map(float, w[1:4]), max(float(w[-1]), tol)] for w in was_removed or []], float)
    new = []
    for row in _rows_taken(geo, kinds, faces):
        q = np.asarray(row[1:4], float)
        if len(rec) and np.any(np.linalg.norm(rec[:, :3] - q, axis=1) <= np.maximum(rec[:, 3], row[4]) + tol):
            continue
        new.append(fmt_pt(q, geo.size))
    if new:
        revision_warn(f"{op_name}: its query now also takes {len(new)} feature(s) the recorded run did not have "
                      f"(at {'; '.join(new[:4])}) - check", stacklevel=4)
    return bool(new)


def _check_was_removed(geo: Geometry, remove: list, was_removed, was_left=None) -> None:
    """Features ``make_mesh_ready`` removes now that the recorded run did not remove (a port added by the
    revision, small enough for the rules): said, as a revision change to check."""
    tol = 1e-6 * max(geo.size, 1.0)
    rec: dict = {}
    for w in list(was_removed) + list(was_left or []):
        p = w[1:4] if len(w) > 4 else w[1]
        rec.setdefault(w[0], []).append([*map(float, p), max(float(w[-1]), tol)])
    rec = {k: np.asarray(v, float) for k, v in rec.items()}
    ft_ = geo.face_table
    new = []
    for kind, ft in remove:
        arr = rec.get(kind)
        loc = np.asarray(ft.location, float)
        if arr is not None:
            ids = np.asarray(ft.faces.ids, np.int64) - 1
            bb = ft_.bbox[ids] if len(ids) else np.zeros((0, 6))
            sz = float(_feature_size(ft))
            lo = (bb[:, :3].min(axis=0) if len(bb) else loc) - sz - tol
            hi = (bb[:, 3:].max(axis=0) if len(bb) else loc) + sz + tol
            near = np.linalg.norm(arr[:, :3] - loc, axis=1) <= np.maximum(arr[:, 3], sz) + tol
            inside = np.all((arr[:, :3] >= lo) & (arr[:, :3] <= hi), axis=1)
            if np.any(near | inside):
                continue
        new.append(f"{ft.callout} at {fmt_pt(loc, geo.size)}")
    if new:
        revision_warn(f"make_mesh_ready: removes {len(new)} feature(s) the recorded run did not have: "
                      f"{'; '.join(new[:4])} - check", stacklevel=4)


def _connected_groups(geo: Geometry, grp: list) -> list[list]:
    """Split planned features into groups whose faces touch (one blend network each)."""
    a = geo.adjacency
    owner = {}
    for n, (_k, ft) in enumerate(grp):
        for f in ft.faces.ids:
            owner.setdefault(int(f), n)
    parent = list(range(len(grp)))

    def root(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for f, n in owner.items():
        for b in a.pair_b[a.pairs_of(f)].tolist():
            m_ = owner.get(int(b))
            if m_ is not None and root(m_) != root(n):
                parent[root(m_)] = root(n)
    out: dict[int, list] = {}
    for n, item in enumerate(grp):
        out.setdefault(root(n), []).append(item)
    return list(out.values())


def _remove_in_groups(geo: Geometry, todo: list, refused: list):
    """Remove the planned features: all at once if OCC manages; otherwise the group is halved and the
    halves removed one after the other (on the result of the previous one), down to single features
    that cannot be removed - those are refused with OCC's reason (a time-out says so). The steps are
    composed into one result. Returns (ImprintResult or None, the features removed)."""
    import time as _time

    saved = (_ops.OCC_TIMEOUT, _ops.OCC_TIME_MAX)
    pre = _redrill_breaks(geo, todo)  # edge breaks at hole rims: re-drill the plain bore (linear time)
    if pre is not None:
        res0, done0, rest = pre
        if not rest:
            return res0, done0
        moved = [(k, ft, res0.maps["face"].forward(ft.faces.ids)[0]) for k, ft in rest]
        rest2 = [(k, _Feature_on(res0.geometry, ft, ids)) for k, ft, ids in moved if len(ids)]
        done0 += [(k, ft) for k, ft, ids in moved if not len(ids)]
        try:
            res1, done1 = _remove_queue(res0.geometry, [rest2], refused, saved, _time)
        finally:
            _ops.OCC_TIMEOUT, _ops.OCC_TIME_MAX = saved
        if res1 is None:
            return res0, done0
        maps = {k: res0.maps[k].compose(res1.maps[k]) for k in res0.maps}
        rep = {"faces": f"{geo.n_faces} -> {res1.geometry.n_faces}",
               "volume_change": float(res1.geometry.volume() - geo.volume()),
               "method": " + ".join(dict.fromkeys([res0.report["method"], res1.report.get("method", "occ")]))}
        by_id = {id(ft2): (k, ft) for (k, ft), (_k2, ft2) in zip(
            [(k, ft) for k, ft, ids in moved if len(ids)], rest2, strict=True)}
        done1 = [by_id.get(id(ft2), (k2, ft2)) for k2, ft2 in done1]
        return _ops.ImprintResult(res1.geometry, maps, {}, rep), done0 + done1
    queue = [list(todo)]
    try:
        return _remove_queue(geo, queue, refused, saved, _time)
    finally:
        _ops.OCC_TIMEOUT, _ops.OCC_TIME_MAX = saved


def _remove_with_retry(geo: Geometry, todo: list, refused: list):
    """:func:`_remove_in_groups`, then one more try for what it refused, on the part without the rest (a
    feature OCC could not remove next to a fillet often goes once the fillet is gone)."""
    res, done = _remove_in_groups(geo, todo, refused)
    if not refused or res is None:
        return res, done
    fm = res.maps["face"]
    again, back = [], {}
    for k, ft, why in refused:
        ids = fm.forward(ft.faces.ids)[0]
        if len(ids):
            ft2 = _Feature_on(res.geometry, ft, ids)
            again.append((k, ft2))
            back[id(ft2)] = (k, ft, why)
    if not again:
        return res, done
    ref2: list = []
    res2, done2 = _remove_in_groups(res.geometry, again, ref2)
    if res2 is None or not done2:
        return res, done
    maps = {k_: res.maps[k_].compose(res2.maps[k_]) for k_ in res.maps}
    rep = dict(res2.report, faces=f"{geo.n_faces} -> {res2.geometry.n_faces}",
               volume_change=float(res2.geometry.volume() - geo.volume()),
               method=" + ".join(dict.fromkeys([res.report.get("method", "occ"), res2.report.get("method", "occ")])))
    gone = {id(ft2) for _k, ft2 in done2}
    refused[:] = [back[id(ft2)] for _k, ft2 in again if id(ft2) not in gone] + [
        r for r in refused if not any(r is back[id(f2)] for _k, f2 in again)]
    done = done + [back[id(ft2)][:2] for _k, ft2 in done2 if id(ft2) in back]
    return _ops.ImprintResult(res2.geometry, maps, {}, rep), done


def _Feature_on(g: Geometry, ft, ids):
    """``ft`` re-pointed at its faces ``ids`` on geometry ``g`` (same kind and parameters)."""
    from .features import Feature

    return Feature(ft.kind, Selection(g, "face", [int(i) for i in ids], None), dict(ft.params))


def _defeature_with_redrill(geo: Geometry, faces) -> _ops.ImprintResult:
    """``defeature`` of a face selection: the hole-rim edge breaks in it are removed by re-drilling
    (as make_mesh_ready does: linear time, the same result as OCC's), the rest by the general path."""
    want = {int(f) for f in faces.ids}
    ft_ = geo.features
    items = [(k, f) for k, fl in (("chamfer", ft_.chamfers()), ("fillet", ft_.fillets())) for f in fl
             if f.faces.kind == "face" and {int(x) for x in f.faces.ids} <= want]
    pre = _redrill_breaks(geo, items) if items else None
    if pre is None:
        return _ops.defeature(geo, faces)
    res0, done, _rest = pre
    gone = {int(x) for _k, f in done for x in f.faces.ids}
    left = sorted(want - gone)
    if not left:
        res0.report["removed_faces"] = sum(1 for f in want if f in res0.maps["face"].deleted)
        return res0
    ids = sorted({int(j) for f in left for j in res0.maps["face"].forward([f])[0]})
    if not ids:
        return res0
    res1 = _ops.defeature(res0.geometry, Selection(res0.geometry, "face", ids, None))
    maps = {k: res0.maps[k].compose(res1.maps[k]) for k in res0.maps}
    rep = dict(res1.report, faces=f"{geo.n_faces} -> {res1.geometry.n_faces}",
               volume_change=float(res1.geometry.volume() - geo.volume()),
               method=f"topological (re-drilled) + {res1.report.get('method', 'occ')}",
               removed_faces=sum(1 for f in want if f in maps["face"].deleted))
    return _ops.ImprintResult(res1.geometry, maps, dict(res1.created), rep)


def _redrill_breaks(geo: Geometry, todo: list):
    """Hole-rim edge breaks (small entry/exit chamfers and rounds) in ``todo`` are removed by
    re-drilling each such hole's plain bore at its own diameter (topological fill + insertion, linear
    in the number of holes) instead of OCC's defeaturing (497 s for 1600 chamfered holes). Returns
    (result, done, rest) or None when there is nothing of that kind."""
    holes = geo.features._all_holes()
    owner = {int(f): h for h in holes for f in h.faces.ids}
    removing_holes = {id(ft) for k, ft in todo if k == "hole"}
    picked: dict[int, list] = {}
    rest = []
    for k, ft in todo:
        fs = [int(f) for f in ft.faces.ids]
        h = owner.get(fs[0]) if fs else None
        is_break = (k in ("chamfer", "fillet") and h is not None and all(owner.get(f) is h for f in fs)
                    and id(h) not in removing_holes)
        if is_break:
            picked.setdefault(id(h), [h, []])[1].append((k, ft))
        else:
            rest.append((k, ft))
    if not picked:
        return None
    by_d: dict[float, list] = {}
    for h, items in picked.values():
        r_b = float(h.params["radius"])
        rims = {int(f) for s_ in h.params.get("segments") or [] if s_["kind"] in ("cone", "torus")
                and s_.get("at_open_end") and float(s_.get("r_min", s_.get("breaks", r_b)) or r_b) <= r_b * (1 + 1e-6)
                and (s_["kind"] == "torus" or _ops._is_break(s_)) for f in s_["faces"]}
        asked = {int(f) for _k, ft in items for f in ft.faces.ids}
        # what re-drilling re-makes as it was: the main bore, and a flat or drilled bottom; everything
        # else it removes (the hole's faces outside its seat) must be asked for
        seat = set(_ops._seat_faces(h, r_b, []))
        remade = {int(f) for s_ in h.params.get("segments") or [] if (
            s_["kind"] == "cylinder" and abs(s_["radius"] - r_b) <= 1e-9 * max(1.0, r_b)) or (
            s_["kind"] in ("disk",) or (s_["kind"] == "cone" and s_.get("tip"))) for f in s_["faces"]}
        gone = {int(f) for f in h.faces.ids} - seat - remade
        if not (rims <= asked and gone <= asked) or h.params.get("bottom") in ("filleted", "ball", "other"):
            rest += items  # a rim break that is to stay (protected), or one not asked for: OCC, as asked
            continue
        by_d.setdefault(round(float(h.params["diameter"]), 9), []).append((h, items))
    cur, maps, done = geo, None, []
    for d, group in by_d.items():
        if maps is not None:  # the holes on the part as it is now
            now = {int(f): h for h in cur.features._all_holes() for f in h.faces.ids}
            hs = []
            for h, _items in group:
                img = maps["face"].forward(h.faces.ids)[0]
                h2 = now.get(int(img[0])) if len(img) else None
                if h2 is None:
                    rest += _items
                else:
                    hs.append((h2, _items))
            group = hs
        if not group:
            continue
        try:
            r = _ops.resize_holes(cur, [h for h, _i in group], d)
        except _ops.OperationError:
            rest += [it for _h, items in group for it in items]
            continue
        # re-drilling only fills edge breaks: it never removes material (beyond OCC's volume noise) -
        # if it did, something was drilled on that should not have been: OCC does those holes instead
        if r.geometry.volume() < cur.volume() - 2e-5 * abs(cur.volume()):
            rest += [it for _h, items in group for it in items]
            continue
        step_maps = r.maps
        m_all = step_maps if maps is None else {k: maps[k].compose(step_maps[k]) for k in maps}
        for _h, items in group:  # a break that survived (it sits on a seat that stays) goes to OCC
            for k, ft in items:
                left = m_all["face"].forward(ft.faces.ids)[0]
                (rest if len(left) and any(int(x) in set(m_all["face"].modified.get(int(f), []))
                                          for f in ft.faces.ids for x in left) else done).append((k, ft))
        maps, cur = m_all, r.geometry
    if maps is None:
        return None
    rep = {"faces": f"{geo.n_faces} -> {cur.n_faces}", "volume_change": float(cur.volume() - geo.volume()),
           "method": "topological (re-drilled)"}
    return _ops.ImprintResult(cur, maps, {}, rep), done, rest


def _remove_queue(geo, queue, refused, saved, _time):
    from .history import HistoryMap

    cur, maps, methods, done = geo, None, [], []
    lost_time = 0.0  # spent in OCC calls that timed out: past the budget, no more halving
    while queue:
        grp = queue.pop(0)
        ids = []
        for _k, ft in grp:
            for f in ft.faces.ids:
                img = [int(f)] if maps is None else maps["face"].modified.get(int(f), [])
                ids += img  # a face already absorbed by an earlier removal has no image: nothing to do
        ids = sorted(set(ids))
        if not ids:
            done += grp
            continue
        t0 = _time.perf_counter()
        try:
            r = _ops.defeature(cur, Selection(cur, "face", ids, None))
        except _ops.OperationError as exc:
            if isinstance(exc, _ops.OccTimeout):
                lost_time += _time.perf_counter() - t0
                if lost_time > MESH_READY_OCC_BUDGET and saved[0] is not None:
                    # past the budget: what is left gets one short try each
                    _ops.OCC_TIMEOUT, _ops.OCC_TIME_MAX = 20.0, 20.0
            if len(grp) == 1 or lost_time > MESH_READY_OCC_BUDGET:
                why = str(exc).split(";")[0]
                if len(grp) > 1:
                    why = (f"not removed: OCC's defeaturing timed out ({lost_time:.0f} s in all) on a group "
                           f"of {len(grp)} features holding these - remove them by hand or keep them")
                refused += [(k, ft, why) for k, ft in grp]
                continue
            queue[:0] = _split_group(geo, grp)
            continue
        maps = r.maps if maps is None else {k: maps[k].compose(r.maps[k]) for k in r.maps}
        methods.append(r.report.get("method", "occ"))
        cur = r.geometry
        done += grp
    if maps is None:
        return None, []
    for k in ("solid", "face", "edge", "vertex"):
        maps.setdefault(k, HistoryMap.identity(k, geo.count(k)))
    meth = methods[0] if len(set(methods)) == 1 else " + ".join(dict.fromkeys(methods))
    rep = {"faces": f"{geo.n_faces} -> {cur.n_faces}", "volume_change": float(cur.volume() - geo.volume()),
           "method": meth}
    if len(methods) > 1:
        rep["steps"] = len(methods)
    return _ops.ImprintResult(cur, maps, {}, rep), done


class SetDict(dict):
    """``model.sets``: assigning a geometry selection records its definition for revision replay."""

    def __init__(self, model):
        super().__init__()
        self._model = model

    def __setitem__(self, name, s):
        from .features import as_selection

        s = as_selection(s)
        if not isinstance(s, EntitySet):
            raise TypeError("model.sets values must be EntitySets / selections (or features)")
        s.name = name
        super().__setitem__(name, s)
        if s.kind in GEOMETRY_KINDS:
            m = self._model
            m._set_defs[name] = {"stage": m._stage, "recipe": s.recipe, "ids": s.tolist(), "kind": s.kind,
                                 "seq": m._next_seq()}

    def _set_raw(self, name, s):
        """Internal: carry a set through an operation without touching its definition."""
        super().__setitem__(name, s)


def _HM_identity(kind, n):  # noqa: N802
    from .history import HistoryMap

    return HistoryMap.identity(kind, n)


@dataclass
class OpResult:
    """What a geometry operation returns: new selections it created plus a report. With
    ``dry_run=True`` nothing is committed and ``preview`` holds the geometry it would produce."""

    name: str
    created: dict[str, Selection] = field(default_factory=dict)
    report: dict = field(default_factory=dict)
    preview: Geometry | None = None
    removed: Selection | None = None  # dry run: faces of the *current* geometry the operation removes

    @property
    def dry_run(self) -> bool:
        return self.preview is not None

    def __str__(self) -> str:
        """A short readable account: what happened, what was removed / kept / refused, what to check."""
        r = self.report
        head = f"{self.name}{' (dry run)' if self.dry_run else ''}"
        bits = [b for b in (r.get("faces") and f"faces {r['faces']}",
                            r.get("method") and f"method {r['method']}",
                            "volume_change_pct" in r and f"volume {r['volume_change_pct']:+.3g} %",
                            "seconds" in r and f"{r['seconds']:.3g} s") if b]
        lines = [head + (": " + ", ".join(bits) if bits else "")]
        for key, label in (("removed", "removed"), ("kept", "kept"), ("refused", "refused")):
            items = r.get(key) or []
            if not isinstance(items, list) or not items:
                continue
            counts: dict[str, int] = {}
            for x in items:
                c = x.get("callout", str(x)) if isinstance(x, dict) else str(x)
                if isinstance(x, dict) and x.get("reason") and key != "removed":
                    why = x["reason"] if len(x["reason"]) <= 90 else x["reason"][:90].rsplit(" ", 1)[0] + " ..."
                    c += f" ({why})"
                counts[c] = counts.get(c, 0) + 1
            shown = [f"{n}x {c}" if n > 1 else c for c, n in list(counts.items())[:8]]
            more = f" ... {len(counts) - 8} more kinds" if len(counts) > 8 else ""
            lines.append(f"  {label} {len(items)}: " + "; ".join(shown) + more)
        for k in ("attention", "notes"):
            for x in r.get(k) or []:
                lines.append(f"  ! {x}")
        if r.get("patches_affected"):
            lines.append(f"  patches changed: {', '.join(r['patches_affected'])}")
        for name, sel in self.created.items():
            lines.append(f"  .{name}: {len(sel)} new {sel.kind}(s)")
        return "\n".join(lines)

    def __repr__(self) -> str:
        return f"<OpResult {self.name}{' dry run' if self.dry_run else ''}: {self.report.get('faces', '')}>"

    def show(self, screenshot=None, what: str = "removed", **kw):
        """Dry run: ``what="removed"`` shows the current part with everything the operation would remove
        highlighted; ``"preview"`` shows the resulting geometry (new faces highlighted)."""
        from ..viz.viewer import show

        if self.preview is None:
            raise ValueError("nothing to preview: run the operation with dry_run=True")
        if what == "removed" and self.removed is not None and len(self.removed):
            g = self.removed.geometry
            a, ids = g.adjacency, set(self.removed.tolist())
            marks, seen = [], set()
            for f in sorted(ids):  # one marker per removed region, so tiny features are found too
                if f in seen:
                    continue
                reg, stack = [], [f]
                seen.add(f)
                while stack:
                    x = stack.pop()
                    reg.append(x)
                    for y in a.pair_b[a.pairs_of(x)].tolist():
                        if y in ids and y not in seen:
                            seen.add(y)
                            stack.append(y)
                ar = g.face_table.area[np.asarray(reg) - 1]
                marks.append((g.face_table.centroid[np.asarray(reg) - 1] * ar[:, None]).sum(axis=0) / ar.sum())
            kw.setdefault("mark", np.array(marks))
            return show(g, highlight=self.removed, screenshot=screenshot, **kw)
        hl = [s for s in self.created.values() if len(s)]
        return show(self.preview, highlight=hl or None, screenshot=screenshot, **kw)

    def __getattr__(self, item):
        created = self.__dict__.get("created", {})
        if item in created:
            return created[item]
        raise AttributeError(item)


@dataclass
class AttributeStore:
    """Per-entity attributes (thickness, mesh size, ...) carried through geometry operations."""

    data: dict[str, tuple[str, dict[int, object], bool]] = field(default_factory=dict)
    # replayable assignments: name, kind, recipe, ids at definition, value, stage, inherit
    assigns: list[dict] = field(default_factory=list)
    model: object = None

    def set(self, name: str, selection: EntitySet, value, inherit_generated: bool = False):
        kind, vals, inh = self.data.get(name, (selection.kind, {}, inherit_generated))
        if kind != selection.kind:
            raise TypeError(f"attribute {name!r} is defined on {kind}s")
        for i in selection:
            vals[int(i)] = value
        self.data[name] = (kind, vals, inherit_generated or inh)
        stage = getattr(self.model, "_stage", 0)
        seq = self.model._next_seq() if self.model is not None else len(self.assigns) + 1
        self.assigns.append({"name": name, "kind": selection.kind, "recipe": selection.recipe,
                             "ids": [int(i) for i in selection], "value": value, "stage": stage,
                             "inherit": inherit_generated, "seq": seq})

    def get(self, name: str, entity_id: int, default=None):
        return self.data[name][1].get(int(entity_id), default)

    def values(self, name: str) -> dict[int, object]:
        return dict(self.data[name][1])

    def _carry(self, maps: dict[str, HistoryMap], report_conflicts: bool = False):
        lost, conflicts = [], []
        for name, (kind, vals, inh) in list(self.data.items()):
            hm = maps[kind]
            new: dict[int, object] = {}
            for i, v in vals.items():
                imgs = hm.images(i, include_generated=inh)
                if not imgs:
                    lost.append(f"{name}@{kind}{i}")
                for j in imgs:
                    if j in new and new[j] != v:
                        conflicts.append(f"{name}@{kind}{j}")
                    new[j] = v
            self.data[name] = (kind, new, inh)
        return (lost, conflicts) if report_conflicts else lost + [f"{c} (conflict)" for c in conflicts]


def _timed(fn):
    """Log every model operation with its duration (logger ``gusset.ops``, INFO; the record carries
    ``op``, ``seconds`` and ``model`` attributes) and put ``seconds`` into an OpResult's report."""
    import functools
    import logging
    import time

    log = logging.getLogger("gusset.ops")

    @functools.wraps(fn)
    def wrapper(self, *args, **kwargs):
        t0 = time.perf_counter()
        try:
            res = fn(self, *args, **kwargs)
        except Exception as exc:
            dt = time.perf_counter() - t0
            why = (str(exc).splitlines() or [repr(exc)])[0]  # (an exception may have no message)
            log.warning("%s.%s failed after %.3f s: %s", self.name, fn.__name__, dt, why,
                        extra={"op": fn.__name__, "seconds": dt, "model": self.name, "failed": True})
            raise
        dt = time.perf_counter() - t0
        rep = getattr(res, "report", None)
        if isinstance(rep, dict):
            rep["seconds"] = round(dt, 4)
        log.info("%s.%s %.3f s%s", self.name, fn.__name__, dt,
                 f" ({rep.get('faces', '')})" if isinstance(rep, dict) and rep.get("faces") else "",
                 extra={"op": fn.__name__, "seconds": dt, "model": self.name, "failed": False})
        return res

    return wrapper


class Model:
    def __init__(self, name: str = "model", units: str | UnitSystem = "mm-t-s"):
        self.name = name
        self.units = get_system(units)
        self.geometry: Geometry | None = None
        self.mesh: Mesh | None = None
        self._seq = 0
        self._set_defs: dict[str, dict] = {}
        self._mesh_call: dict | None = None
        self.sets: SetDict = SetDict(self)
        self.cs = CSRegistry()
        self.fields: dict[str, Field] = {}
        self.history = OpHistory()
        self.meta: dict[str, Any] = {"gusset_api": API_VERSION}
        self.patches = PatchRegistry(self, "face")
        self.domains = PatchRegistry(self, "solid")
        self.attributes = AttributeStore(model=self)
        self.materials = MaterialRegistry(self)
        self._stage = 0  # geometry operations applied since the last import
        self._stages: list[Geometry] = []  # geometry after each stage (index = stage)
        self._ops: list[dict] = []  # replayable log of geometry operations
        self._created: dict[int, dict[str, np.ndarray]] = {}  # stage -> role -> new ids

    # ---- geometry -----------------------------------------------------------------
    @_timed
    def import_cad(self, src, name: str | None = None) -> Geometry:
        """Import STEP/BREP/OCC/build123d geometry, scaled into model length units."""
        g = Geometry.from_any(src, name)
        factor = float(ureg().Quantity(1.0, g.length_unit).to(self.units.length).magnitude)
        if abs(factor - 1.0) > 1e-12:
            g = g.scaled(factor, self.units.length)
        else:
            g.length_unit = self.units.length
        rev_in = self.geometry.revision if self.geometry is not None else None
        g.revision = 0 if rev_in is None else rev_in + 1
        cleared = self._clear_derived(sets=True)
        self.geometry = g
        self._stage, self._stages, self._ops, self._created = 0, [g], [], {}
        self.patches = PatchRegistry(self, "face")
        self.domains = PatchRegistry(self, "solid")
        self.attributes = AttributeStore(model=self)
        self._set_defs = {}
        self.history.record(Operation(
            "import_cad",
            {"source": str(src) if isinstance(src, (str, Path)) else type(src).__name__,
             "scale": factor},
            rev_in, g.revision, report={**g.summary(), **({"cleared": cleared} if cleared else {})}))
        return g

    def _clear_derived(self, sets: bool = False) -> list[str]:
        """Drop data tied to the previous geometry/mesh (mesh, mesh sets, fields)."""
        cleared = []
        if self.mesh is not None:
            self.mesh = None
            cleared.append("mesh")
        mesh_sets = [n for n, s in self.sets.items() if s.kind in ("node", "element")]
        geo_sets = [n for n, s in self.sets.items() if s.kind in GEOMETRY_KINDS] if sets else []
        for n in mesh_sets + geo_sets:
            del self.sets[n]
        if mesh_sets or geo_sets:
            cleared.append(f"sets {mesh_sets + geo_sets}")
        if self.fields:
            cleared.append(f"fields {list(self.fields)}")
            self.fields.clear()
        return cleared

    def _require_geometry(self) -> Geometry:
        if self.geometry is None:
            raise RuntimeError("model has no geometry; call import_cad() first")
        return self.geometry

    # ---- geometry operations (each produces a new revision) ----------------------------
    def _current(self, sel: EntitySet | None, kind: str | None = None) -> Selection | None:
        if sel is None:
            return None
        from .features import Feature, FeatureList

        if isinstance(sel, Feature | FeatureList):  # one feature or a list of them: their faces / edges
            sel = sel.faces if not (isinstance(sel, FeatureList) and sel.entity == "edge") else sel.edges
        geo = self._require_geometry()
        if sel.owner is not None and sel.owner is not geo:
            raise ValueError("selection refers to an older geometry revision; re-select or use "
                             "a patch name (patches are carried forward automatically)")
        if kind is not None and sel.kind != kind:
            raise TypeError(f"expected a {kind} selection, got {sel.kind}")
        if isinstance(sel, Selection):
            return sel
        return Selection(geo, sel.kind, sel.ids, sel.recipe)

    def _ref(self, sel: Selection | None) -> dict | None:
        if sel is None:
            return None
        return {"kind": sel.kind, "recipe": sel.recipe, "ids": sel.tolist(), "stage": self._stage}

    def _patch_ref(self, sel) -> dict | None:
        """A selection that is a patch as it stands is recorded as that patch (a replay and a script
        then use the patch as it is on the revision, with its own checks)."""
        r = self._ref(sel)
        name = getattr(sel, "name", None)
        if r is not None and name and name in self.patches._p and sel.kind == "face" \
                and set(map(int, self.patches[name].ids)) == set(map(int, sel.ids)):
            r["patch"] = name
        return r

    def _patch_impact(self, res: _ops.ImprintResult) -> dict[str, dict]:
        """Patches (and domains) that would lose entities, or whose face area would change by more
        than 1 % (a filled hole turns a washer ring into a disc), through this operation."""
        out = {}
        old = self._require_geometry()
        for reg, prefix in ((self.patches, ""), (self.domains, "domain:")):
            hm = res.maps.get(reg.kind)
            if hm is None:
                continue
            for name, p in reg._p.items():
                ids, lost = hm.forward(p.selection.ids)
                entry = {}
                if len(lost):
                    entry = {"lost": int(len(lost)), "of": int(len(p.selection)),
                             "left": int(len(ids)), "lost_ids": lost[:20].tolist()}
                if reg.kind == "face" and len(ids) and len(p.selection):
                    a0 = float(old.face_table.area[p.selection.ids - 1].sum())
                    a1 = float(res.geometry.face_table.area[np.asarray(ids) - 1].sum())
                    if a0 > 0 and abs(a1 / a0 - 1) > 0.01:
                        entry["area_change_pct"] = round(100 * (a1 / a0 - 1), 2)
                if entry:
                    entry.setdefault("lost", 0)
                    entry.setdefault("of", int(len(p.selection)))
                    entry.setdefault("left", int(len(ids)))
                    out[prefix + name] = entry
        return out

    def _commit(self, res: _ops.ImprintResult, op_name: str, params: dict, log: dict, *,
                on_patch: str = "warn", dry_run: bool = False) -> OpResult:
        import warnings

        if on_patch not in ("warn", "refuse", "drop"):
            raise ValueError("on_patch must be 'warn', 'refuse' or 'drop'")
        impact = self._patch_impact(res)
        if impact:
            res.report["patches_affected"] = impact

            def say(n, v):
                parts = []
                if v["lost"]:
                    parts.append(f"loses {v['lost']} of {v['of']} faces" + (" (emptied)" if not v["left"] else ""))
                if "area_change_pct" in v:
                    parts.append(f"area {v['area_change_pct']:+.1f} %")
                return f"patch {n!r} " + ", ".join(parts)

            text = "; ".join(say(n, v) for n, v in impact.items())
            if on_patch == "refuse" and not dry_run:
                raise _ops.OperationError(f"{op_name} would remove entities of patches: {text}; nothing was "
                                          "changed (keep those features, or pass on_patch='warn'/'drop')")
            if on_patch == "warn" and not dry_run:
                warnings.warn(f"{op_name}: {text}", stacklevel=3)
        if dry_run:
            rep = dict(res.report, dry_run=True)
            old_geo = self._require_geometry()
            gone = sorted(res.maps["face"].deleted) if "face" in res.maps else []
            return OpResult(op_name, {k: Selection(res.geometry, "face", v, None) for k, v in res.created.items()},
                            rep, preview=res.geometry, removed=Selection(old_geo, "face", gone, None))
        log = dict(log, on_patch=on_patch,  # what it did to patches: a script run says if that differs
                   impact={n: [int(v["lost"]), int(v["left"])] for n, v in (impact or {}).items()})
        old = self._require_geometry()
        new = res.geometry
        new.revision = old.revision + 1
        exp = getattr(self, "_replay_impact", None)  # (a replay: what the recorded run did to them is expected)
        self.patches._carry(new, res.maps, op_name,
                            None if exp is None else {k: v for k, v in exp.items() if not k.startswith("domain:")})
        self.domains._carry(new, res.maps, op_name,
                            None if exp is None else {k[7:]: v for k, v in exp.items() if k.startswith("domain:")})
        lost_sets = []
        for name, s in list(self.sets.items()):
            if s.kind in GEOMETRY_KINDS:
                ids, lost = res.maps[s.kind].forward(s.ids)
                if len(lost):
                    lost_sets.append(f"{name}: {len(lost)} lost")
                self.sets._set_raw(name, Selection(new, s.kind, ids, None, name))
        lost_attrs = self.attributes._carry(res.maps)
        cleared = self._clear_derived()
        self.geometry = new
        self._stage += 1
        self._stages.append(new)
        self._ops.append(log)
        self._created[self._stage] = {k: np.asarray(v, np.int64) for k, v in res.created.items()}
        report = dict(res.report)
        if lost_sets:
            report["sets_lost_entities"] = lost_sets
        if lost_attrs:
            report["attributes_lost"] = lost_attrs[:50]
        if cleared:
            report["cleared"] = cleared
        self.history.record(Operation(op_name, params, old.revision, new.revision, res.maps, report))
        created = {k: Selection(new, "face", v, ["created", self._stage, k])
                   for k, v in res.created.items()}
        return OpResult(op_name, created, report)

    @_timed
    def imprint_washers(self, holes: EntitySet, outer_radius=None, ratio: float | None = None,
                        on: EntitySet | None = None) -> OpResult:
        """Imprint washer circles around holes; returns ``OpResult`` with ``.washers``. ``holes``:
        bore faces, or a hole FeatureList (``m.features.holes(diameter="9 mm")``) - then the main
        bore of each hole is used."""
        from .features import FeatureList, bores_of_selection

        if isinstance(holes, FeatureList):
            holes = holes.faces
        holes = self._current(holes, "face")
        ft = self.geometry.face_table
        if any(ft.type[int(f) - 1] != "cylinder" for f in holes.ids):  # whole holes given: use their bores
            holes = bores_of_selection(holes)
        on = self._current(on, "face")
        R = None if outer_radius is None else self.units.to_model(outer_radius, "length")
        log = {"op": "imprint_washers", "holes": self._ref(holes), "outer_radius": R,
               "ratio": ratio, "on": self._ref(on)}
        if not len(holes):  # (a picked hole gone on a revision): recorded no-op, as fill_holes does
            return self._nothing("imprint_washers", {"holes": holes.to_code(), "outer_radius": R, "ratio": ratio},
                                 log, holes.to_code(), dry_run=False, created=("washers",))
        res = _ops.imprint_washers(self.geometry, holes, R, ratio, on)
        return self._commit(res, "imprint_washers",
                            {"holes": holes.to_code(), "outer_radius": R, "ratio": ratio}, log)

    @_timed
    def imprint_pad(self, face: EntitySet, center, size=None, radius=None, x_dir=None,
                    normal=None, *, snap: bool = False) -> OpResult:
        """Imprint a rectangular/circular pad outline; returns ``OpResult`` with ``.pad``. ``snap``
        (replays and generated scripts): a recorded centre that is off the re-found face - the plate was
        made thicker or thinner - is put on the face at its nearest point (said in the report)."""
        face = self._current(face, "face")
        L = self.units
        size_m = None if size is None else tuple(L.to_model(s, "length") for s in size)
        r_m = None if radius is None else L.to_model(radius, "length")
        c = [L.to_model(v, "length") for v in center]
        moved = None
        if snap and len(face):
            d, q = _ops._closest_on_faces(self.geometry, face.ids, c)
            if q is not None and 1e-6 * max(self.geometry.size, 1.0) < d <= 0.5 * self.geometry.size:
                moved = (d, [float(x) for x in q])
                c = moved[1]
        res = _ops.imprint_pad(self.geometry, face, c, size_m, r_m, x_dir, normal)
        if moved is not None:
            res.report.setdefault("notes", []).append(
                f"pad centre put on the face, {moved[0]:.4g} from where it was recorded (the face moved)")
        log = {"op": "imprint_pad", "face": self._ref(face), "center": c, "size": size_m,
               "radius": r_m, "x_dir": None if x_dir is None else list(map(float, x_dir)),
               "normal": None if normal is None else list(map(float, normal))}
        return self._commit(res, "imprint_pad", {"face": face.to_code(), "center": c, "size": size_m,
                                                 "radius": r_m}, log)

    @_timed
    def glue(self, tolerance=None) -> OpResult:
        """Share interface faces between touching solids so meshes are conformal."""
        tol = None if tolerance is None else self.units.to_model(tolerance, "length")
        res = _ops.glue(self._require_geometry(), tol)
        log = {"op": "glue", "tolerance": tol}
        return self._commit(res, "glue", {"tolerance": tol}, log)

    @property
    def features(self):
        """Feature recognisers of the *current* geometry (``m.features.holes()``): never stale."""
        return self._require_geometry().features

    @_timed
    def defeature(self, faces: EntitySet, *, on_patch: str = "warn", dry_run: bool = False,
                  was_removed=None) -> OpResult:
        """Remove faces (fillets, chamfers, holes, bosses, steps...) and close the gap by extending the
        neighbours. Patches/sets/attributes on the remaining faces are carried; refused if any face
        cannot be removed. ``m.defeature(m.features.fillets(max_radius="2 mm").faces)``

        ``on_patch``: what to do when faces of a patch would disappear - ``"warn"`` (default; listed in
        the report), ``"refuse"`` (raise, nothing changed) or ``"drop"`` (report only).
        ``dry_run``: compute and report without changing the model (``result.preview`` = geometry).
        ``was_removed`` (replays and generated scripts of a query such as ``fillets(max_radius=2.5)``): the
        features the recorded run removed, so one the query no longer takes - or a new one it takes - is said."""
        from .features import FeatureList

        if isinstance(faces, FeatureList):
            faces = faces.faces
        faces = self._current(faces, "face")
        log = {"op": "defeature", "faces": self._ref(faces)}
        kinds = _feature_kinds(faces.recipe)
        if kinds:  # a query: what it took, so a revision where it takes other features is said
            log["removed_at"] = _rows_taken(self.geometry, kinds, faces.ids)
        said = False
        if was_removed is not None and kinds:
            said = _check_no_longer(self.geometry, "defeature", faces.ids, was_removed)
            said = _check_now_takes(self.geometry, "defeature", kinds, faces.ids, was_removed) or said
        if not len(faces):
            return self._nothing("defeature", {"faces": faces.to_code()}, log, faces.to_code(), dry_run, quiet=said)
        res = _defeature_with_redrill(self.geometry, faces)
        n0, n1 = len(_inner_shells(self.geometry)), len(_inner_shells(res.geometry))
        if n1 > n0:  # a mouth closed over a hole or pocket: the cavity behind it is sealed inside the part
            raise _ops.OperationError(f"defeature: removing these faces seals {n1 - n0} cavity(ies) inside the part "
                                      "(a hole's mouth closed over it) - remove the whole hole with fill_holes, or "
                                      "leave those faces; nothing was changed")
        if res.report.get("notes") and not dry_run:
            import warnings

            warnings.warn(f"defeature: {'; '.join(res.report['notes'])}", stacklevel=3)
        return self._commit(res, "defeature", {"faces": faces.to_code()}, log, on_patch=on_patch, dry_run=dry_run)

    def _holes_of(self, holes) -> list:
        """Hole features touched by a face selection (or a FeatureList of holes)."""
        from .features import FeatureList

        if isinstance(holes, FeatureList):
            holes = holes.faces
        sel = self._current(holes, "face")
        want = set(sel.tolist())
        allh = self.geometry.features.holes()
        found = [h for h in allh if want & set(h.faces.tolist())]
        covered = {int(f) for h in found for f in h.faces.ids}
        stray = sorted(want - covered)
        if stray:
            raise _ops.OperationError(f"faces {stray[:10]} are not part of a recognised hole")
        if not found and want:
            raise _ops.OperationError("no recognised hole in the selection")
        return self._whole_drillings(allh, found), sel

    def _whole_drillings(self, allh, found: list) -> list:
        """``found`` with every drilling it touches complete: a segment of a drilling split by a cross hole
        (the hole chart's "Ø6 THRU (3 segments)", picked by its entry point) stands for the drilling - filling
        or re-drilling one segment would leave the rest of it open. Said when segments were added."""
        if len(found) == len(allh):
            return found
        ids = {id(h) for h in found}
        out, added = list(found), []
        for grp in allh.drillings:
            members = list(grp)
            if len(members) < 2 or not any(id(h) in ids for h in members):
                continue
            more = [h for h in members if id(h) not in ids]
            if more:
                out += more
                ids |= {id(h) for h in more}
                added.append((members, len(members) - len(more)))
        if added:
            import warnings

            from .features import _drilling

            def one(m, k):
                text, ep, _ax = _drilling(m)
                return f"{k} of the {len(m)} segments of the {text} at {fmt_pt(ep, self.geometry.size)} picked"

            txt = "; ".join(one(m, k) for m, k in added[:3])
            warnings.warn(f"holes: a pick of part of a drilling takes the whole drilling ({txt})", stacklevel=4)
        return out

    def _nothing(self, op_name: str, params: dict, log: dict, what: str, dry_run: bool,
                 created: tuple = (), quiet: bool = False) -> OpResult:
        """A rule that matched nothing on this part (revision) is a recorded no-op, not an error: the
        same recipe may match on the next revision. Warned, so a typo in a rule is noticed."""
        import warnings

        geo = self._require_geometry()
        if not quiet and not getattr(self, "_replay_gone", False):  # (a replay already said it)
            warnings.warn(f"{op_name}: {what} matched nothing - nothing changed", stacklevel=3)
        maps = {k: _HM_identity(k, geo.count(k)) for k in ("solid", "face", "edge", "vertex")}
        g2 = Geometry(geo.shape, name=geo.name, length_unit=geo.length_unit)
        res = _ops.ImprintResult(g2, maps, {k: np.empty(0, np.int64) for k in created},
                                 {"faces": f"{geo.n_faces} -> {geo.n_faces}", "volume_change": 0.0,
                                  "nothing_matched": what})
        return self._commit(res, op_name, params, log, dry_run=dry_run)

    def _anchors(self, holes) -> list[list[float]]:
        """Recorded position, own size (radius of the largest step) and main bore radius of each hole:
        [x, y, z, size, r]."""
        from .features import _anchor, _feature_scale, _main_radius

        return [[float(c) for c in _anchor(self.geometry, h)] + [float(_feature_scale(h)), _main_radius(h)]
                for h in holes]

    def _replay_holes(self, op: dict, sel, stage_xf):
        """Holes for a replayed hole op. A query (recipe) is re-evaluated as written; ids picked or
        carried through earlier operations are re-found by their recorded positions, so a hole that
        moved is never silently left out."""
        ref = op["holes"]
        rec = ref.get("recipe")
        if (rec is not None and rec[0] != "ids") or "anchors" not in op:
            return sel

        from .features import match_feature

        got, seen, gone, notes = [], set(), [], []
        for a_ in op["anchors"]:
            q = stage_xf(np.asarray(a_[:3], float))
            f, info = match_feature(self.geometry, "holes", {}, q, a_[3] if len(a_) > 3 else None,
                                    recorded_radius=a_[4] if len(a_) > 4 else None, notes=notes)
            if f is None:
                gone.append(info)
            elif id(f) not in seen:
                seen.add(id(f))
                got.append(f)
        n = len(op["anchors"])
        if gone:  # same rule and outcome as a generated script's holes_at(): skipped, warned
            revision_warn(f"{op['op']}: {len(gone)} of {n} picked hole(s) gone on this revision, skipped "
                          f"({gone[0]})", lost=True, stacklevel=3)
        if notes:
            revision_warn(f"{op['op']}: {len(notes)} of {n} picked hole(s) changed size ({notes[0]})",
                          stacklevel=3)
        # picked ids stay picked ids (with fresh anchors) when the replayed op is logged again
        return Selection(self.geometry, "face", sorted({int(f) for h in got for f in h.faces.ids}), None)

    @_timed
    def fill_holes(self, holes, *, on_patch: str = "warn", dry_run: bool = False, was_at=None) -> OpResult:
        """Remove holes (bore, counterbore, countersink, bottom) and fill them with material. A hole that
        ends in a filled bore keeps its length (it then ends at the filled bore's surface).
        ``on_patch`` / ``dry_run`` as for :meth:`defeature`; ``was_at`` (replays and generated scripts):
        the holes the recorded run filled, so a query that takes other holes now is said."""
        found, sel = self._holes_of(holes)
        log = {"op": "fill_holes", "holes": self._ref(sel), "anchors": self._anchors(found)}
        said = was_at is not None and _check_recorded_holes(self.geometry, "fill_holes", found, was_at, "filled")
        if not found:
            return self._nothing("fill_holes", {"holes": sel.to_code()}, log, sel.to_code(), dry_run, quiet=said)
        faces = Selection(self.geometry, "face", sorted({int(f) for h in found for f in h.faces.ids}), None)
        res = _ops.defeature(self.geometry, faces)
        res.report["holes"] = len(found)
        if res.report.get("notes") and not dry_run:
            import warnings

            warnings.warn(f"fill_holes: {'; '.join(res.report['notes'])}", stacklevel=3)
        return self._commit(res, "fill_holes", {"holes": sel.to_code()}, log, on_patch=on_patch, dry_run=dry_run)

    @_timed
    def resize_holes(self, holes, diameter, *, keep_seats: bool = True, on_patch: str = "warn",
                     dry_run: bool = False, was_at=None) -> OpResult:
        """Re-drill holes to ``diameter`` on the same axes (through stays through, blind keeps bore
        depth and bottom shape); a counterbore or countersink stays (only the bore changes) unless the
        new bore is as wide - then it goes, with a warning. ``keep_seats=False`` fills the seats too
        (a plain bore end to end). Returns ``OpResult`` with ``.holes`` (new faces). Works with any
        face selection touching the holes, e.g. ``geo.face_at(p).similar()``. ``was_at`` as for
        :meth:`fill_holes`."""
        found, sel = self._holes_of(holes)
        said = was_at is not None and _check_recorded_holes(self.geometry, "resize_holes", found, was_at, "resized")
        dia = float(self.units.to_model(diameter, "length"))
        if not dia > 0:
            raise ValueError(f"resize_holes: diameter must be > 0, got {diameter!r} (to remove holes use fill_holes)")
        log = {"op": "resize_holes", "holes": self._ref(sel), "diameter": dia, "anchors": self._anchors(found)}
        args = {"holes": sel.to_code(), "diameter": dia}
        if not keep_seats:
            log["keep_seats"] = False
            args["keep_seats"] = False
        if not found:
            return self._nothing("resize_holes", args, log, sel.to_code(), dry_run, quiet=said)
        res = _ops.resize_holes(self.geometry, found, dia, keep_seats=keep_seats)
        if res.report.get("notes") and not dry_run:  # what went with the old holes is said, not silent
            import warnings

            warnings.warn(f"resize_holes: {'; '.join(res.report['notes'])}", stacklevel=3)
        return self._commit(res, "resize_holes", args, log, on_patch=on_patch, dry_run=dry_run)

    def fill_seats(self, holes=None, *, on_patch: str = "warn", dry_run: bool = False) -> list[OpResult]:
        """Shell-ready holes: fill every counterbore and countersink of ``holes`` (default: all holes
        that have one) down to its own bore - one recorded ``resize_holes(..., keep_seats=False)`` per
        bore diameter, so it replays on a new revision. A midsurface then has bolt holes of the bore
        size instead of the seat's (a screw spider in a hole too big); imprint a washer on the plate
        around it (``imprint_washers``) for the spider."""
        fl = self.features.holes() if holes is None else self._holes_of(holes)[0]
        seated = [h for h in fl if h.params.get("counterbores") or h.params.get("countersink")]
        if not seated:
            import warnings

            warnings.warn("fill_seats: no counterbored or countersunk hole among the given holes", stacklevel=2)
            return []
        by_d: dict[float, list] = {}
        for h in seated:
            by_d.setdefault(round(2.0 * float(h.params["radius"]), 9), []).append(h)
        from .features import _feature_scale

        # by position - each hole's anchor and own size, as a replay re-finds it (an entry point can be as
        # near a neighbour's anchor as its own); after the first resize the geometry is new anyway
        groups = [(d, [np.asarray(h.location, float) for h in hs], [float(_feature_scale(h)) for h in hs])
                  for d, hs in sorted(by_d.items())]
        out = []
        for d, pts, szs in groups:
            fl_d = self.features.holes_at(pts, sizes=szs, diameters=[d] * len(pts))
            out.append(self.resize_holes(fl_d, d, keep_seats=False, on_patch=on_patch, dry_run=dry_run))
        return out

    @_timed
    def make_mesh_ready(self, size, *, fillets="auto", chamfers="auto", holes="auto", slots="auto",
                        steps="auto", keep: EntitySet | None = None, on_patch: str = "keep",
                        dry_run: bool = False, was_kept=None, allow_lost: bool = False,
                        was_left=None, was_removed=None) -> OpResult:
        """Defeature the part for a target element ``size`` in one recorded, replayable step.

        Each rule is ``"auto"`` (default limit for this size), a length (``holes="5 mm"``: fill holes
        smaller than 5 mm) or ``None`` (keep all of that kind). Defaults: fillets with radius and
        chamfers narrower than size/2, holes (diameter) and slots (width) below size/2, steps lower
        than size/4.
        Features touching a patch or ``keep`` stay (``on_patch="keep"``; ``"warn"``/``"drop"`` remove
        them anyway). Anything OCC cannot remove is skipped and reported, never half-removed.
        What is still small afterwards is listed in ``report["merge"]``; mesh with
        ``mesh_geometry(size, merge="auto")`` to absorb it without touching the geometry.

        The report lists removed / kept / refused features as drawing callouts, the volume change
        and the remaining blockers; ``dry_run=True`` returns it (and ``preview``) without changing
        the model.

        ``was_kept``: features the recorded run kept (``[(kind, point, size), ...]``; replays and
        generated scripts pass it). One of them that would be removed now - its protecting patch or
        ``keep`` pick no longer covers it on this revision - stops the step with a RevisionError,
        unless ``allow_lost=True`` (then it goes, with a RevisionLost warning)."""
        from . import prep

        if on_patch not in ("keep", "warn", "drop"):
            raise ValueError("on_patch must be 'keep', 'warn' or 'drop'")
        geo = self._require_geometry()
        h = float(self.units.to_model(size, "length"))
        if not (h > 0 and np.isfinite(h)):
            raise ValueError(f"make_mesh_ready: size must be a positive, finite length, got {size!r}")
        import warnings

        from .features import _short_unit

        u = _short_unit(geo.length_unit)
        if h > 0.5 * geo.size:
            warnings.warn(f"make_mesh_ready: size {h:.4g} {u} is larger than half the part ({geo.size:.4g} {u} "
                          f"diagonal) - plain numbers are model units ({u}); pass e.g. '{size} mm'", stacklevel=2)
        elif h < 1e-4 * geo.size:
            warnings.warn(f"make_mesh_ready: size {h:.4g} {u} is tiny next to the part ({geo.size:.4g} {u}) - "
                          f"nothing will be removed; plain numbers are model units ({u})", stacklevel=2)
        policy = {"fillets": fillets, "chamfers": chamfers, "holes": holes, "slots": slots, "steps": steps}
        for k, v in policy.items():
            if not (v is None or v is False or v is True or v == "auto"):
                x = float(self.units.to_model(v, "length"))
                if not x > 0:
                    raise ValueError(f"make_mesh_ready: {k}={v!r} - a limit is a positive length, 'auto' "
                                     "or None (keep all)")
                policy[k] = x
        keep = self._current(keep, "face")
        protect: dict[int, str] = {}
        if on_patch == "keep":
            for name, p in self.patches._p.items():
                for f in p.selection.ids:
                    protect.setdefault(int(f), f"patch {name!r}")
        if keep is not None:
            for f in keep.ids:
                protect.setdefault(int(f), "keep")
        with warnings.catch_warnings():  # the finders' own unit warnings name internal limits: said above
            warnings.simplefilter("ignore")
            pl = prep.plan(geo, h, policy, protect, lambda v: v)
        if was_kept:
            _check_was_kept(geo, pl.remove, was_kept, allow_lost)
        if was_left:
            _check_was_left(geo, pl.remove, was_left)
        if was_removed is not None:
            _check_was_removed(geo, pl.remove, was_removed, was_left)
            _check_no_longer(geo, "make_mesh_ready", [int(f) for _k, ft in pl.remove for f in ft.faces.ids],
                             was_removed)
        # features the rules leave in place because of their size: a revision that takes one below the
        # limit removes it - a replay says so (was_left), not only the rule (the smallest first)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            wide = {k: (v if v is None or v is False else LEFT_FACTOR * prep._limit(v, h, k, lambda x: x))
                    for k, v in policy.items()}
            pl_wide = prep.plan(geo, h, wide, protect, lambda v: v)
        taken_ = {int(f) for _k, ft in pl.remove for f in ft.faces.ids} | \
            {int(f) for _k, ft, _r in pl.kept for f in ft.faces.ids}
        left_at = sorted(([k, *[round(float(c), 9) for c in ft.location], round(float(_feature_size(ft)), 9)]
                          for k, ft in pl_wide.remove if not ({int(f) for f in ft.faces.ids} & taken_)),
                         key=lambda w: w[4])[:LEFT_MAX]
        refused = []
        todo = list(pl.remove)
        # a dry run's work is kept for the real run that follows it with the same rules on the same part
        # (preview, then commit: paid once)
        key = (id(geo), geo.revision, h, json.dumps(policy, sort_keys=True, default=str),
               tuple(sorted(protect.items())), tuple(sorted(int(f) for _k, ft in todo for f in ft.faces.ids)))
        hit = getattr(self, "_mmr_cache", None)
        if hit is not None and hit[0] == key and hit[1] is geo:
            r0, done, refused = hit[2], list(hit[3]), list(hit[4])
            res = None if r0 is None else _ops.ImprintResult(r0[0], r0[1], dict(r0[2]), dict(r0[3]))
        else:
            res, done = (_remove_with_retry(geo, todo, refused) if todo else (None, []))
            self._mmr_cache = (key, geo, None if res is None else (res.geometry, res.maps, dict(res.created),
                                                                    dict(res.report)), list(done), list(refused))
        if not dry_run:
            self._mmr_cache = None
        voids_filled, voids_left = [], []
        if res is not None:  # a sealed drilling whose ports went: filled with them (thin) or said
            res, voids_filled, voids_left = _fill_new_voids(geo, res, prep._limit(policy["holes"], h, "holes",
                                                                                   lambda v: v))
        todo = done
        removed = [{"kind": k, "callout": ft.callout, "at": [round(float(c), 6) for c in ft.location]}
                   for k, ft in todo] if res is not None else []
        removed = _as_drillings(geo, todo, removed) if res is not None else removed
        removed += [{"kind": "void", "callout": f"sealed void Ø~{D:.3g} ({V:.4g} {_short_unit(geo.length_unit)}³: "
                     "the holes into it were filled)", "at": []} for D, V in voids_filled]
        rep = {"size": h, "policy": {k: v for k, v in policy.items()},
               "removed": removed,
               "kept": [{"kind": k, "callout": ft.callout, "reason": r} for k, ft, r in pl.kept],
               "refused": [{"kind": k, "callout": ft.callout, "reason": r} for k, ft, r in refused]}
        if res is None:  # nothing to remove: an identity step keeps the recipe replayable
            from .history import HistoryMap as _HM

            maps = {k: _HM.identity(k, geo.count(k)) for k in ("solid", "face", "edge", "vertex")}
            res = _ops.ImprintResult(geo, maps, {}, {"faces": f"{geo.n_faces} -> {geo.n_faces}",
                                                     "volume_change": 0.0})
            same = True
        else:
            same = False
        rep.update({k: v for k, v in res.report.items() if k in ("faces", "volume_change", "method")})
        v0 = geo.volume()
        rep["volume_change_pct"] = 100.0 * rep.get("volume_change", 0.0) / v0 if v0 else 0.0
        after = res.geometry
        groups = prep.merge_groups(after, h)
        rep["merge"] = {"face_groups": sum(1 for k, _ in groups if k == "face"),
                        "edge_groups": sum(1 for k, _ in groups if k == "edge")}
        conc = [x["callout"] for x in removed if x["kind"] == "fillet" and "concave" in x["callout"]]
        notes = []
        if abs(rep["volume_change_pct"]) > 2.0:
            notes.append(f"volume {rep['volume_change_pct']:+.1f} % (mass and stiffness change accordingly)")
        ke = geo.features.knife_edges()
        if ke:  # a drawing error to check (not a feature the rules remove)
            notes.append(f"{len(ke)} countersink(s) go right through the part with no bore left (knife edge: "
                         f"{ke[0].callout} at {fmt_pt(ke[0].location, geo.size)}) - check the drawing")
        if voids_left:
            notes.append(f"{len(voids_left)} sealed internal void(s) left inside the part (" + ", ".join(
                f"Ø~{D:.3g}, {V:.4g}" for D, V in voids_left[:3]) + "): the holes into them were filled - "
                "they are meshed as cavities")
        if refused:
            notes.append(f"{len(refused)} feature(s) could not be removed and stay in the part (" + "; ".join(
                f"{ft.callout}" for _k, ft, _r in refused[:3]) + ") - see report['refused']")
        if conc:
            notes.append(f"{len(conc)} concave fillet(s) removed ({', '.join(sorted(set(conc))[:3])}): stresses at "
                         "those sharp corners are singular - keep them (fillets=<smaller radius>) for stress results")
        if notes:
            rep["attention"] = notes
            if not dry_run:
                warnings.warn("make_mesh_ready: " + "; ".join(notes), stacklevel=2)
        res.report = rep
        kept_by = sorted({nm for _k, _ft, r in pl.kept for nm in re.findall(r"patch '([^']+)'", r)})
        kept_at = [[k, *[round(float(c), 9) for c in ft.location], round(float(_feature_size(ft)), 9)]
                   for k, ft, _r in pl.kept]
        removed_at = [[k, *[round(float(c), 9) for c in ft.location], round(float(_feature_size(ft)), 9)]
                      for k, ft in todo][:LEFT_MAX]
        log = {"op": "make_mesh_ready", "size": h, "policy": policy, "keep": self._ref(keep),
               "patch_policy": on_patch, "kept_by": kept_by, "kept_at": kept_at, "left_at": left_at,
               "removed_at": removed_at}
        if same and not dry_run:
            res.geometry = Geometry(geo.shape, name=geo.name, length_unit=geo.length_unit)
        return self._commit(res, "make_mesh_ready", {"size": h, **policy}, log,
                            on_patch="drop" if on_patch == "drop" else "warn", dry_run=dry_run)

    @_timed
    def midsurface(self, max_thickness=None, extension=None, exclude: EntitySet | None = None, *,
                   keep_chunky=False, exclude_pairs=(), steps: str = "offset", step_reference: str = "thinnest",
                   connect: str | None = None, tangent_chains: bool = True, checks: bool = True):
        """Extract the mid-surface of a plate/shell part as a new :class:`Model` (surface geometry,
        face attributes ``thickness`` and ``offset``, materials, patches and face sets carried over).
        Returns a ``MidsurfaceResult`` with ``.model``, ``.report`` (shell/solid mass ratio per body,
        plate-likeness, chunky regions left out, steps, contacts between bodies, self-checks),
        ``.thickness_groups()`` / ``.section_groups()`` and ``.map(solid_faces)`` (oriented mid faces
        + mid edges). A solid :class:`~gusset.fem.Problem` converts in one call:
        ``problem.to_shells(result)``. The solid model is not changed.

        ``keep_chunky``: chunky pairs (bosses, standoffs: sqrt(overlap area) < 4 t) are left out and
        listed with their material in ``report["excluded_chunky"]``; True keeps them all, a face
        selection keeps those touching it. ``exclude_pairs``: pairs to leave out ((a, b) face ids,
        ``Pair``s, or a face selection). ``steps="offset"`` makes a plate with a one-sided lip, pad or
        pocket one reference plane with an ``offset`` per region (``step_reference`` "thinnest",
        "largest" or "face"); ``"ignore"`` extracts each pair alone. ``connect="merge"``: bodies that
        touch get conformal junctions at their mid planes (bonded); otherwise they stay apart and
        ``report["contacts"]`` lists where they touch. ``result.rerun(pairs=..., **options)`` re-runs
        with edited pairs or options; ``result.show(dropped=True)`` shows what was trimmed away."""
        self._require_geometry()
        L = self.units
        ex = [] if exclude is None else self._current(exclude, "face").tolist()
        tmax = None if max_thickness is None else float(L.to_model(max_thickness, "length"))
        ext = None if extension is None else float(L.to_model(extension, "length"))
        for nm, v in (("max_thickness", tmax), ("extension", ext)):
            if v is not None and not (v > 0 and np.isfinite(v)):
                raise ValueError(f"midsurface: {nm} must be a positive, finite length, got {v!r}")
        if keep_chunky not in (True, False, None) and hasattr(keep_chunky, "ids"):
            keep_chunky = self._current(keep_chunky, "face").tolist()
        if hasattr(exclude_pairs, "ids"):
            exclude_pairs = self._current(exclude_pairs, "face")
        opts = {"max_thickness": tmax, "extension": ext, "exclude": tuple(ex), "keep_chunky": keep_chunky,
                "exclude_pairs": exclude_pairs, "steps": steps, "step_reference": step_reference,
                "connect": connect, "tangent_chains": tangent_chains, "checks": checks}
        return self._midsurface_from(opts)

    def _midsurface_from(self, opts: dict):
        """Run ``midsurface.extract`` with ``opts`` and wrap the result in a mid :class:`Model`."""
        from . import midsurface as _mid

        opts = dict(opts)
        tmax, ext, ex = opts.pop("max_thickness", None), opts.pop("extension", None), opts.pop("exclude", ())
        res = _mid.extract(self._require_geometry(), tmax, ext, ex, **opts)
        return self._mid_model(res)

    def _mid_model(self, res):
        """Wrap a ``MidsurfaceResult`` in its mid :class:`Model` (``res.model``)."""
        mm = Model(f"{self.name}_mid", units=self.units)
        # pass the Geometry (it carries the model length unit): a raw shape would be taken as mm and
        # scaled into the model units a second time
        mm.import_cad(Geometry(res.geometry.shape, name=f"{self.name}_mid", length_unit=self.geometry.length_unit))
        res.geometry = mm.geometry  # the model's own copy (same shape, same ids)
        for mat in self.materials:  # same unit system: share the definitions
            mm.materials._m[mat.name] = mat
        for t, faces in res.thickness_groups().items():
            mm.attributes.set("thickness", Selection(mm.geometry, "face", faces.ids, None), float(t))
        offs: dict[float, list[int]] = {}
        for f, o in res.offset.items():
            offs.setdefault(round(float(o), 9), []).append(int(f))
        for o, faces in sorted(offs.items()):  # shell offset: material mid plane along the face normal
            mm.attributes.set("offset", Selection(mm.geometry, "face", sorted(faces), None), float(o))
        # patches and face sets come along: mid faces where they cover plate faces, mid edges where
        # they cover plate sides / hole bores (as edge sets, since patches hold faces)
        carried = {}
        for name, p in self.patches._p.items():
            mp = res.map(p.selection)
            if len(mp.faces):
                mm.patches.add(name, Selection(mm.geometry, "face", mp.faces.ids, None), role=p.role)
            if len(mp.edges):
                mm.sets[name if not len(mp.faces) else f"{name}_edges"] = Selection(
                    mm.geometry, "edge", mp.edges.ids, None)
            carried[name] = f"{len(mp.faces)} face(s), {len(mp.edges)} edge(s)"
        for name, sel in self.sets.items():
            if sel.kind == "face":
                mp = res.map(sel)
                if len(mp.faces):
                    mm.sets[name] = Selection(mm.geometry, "face", mp.faces.ids, None)
                if len(mp.edges):
                    mm.sets[f"{name}_edges"] = Selection(mm.geometry, "edge", mp.edges.ids, None)
                carried[f"set:{name}"] = f"{len(mp.faces)} face(s), {len(mp.edges)} edge(s)"
        if carried:
            res.report["carried"] = carried
        res.model = mm
        res._from_model = self
        return res

    def _check_merge_groups(self, groups) -> None:
        """Virtual-topology groups: faces or edges, connected, each entity in one group only."""
        geo = self.geometry
        a = geo.adjacency
        seen: dict[tuple[str, int], int] = {}
        for k, gr in enumerate(groups):
            if gr.kind not in ("face", "edge"):
                raise ValueError(f"merge group {k}: faces or edges only, got {gr.kind}")
            ids = [int(i) for i in gr.ids]
            for i in ids:
                if (gr.kind, i) in seen:
                    raise ValueError(f"{gr.kind} {i} is in merge groups {seen[(gr.kind, i)]} and {k}; "
                                     "each entity may be merged once")
                seen[(gr.kind, i)] = k
            if len(ids) < 2:
                continue
            idset, comp, stack = set(ids), {ids[0]}, [ids[0]]
            while stack:
                x = stack.pop()
                if gr.kind == "face":
                    nb = a.pair_b[a.pairs_of(x)].tolist()
                else:
                    vs = a.edge_vertices.row(x)
                    nb = [int(e) for v in vs for e in a.vertex_edges.row(int(v))]
                for y in nb:
                    if y in idset and y not in comp:
                        comp.add(y)
                        stack.append(y)
            if comp != idset:
                raise ValueError(f"merge group {k} is not connected ({sorted(idset - comp)[:10]} do not touch "
                                 f"the rest): merge each connected cluster in its own group")

    def _protected_edges(self) -> list[int]:
        """Edges separating faces of different patches or different face-attribute values."""
        geo = self._require_geometry()
        a = geo.adjacency
        owner = np.zeros(geo.n_faces + 1, np.int64)
        for k, p in enumerate(self.patches._p.values(), start=1):
            owner[p.selection.ids] = k
        keys = [owner]
        for kind, vals, _ in self.attributes.data.values():
            if kind == "face":
                col = np.zeros(geo.n_faces + 1, np.int64)
                uniq: dict[str, int] = {}
                for f, v in vals.items():
                    col[f] = uniq.setdefault(repr(v), len(uniq) + 1)
                keys.append(col)
        out: set[int] = set()
        for key in keys:
            diff = key[a.pair_a] != key[a.pair_b]
            out.update(a.pair_edge[diff].tolist())
        return sorted(out)

    @_timed
    def heal(self, fix: bool = True, unify: bool = True, sew: bool = False, tolerance=None,
             keep_boundaries: bool = True) -> OpResult:
        """Sew / ShapeFix / merge same-domain faces; patches are carried through the history.

        With ``keep_boundaries`` (default) faces of different patches or with different
        face-attribute values are never merged, so imprints (washers, pads) survive.
        """
        tol = None if tolerance is None else self.units.to_model(tolerance, "length")
        keep = self._protected_edges() if keep_boundaries else []
        res = _ops.heal(self._require_geometry(), fix, unify, sew, tol, keep)
        log = {"op": "heal", "fix": fix, "unify": unify, "sew": sew, "tolerance": tol,
               "keep_boundaries": keep_boundaries}
        return self._commit(res, "heal", {"fix": fix, "unify": unify, "sew": sew}, log)

    # ---- history as a script -------------------------------------------------------
    def to_script(self, cad: str | None = None) -> str:
        """The model's recorded preparation as a runnable Python script: import, every geometry
        operation, and the patches / sets / attributes at the point they were defined, with their
        selections written as the queries that made them (picked ids stay ids). Run it on the same
        or a revised CAD file: ``python prep.py part_rev_C.step``."""
        from .select import recipe_to_code

        def sel(ref):
            if ref is None:
                return "None"
            if ref.get("patch") and ref["patch"] in self.patches._p:
                return f"m.patches[{ref['patch']!r}]"
            return code(ref.get("recipe"), ref["kind"], ref["ids"], ref.get("stage"))

        def points_of(kind, ids, stage):
            """Picked ids as one interior point each, on the geometry they were picked on: a script
            must not depend on the entity order of the file it is run on."""
            g_ = self._stages[stage] if stage is not None and stage < len(self._stages) else self.geometry
            ids = np.asarray(list(map(int, ids)), np.int64)
            if kind == "face":
                return g_.face_table.point[ids - 1]
            if kind == "edge":
                return g_.edge_table.midpoint[ids - 1]
            if kind == "vertex":
                return g_.vertex_xyz[ids - 1]
            return None

        def at_many(kind, ids, stage):
            pts = points_of(kind, ids, stage)
            if pts is None:
                return None
            rec = ["at_many", kind, pts.tolist(), None]
            if kind == "face":  # what each face was (so another face at the point is not taken) and
                from .select import face_signature, is_outermost_pick  # whether it was an end face

                g_ = self._stages[stage] if stage is not None and stage < len(self._stages) else self.geometry
                n = is_outermost_pick(g_, ids)
                rec.append(None if n is None else [float(c) for c in n])
                rec.append([list(face_signature(g_, int(i))) for i in ids])
            return rec

        def by_position(recipe, stage):
            if not isinstance(recipe, list) or not recipe:
                return recipe
            if recipe[0] == "ids":
                rec = at_many(recipe[1], recipe[2], stage)
                return recipe if rec is None else rec
            return [by_position(r, stage) if isinstance(r, list) and r and isinstance(r[0], str) else r
                    for r in recipe]

        def code(recipe, kind, ids, stage=None):
            if recipe is None:
                rec = at_many(kind, ids, stage) if len(ids) else None
                if rec is None:
                    return f"geo.select({kind!r}, {list(map(int, ids))})"
                return recipe_to_code(rec, root="geo", xf="X")
            if recipe[0] == "created":
                return f"r{recipe[1]}.{recipe[2]}"
            return recipe_to_code(by_position(recipe, stage), root="geo", xf="X")

        from .features import _measure

        def expect(label, target, recipe, kind, ids, stage):
            """A query-defined patch/set is checked against what it held when recorded (a pick or a
            single feature reports itself)."""
            if recipe is None or (isinstance(recipe, list) and recipe and recipe[0] in (
                    "ids", "at_many", "created", "unassigned")):
                return ""  # (a picked feature is checked too: it re-finds itself, but may have grown)
            if recipe[0] == "at" and len(recipe) > 4 and recipe[4]:  # face_at(like=...) checks the rest itself
                return f"\nLOG.expect({label!r}, {target}, {len(ids)}, lost_only=True)"
            g_ = self._stages[stage] if stage is not None and stage < len(self._stages) else self.geometry
            ids = list(map(int, ids))
            ms = _measure(Selection(g_, kind, ids, None))
            at = ""
            if kind in ("face", "edge") and ids:
                pts = points_of(kind, ids, stage)
                full = len(pts) <= 200
                if not full:
                    pts = pts[np.linspace(0, len(pts) - 1, 200).astype(int)]
                at = ", at=X([" + ", ".join("(" + ", ".join(f"{c:.10g}" for c in q) + ")" for q in pts) + "])" + (
                    "" if full else ", all_at=False")
            return (f"\nLOG.expect({label!r}, {target}, {len(ids)}" + ("" if ms is None else f", {ms:.7g}")
                    + at + ")")

        defs: list[tuple[int, int, str]] = []  # (stage, seq, line)
        def still_lost(label, target, p):  # lost on a revision before this script was written
            if p.status == "lost" and not len(p.defined_ids):
                return f"\nLOG.expect({label!r}, {target}, 0, lost_before=True)"
            return ""

        for p in self.patches._p.values():
            defs.append((p.stage, p.seq, f"m.patches.add({p.name!r}, {code(p.recipe, 'face', p.defined_ids, p.stage)}"
                         + (f", role={p.role!r}" if p.role else "") + ")"
                         + expect(f"patch {p.name!r}", f"m.patches[{p.name!r}]", p.recipe, "face", p.defined_ids,
                                  p.stage)
                         + still_lost(f"patch {p.name!r}", f"m.patches[{p.name!r}]", p)))
        for p in self.domains._p.values():
            defs.append((p.stage, p.seq,
                         f"m.domains.add({p.name!r}, {code(p.recipe, 'solid', p.defined_ids, p.stage)})"
                         + expect(f"domain {p.name!r}", f"m.domains[{p.name!r}]", p.recipe, "solid",
                                  p.defined_ids, p.stage)))
        for name, d in self._set_defs.items():
            defs.append((d["stage"], d.get("seq", 0),
                         f"m.sets[{name!r}] = {code(d['recipe'], d['kind'], d['ids'], d['stage'])}"
                         + (expect(f"set {name!r}", f"m.sets[{name!r}]", d["recipe"], d["kind"], d["ids"],
                                   d["stage"]) if d["kind"] in ("face", "edge", "solid") else "")))
        for a in self.attributes.assigns:
            defs.append((a["stage"], a.get("seq", 0), f"m.attributes.set({a['name']!r}, "
                         f"{code(a['recipe'], a['kind'], a['ids'])}, {a['value']!r})"))
        defs.sort(key=lambda d: (d[0], d[1]))
        units = getattr(self.units, "name", None) or "mm-t-s"
        src = cad or "part.step"
        out = ["# generated by gusset Model.to_script() - the recorded preparation of this model",
               "# usage: python prep.py [revision.step] [--allow-lost]  (exit status 3: a pick was lost)",
               "import sys", "", "import gusset as gs",
               "from gusset.core.features import bores_of_selection  # noqa: F401", "",
               "LOG = gs.RevisionLog(allow_lost='--allow-lost' in sys.argv, exit=__name__ == '__main__')",
               "ARGS = [a for a in sys.argv[1:] if not a.startswith('--')]",
               f"CAD = ARGS[0] if ARGS else {str(src)!r}",
               f"m = gs.Model({self.name!r}, units={units!r})", "m.import_cad(CAD)"]
        if self._stages:  # recorded coordinates follow the part if it arrives moved (as replace_geometry)
            out += ["# the recorded part, packed (centre, inertia, size, distinctive vertices): finds it if moved",
                    f"REF = {_pack_ref(_fingerprint(self._stages[0]))!r}",
                    "X = gs.recorded_frame(m.geometry, REF)"]
        else:
            out += ["X = gs.recorded_frame(m.geometry, {})"]

        def flush(stage):
            while defs and defs[0][0] <= stage:
                out.append("geo = m.geometry")
                line = defs.pop(0)[2]
                if "select(" in line:
                    out.append("# picked ids: valid for this CAD file only (define by a query to replay on revisions)")
                out.append(line)

        flush(0)
        for k, op in enumerate(self._ops, start=1):
            out.append("geo = m.geometry")
            kind = op["op"]
            if kind == "defeature":
                wr = ""
                if op.get("removed_at") is not None:  # a query: what it removed, so other features now are said
                    out.append(f"# the {len(op['removed_at'])} features it removed (kind, x, y, z, size), packed")
                    out.append(f"removed{k} = gs.unpack_rows({_pack_rows(op['removed_at'])!r}, X)")
                    wr = f", was_removed=removed{k}"
                call = f"m.defeature({sel(op['faces'])}, on_patch={op.get('on_patch', 'warn')!r}{wr})"
            elif kind in ("fill_holes", "resize_holes"):
                ref = op["holes"]
                holes = sel(ref)
                picked = ref.get("recipe") is None or ref["recipe"][0] == "ids"
                if picked and op.get("anchors"):  # picked: re-found by position and size, like the replay
                    pts = ", ".join("(" + ", ".join(f"{c:.10g}" for c in a_[:3]) + ")" for a_ in op["anchors"])
                    kw = ""
                    if all(len(a_) > 3 for a_ in op["anchors"]):
                        kw += ", sizes=[" + ", ".join(f"{a_[3]:.10g}" for a_ in op["anchors"]) + "]"
                    if all(len(a_) > 4 and a_[4] is not None for a_ in op["anchors"]):
                        kw += ", diameters=[" + ", ".join(f"{2 * a_[4]:.10g}" for a_ in op["anchors"]) + "]"
                    holes = f"geo.features.holes_at(X([{pts}]){kw})"
                wa = ""
                if not picked and op.get("anchors"):  # a query: the holes it took, so other holes now are said
                    out.append(f"# the {len(op['anchors'])} holes the recorded run took (x, y, z, size, radius), "
                               "packed")
                    out.append(f"took{k} = gs.unpack_rows({_pack_rows([['hole', *a_] for a_ in op['anchors']])!r}, X)")
                    wa = f", was_at=took{k}"
                if kind == "fill_holes":
                    call = f"m.fill_holes({holes}, on_patch={op.get('on_patch', 'warn')!r}{wa})"
                else:
                    ks = "" if op.get("keep_seats", True) else ", keep_seats=False"
                    call = (f"m.resize_holes({holes}, {op['diameter']!r}{ks}, "
                            f"on_patch={op.get('on_patch', 'warn')!r}{wa})")
            elif kind == "make_mesh_ready":
                pol = ", ".join(f"{k_}={v!r}" for k_, v in op["policy"].items())
                keep = ""
                if op.get("keep") is not None:
                    out.append(f"keep{k} = {sel(op['keep'])}")
                    keep = f", keep=keep{k}"
                    out.append(f"LOG.protecting(m, {{}}, keep=keep{k}, n_keep={len(op['keep'].get('ids') or [])})")
                wk = ""
                if op.get("kept_at"):  # what the recorded run kept: never removed silently
                    wk = ", was_kept=[" + ", ".join(
                        f"({w[0]!r}, X(({w[1]:.10g}, {w[2]:.10g}, {w[3]:.10g})), {w[4]:.10g})" for w in op["kept_at"]
                    ) + "], allow_lost=LOG.allow_lost"
                if op.get("left_at") and len(op["left_at"]) <= 20:  # what its size rule left: removed now -> said
                    wk += ", was_left=[" + ", ".join(
                        f"({w[0]!r}, X(({w[1]:.10g}, {w[2]:.10g}, {w[3]:.10g})), {w[4]:.10g})" for w in op["left_at"]
                    ) + "]"
                elif op.get("left_at"):
                    out.append(f"# the {len(op['left_at'])} features its size rule left (kind, x, y, z, size), packed")
                    out.append(f"left{k} = gs.unpack_rows({_pack_rows(op['left_at'])!r}, X)")
                    wk += f", was_left=left{k}"
                if "removed_at" in op:  # what it removed: a feature it removes now that was not there is said
                    out.append(f"# the {len(op['removed_at'])} features it removed (kind, x, y, z, size), packed")
                    out.append(f"removed{k} = gs.unpack_rows({_pack_rows(op['removed_at'])!r}, X)")
                    wk += f", was_removed=removed{k}"
                call = (f"m.make_mesh_ready({op['size']!r}, {pol}{keep}, on_patch={op.get('patch_policy', 'keep')!r}"
                        f"{wk})")
                if op.get("kept_by") and op.get("patch_policy", "keep") == "keep":  # as the replay refuses
                    out.append(f"LOG.protecting(m, {list(op['kept_by'])!r})")
            elif kind == "imprint_washers":
                on = "" if op.get("on") is None else f", on={sel(op['on'])}"
                call = (f"m.imprint_washers({sel(op['holes'])}, outer_radius={op['outer_radius']!r}, "
                        f"ratio={op['ratio']!r}{on})")
            elif kind == "imprint_pad":
                c_ = ", ".join(f"{float(c):.10g}" for c in op["center"])  # recorded coordinates: through X

                def dir_(v):
                    return "None" if v is None else "X.dir((" + ", ".join(f"{float(c):.10g}" for c in v) + "))"

                call = (f"m.imprint_pad({sel(op['face'])}, X(({c_})), size={op['size']!r}, "
                        f"radius={op['radius']!r}, x_dir={dir_(op['x_dir'])}, normal={dir_(op.get('normal'))}, "
                        "snap=True)")
            elif kind == "glue":
                call = f"m.glue(tolerance={op['tolerance']!r})"
            elif kind == "heal":
                call = (f"m.heal(fix={op['fix']!r}, unify={op['unify']!r}, sew={op['sew']!r}, "
                        f"tolerance={op['tolerance']!r}, keep_boundaries={op['keep_boundaries']!r})")
            else:
                call = f"raise NotImplementedError({kind!r})  # not exportable yet"
            out.append(f"r{k} = {call}")
            if "impact" in op and not call.startswith("raise"):  # patches it emptied that the recorded run kept
                out.append(f"LOG.after(r{k}, {kind!r}, {dict(op['impact'])!r})")
            flush(k)
        flush(10**9)
        mc = getattr(self, "_mesh_call", None)
        if mc is not None:  # the recorded mesh, with its local sizes and merge groups
            out.append("geo = m.geometry")
            kw = [f"{k_}={mc[k_]!r}" for k_ in ("order", "dim", "element", "engine", "size_min", "size_max",
                                                 "curvature_points", "optimize", "seed", "timeout",
                                                 "min_per_circle") if k_ in mc]
            if mc.get("options"):
                kw.append(f"options={mc['options']!r}")
            if mc.get("local"):
                kw.append("local={" + ", ".join(f"{sel(ref)}: {sz!r}" for ref, sz in mc["local"]) + "}")
            if mc.get("merge") == "auto":
                kw.append("merge='auto'")
            elif mc.get("merge"):
                kw.append("merge=[" + ", ".join(sel(r) for r in mc["merge"]) + "]")
            out.append(f"mesh = m.mesh_geometry({mc['size']!r}, " + ", ".join(kw) + ")")
        out.append("LOG.finish()  # lists the revision issues; exit status 3 if a pick was lost")
        return "\n".join(out) + "\n"

    def save_script(self, path) -> Path:
        path = Path(path)
        path.write_text(self.to_script())
        return path

    # ---- CAD revision change -----------------------------------------------------------
    def _snapshot(self) -> dict:
        import copy

        regs = {}
        for reg in (self.patches, self.domains):
            regs[reg.kind] = {n: copy.copy(p) for n, p in reg._p.items()}
            for q in regs[reg.kind].values():
                q.notes, q.info = list(q.notes), list(q.info)
        return {
            "geometry": self.geometry, "stage": self._stage, "stages": list(self._stages),
            "ops": list(self._ops), "created": dict(self._created), "patches": regs,
            "sets": dict(self.sets), "attributes": copy.deepcopy(self.attributes.data),
            "assigns": list(self.attributes.assigns), "set_defs": dict(self._set_defs),
            "mesh": self.mesh, "fields": dict(self.fields), "history": list(self.history.ops),
            "mesh_call": getattr(self, "_mesh_call", None),
        }

    def _restore(self, snap: dict) -> None:
        self.geometry, self._stage = snap["geometry"], snap["stage"]
        self._stages, self._ops, self._created = snap["stages"], snap["ops"], snap["created"]
        self.patches._p, self.domains._p = snap["patches"]["face"], snap["patches"]["solid"]
        self.sets.clear()
        for k, v in snap["sets"].items():
            self.sets._set_raw(k, v)
        self.attributes.data = snap["attributes"]
        self.attributes.assigns, self._set_defs = snap["assigns"], snap["set_defs"]
        self.mesh, self.fields, self.history.ops = snap["mesh"], snap["fields"], snap["history"]
        self._mesh_call = snap.get("mesh_call")

    @_timed
    def replace_geometry(self, src, name: str | None = None, *, transform=None,
                         dry_run: bool = False, allow_lost: bool = False) -> dict[str, dict]:
        """Swap in a new CAD revision and replay all geometry operations and patch queries.

        Each patch is re-resolved at the stage where it was defined: query-defined patches
        re-run their query, picked ids are mapped geometrically. Any disagreement with the
        geometric correspondence to the old revision flags the patch (``changed``/``lost`` with
        notes) — never silently dropped or silently re-pointed. Geometry-kind named sets and
        attributes are mapped old-final -> new-final and reported the same way.

        Transactional: if an operation fails during replay, the model is restored and a
        ``RevisionError`` names the operation. ``dry_run=True`` returns the report without
        changing the model. ``transform`` (4x4) maps old coordinates into the new frame.
        A ``make_mesh_ready`` step whose protecting patches are lost on the revision refuses (the
        features they kept would silently go) unless ``allow_lost=True``.

        Returns ``{name: {"status", "notes", "info"}}`` for patches, ``domain:<name>``,
        ``set:<name>`` and ``attribute:<name>``; ``.transform`` is the 4x4 move that was found or given
        (None: the part is where it was). Coordinate systems of the model and the points and loads of FE
        problems are not turned on their own: ``model.move_cs(report.transform)`` and
        ``problem.follow_part()`` do it (a problem left in the old axes refuses to run).
        """
        if self.geometry is None:
            self.import_cad(src, name)
            return RevisionReport()
        snap = self._snapshot()
        old_bb = self.geometry.bounding_box()
        auto_T = None
        old_first = self._stages[0] if self._stages else None
        if transform is None and self._stages:  # the same part in other assembly coordinates?
            g_new = Geometry.from_any(src, name)
            src = g_new
            found = _rigid_move(self._stages[0], g_new, self.units.length)
            if found is not None:
                auto_T, share, alts = found
                transform = auto_T
        try:
            report = self._replace_geometry(src, name, transform, allow_lost)
        except Exception as exc:
            self._restore(snap)
            hint = "" if transform is not None else self._moved_hint(src, name, old_bb)
            raise RevisionError(f"revision replay failed, model unchanged: {exc}{hint}") from exc
        report = RevisionReport(report)
        if transform is not None:
            T_ = np.asarray(transform, float).reshape(4, 4)
            if not np.allclose(T_, np.eye(4), atol=1e-9):
                report.transform = T_
                user_cs = [cs.name or str(cs.id) for cs in self.cs if cs.id != 0]
                if user_cs:
                    revision_warn("replace_geometry: the part moved; coordinate system(s) "
                                  f"{', '.join(user_cs[:6])} stay in the old axes - "
                                  "model.move_cs(report.transform) takes them along", stacklevel=2)
        if auto_T is not None:
            t = "[" + ", ".join("[" + ", ".join(f"{c:.6g}" for c in row) + "]" for row in auto_T) + "]"
            for r in report.values():
                if isinstance(r, dict):
                    how = "the same part moved rigidly" if share >= 1.0 else \
                        f"the part moved rigidly and changed ({100 * share:.0f} % of its vertices fit)"
                    r.setdefault("info", []).append(f"revision: {how} - replayed with transform={t}")
                    if alts and r.get("status") != "lost":  # a guess between symmetric placements: check
                        r["status"] = "changed"
                        r.setdefault("notes", []).append(
                            f"revision: symmetric part - taken as moved by translation; {len(alts)} other "
                            "placement(s) fit too: check, or replay with transform= to choose")
                    elif share < 0.8 and r.get("status") == "ok" and r is not report.get("(mesh)"):
                        r["status"] = "changed"  # placed through a partial fit: what is on it is to check
                        r.setdefault("notes", []).append(
                            f"revision: placed on a part found moved and changed (only {100 * share:.0f} % of "
                            "its vertices fit) - check it is where it should be")
        if transform is None and any(isinstance(r, dict) and r.get("status") in ("lost", "changed")
                                     for r in report.values()):
            hint = None
            if old_first is not None:
                g_ = src if isinstance(src, Geometry) else Geometry.from_any(src, name)
                hint = _placement_hint(old_first, g_, self.units.length)
            hint = hint or self._moved_hint(src, name, old_bb)
            if hint:
                for r in report.values():
                    if isinstance(r, dict) and r.get("status") in ("lost", "changed"):
                        r["notes"].append(hint.lstrip(". "))
        rows = {k: v for k, v in report.items() if isinstance(v, dict) and k != "(mesh)"}
        lost = [k for k, v in rows.items() if v.get("status") == "lost"]
        changed = [k for k, v in rows.items() if v.get("status") == "changed" and k != "(revision)"]
        if lost or changed:  # said, not only returned: a replay in a script is not read row by row
            def names(xs):
                return ", ".join(xs[:6]) + (f" and {len(xs) - 6} more" if len(xs) > 6 else "")

            bits = ([f"{len(lost)} lost ({names(lost)})"] if lost else []) + \
                ([f"{len(changed)} changed ({names(changed)})"] if changed else [])
            moved = any("looks moved" in n_ or "the best found: transform=" in n_
                        for v in rows.values() for n_ in v.get("notes", []))
            revision_warn(f"replace_geometry{' (dry run)' if dry_run else ''}: {'; '.join(bits)} - see the "
                          "report's notes" + ("; the part looks moved: the notes list transform= candidates"
                                              if moved else ""), lost=bool(lost), stacklevel=2)
        if dry_run:
            self._restore(snap)
        return report

    def _moved_hint(self, src, name, old_bb) -> str:
        """If the new part looks like the old one translated (same bounding-box size, shifted), say
        so and how to pass the move."""
        try:
            g = Geometry.from_any(src, name)
            f = float(ureg().Quantity(1.0, g.length_unit).to(self.units.length).magnitude)
            bb = g.bounding_box() * f
        except Exception:  # noqa: BLE001 - only a hint
            return ""
        size_o, size_n = old_bb[3:] - old_bb[:3], bb[3:] - bb[:3]
        shift = 0.5 * (bb[:3] + bb[3:]) - 0.5 * (old_bb[:3] + old_bb[3:])
        L = float(np.linalg.norm(size_o))
        # only a box of the same size shifted is a hint of a move (a thicker plate shifts its box too)
        if L > 0 and np.all(np.abs(size_n - size_o) <= 1e-4 * L) and np.linalg.norm(shift) > 0.02 * L:
            t = ", ".join(f"{c:.6g}" for c in shift)
            return (f". The new part looks moved by ({t}) - if it was, replay with transform="
                    f"[[1, 0, 0, {shift[0]:.6g}], [0, 1, 0, {shift[1]:.6g}], [0, 0, 1, {shift[2]:.6g}], [0, 0, 0, 1]]")
        return ""

    def _replace_geometry(self, src, name, transform, allow_lost: bool = False) -> dict[str, dict]:
        old_stages, ops_log = list(self._stages), list(self._ops)
        old_final = self.geometry
        mesh_call = getattr(self, "_mesh_call", None) if self.mesh is not None else None
        g = Geometry.from_any(src, name)
        factor = float(ureg().Quantity(1.0, g.length_unit).to(self.units.length).magnitude)
        g = g.scaled(factor, self.units.length) if abs(factor - 1) > 1e-12 else g
        g.length_unit = self.units.length
        old_rev = self.geometry.revision
        g.revision = old_rev + 1
        regs = (self.patches, self.domains)
        pending = {r.kind: [p for p in r._p.values()] for r in regs}
        # a patch lost on an earlier revision (and not acknowledged) stays lost while it is empty
        lost_before = {(r.kind, p.name) for r in regs for p in r._p.values()
                       if p.status == "lost" and not len(p.defined_ids)}
        for r in regs:
            for p in r._p.values():
                p.status, p.notes, p.info = "ok", [], []
        # sets/attributes with a recorded definition are re-resolved at their stage, like patches;
        # legacy ones (no definition) are mapped final-to-final at the end
        geo_sets = {n: s for n, s in self.sets.items() if s.kind in GEOMETRY_KINDS}
        for n in geo_sets:
            del self.sets[n]
        set_defs = {n: d for n, d in self._set_defs.items() if n in geo_sets}
        legacy_sets = {n: s for n, s in geo_sets.items() if n not in set_defs}
        attrs = self.attributes.data
        assigns = list(self.attributes.assigns)
        assigned_names = {a["name"] for a in assigns}
        legacy_attrs = {n: v for n, v in attrs.items() if n not in assigned_names}
        self.attributes.data, self.attributes.assigns = {}, []
        self._set_defs = {}
        status_extra: dict[str, dict] = {}

        def bump(key, status, notes, info):
            row = status_extra.setdefault(key, {"status": "ok", "notes": [], "info": []})
            rank = {"ok": 0, "changed": 1, "lost": 2}
            if rank[status] > rank[row["status"]]:
                row["status"] = status
            row["notes"] += notes
            row["info"] += info
        self._clear_derived()
        self.geometry, self._stage, self._stages, self._ops, self._created = g, 0, [g], [], {}

        model = self
        match_cache: dict[int, dict] = {}

        def stage_match(stage: int) -> dict:
            # old geometry at `stage` vs the *current* new geometry at the same stage
            key = (stage, model.geometry.revision)
            if key not in match_cache:
                match_cache[key] = _ops.match_revisions(old_stages[stage], model.geometry,
                                                        transform=transform)
            return match_cache[key]

        class Ctx(ReplayContext):
            def __init__(self, stage):
                super().__init__()
                self.stage = stage

            def map_ids(self, kind, ids):
                m = stage_match(self.stage)[kind]
                new, lost = m.forward(ids)
                if kind == "face" and len(new):
                    # a picked face that merged into a face other old faces also became, and is now
                    # much bigger (an imprinted washer ring whose hole moved maps onto the whole plate
                    # face) is not the same face; a face that just grew (a thicker plate) still is
                    picked = {int(i) for i in ids}
                    images = {int(j) for j in new}
                    merged = any(images & set(map(int, js)) for o, js in m.modified.items() if int(o) not in picked)
                    a0 = float(old_stages[self.stage].face_table.area[np.asarray(ids, np.int64) - 1].sum())
                    a1 = float(model.geometry.face_table.area[np.asarray(new, np.int64) - 1].sum())
                    if merged and a0 > 0 and a1 / a0 > 3:
                        self.lost.extend(int(i) for i in ids)
                        self.area_jump = (a0, a1)
                        return np.empty(0, np.int64)
                if kind == "face" and len(lost):
                    new, lost = self._outermost_rescue(ids, new, lost)
                self.lost.extend(lost.tolist())
                self.low.extend(int(i) for i in ids if m.confidence.get(int(i), 1.0) < 1.0)
                return new

            def xf_point(self, p):
                if transform is None:
                    return p
                T = np.asarray(transform, float).reshape(4, 4)
                return (T[:3, :3] @ np.asarray(p, float) + T[:3, 3]).tolist()

            def xf_dir(self, v):
                if transform is None:
                    return v
                T = np.asarray(transform, float).reshape(4, 4)
                return (T[:3, :3] @ np.asarray(v, float)).tolist()

            def frame(self):
                return _Frame(transform)

            def old_geometry(self):
                return old_stages[self.stage]

            def _outermost_rescue(self, ids, new, lost):
                """Picked faces that were all of the part's outermost faces one way (an end face) and
                are not found: the part got longer / thicker and the face moved - take the outermost
                faces that way now (``changed``, with a note)."""
                from .select import _dir_text, _moved_text, is_outermost_pick, outermost_faces

                old_g = old_stages[self.stage]
                if not len(ids) or max(int(i) for i in ids) > old_g.n_faces:
                    return new, lost
                n = is_outermost_pick(old_g, ids)
                if n is None:
                    return new, lost
                o = outermost_faces(model.geometry, self.xf_dir(n)).ids
                if not len(o):
                    return new, lost
                a0 = float(old_g.face_table.area[np.asarray(ids, np.int64) - 1].sum())
                if float(model.geometry.face_table.area[np.asarray(o, np.int64) - 1].sum()) > 3 * a0:
                    return new, lost  # a much bigger face is outermost now: not the picked one (a boss deleted)
                n1 = np.asarray(self.xf_dir(n), float)
                h0 = float(np.asarray(self.xf_point(old_g.face_table.point[int(ids[0]) - 1]), float) @ n1)
                h1 = float(model.geometry.face_table.point[int(o[0]) - 1] @ n1)
                self.resized.append(f"{len(lost)} picked face(s) not where they were - taken as the outermost "
                                    f"face(s) facing {_dir_text(n1)}, {_moved_text(h1 - h0, model.geometry)}")
                return np.union1d(np.asarray(new, np.int64), o), np.empty(0, np.int64)

            def unassigned(self, kind):
                return (model.patches if kind == "face" else model.domains).unassigned()

            def created(self, stage, role):
                return model._created.get(stage, {}).get(role, np.empty(0, np.int64))

        def renew(recipe, kind, ids, cx):
            """A recipe's literal ids are per revision: after this replay they are the new ones."""
            from .select import recipe_uses

            if recipe is not None and recipe_uses(recipe, "ids"):
                nr = getattr(cx, "new_recipe", None)
                return nr if nr is not None and len(ids) else ["ids", kind, [int(i) for i in ids]]
            return recipe

        def redefine(stage: int):
            """Re-resolve everything defined at ``stage`` in the order the script defined it."""
            from .patches import resolve_definition

            items = []
            for r in regs:
                items += [(p.seq, "patch", r, p) for p in pending[r.kind] if p.stage == stage]
            items += [(d.get("seq", 0), "set", n, d) for n, d in set_defs.items() if d["stage"] == stage]
            items += [(a.get("seq", 0), "attr", None, a) for a in assigns if a["stage"] == stage]
            done = {r.kind: {q.name for q in pending[r.kind] if q.stage < stage} for r in regs}
            for _seq, what, a, b in sorted(items, key=lambda x: x[0]):
                if what == "patch":
                    r, p = a, b
                    r._redefine(p, self.geometry, stage_match(stage), lambda q, st=stage: Ctx(st), "revision")
                    done[r.kind].add(p.name)
                    if p.move:
                        r._apply_move(p, done[r.kind])
                elif what == "set":
                    n, d = a, b
                    cx = Ctx(stage)
                    ids, st, notes, info = resolve_definition(
                        d["kind"], d["recipe"], d["ids"], self.geometry, stage_match(stage), cx, "revision")
                    self.sets[n] = Selection(self.geometry, d["kind"], ids, renew(d["recipe"], d["kind"], ids, cx), n)
                    self._set_defs[n].update(stage=stage, seq=d.get("seq", 0))  # keep script order
                    bump(f"set:{n}", st, notes, info)
                else:
                    asg = b
                    cx = Ctx(stage)
                    ids, st, notes, info = resolve_definition(
                        asg["kind"], asg["recipe"], asg["ids"], self.geometry, stage_match(stage), cx, "revision")
                    self.attributes.set(asg["name"], Selection(self.geometry, asg["kind"], ids,
                                                               renew(asg["recipe"], asg["kind"], ids, cx)),
                                        asg["value"], asg["inherit"])
                    self.attributes.assigns[-1]["seq"] = asg.get("seq", 0)  # keep script order
                    bump(f"attribute:{asg['name']}", st, notes, info)

        def resolve(ref, stage, skip_gone: bool = False):
            if ref is None:
                return None
            if ref["recipe"] is None:
                ids, _ = stage_match(ref["stage"])[ref["kind"]].forward(ref["ids"])
                return Selection(self.geometry, ref["kind"], ids, None)
            ctx = Ctx(ref["stage"])
            ctx.skip_gone, ctx.gone = skip_gone, []
            out = replay(ref["recipe"], self.geometry, ctx)
            said = [f"the {kd} it was given moved by {dd:.4g}" for kd, dd in (getattr(ctx, "moves", []) or [])
                    if dd > 1e-6 * max(self.geometry.size, 1.0)] + list(getattr(ctx, "resized", []) or [])
            if said:  # what an operation was given (keep=, the holes to fill) moved or changed: said, as a
                key = f"(operation #{stage + 1})"  # script's feature_at says it
                row = status_extra.setdefault(key, {"status": "changed", "notes": [], "info": []})
                row["notes"] += [f"revision: {x} - check" for x in said]
                revision_warn(f"replace_geometry: operation #{stage + 1}: {'; '.join(said)} - check", stacklevel=4)
            if ctx.gone:  # holes to fill / resize that are gone: skipped, as a script's holes_at does

                self._replay_gone = True
                revision_warn(f"{len(ctx.gone)} recorded feature(s) gone on this revision, skipped ({ctx.gone[0]})",
                              lost=True, stacklevel=4)
            return out

        for r in regs:  # not valid on the new geometry until redefined
            for p in r._p.values():
                p.selection = Selection(g, r.kind, [], p.recipe, p.name)
        redefine(0)
        for k, op in enumerate(ops_log):
            self._replay_gone = False
            self._replay_impact = op.get("impact")
            try:
                if op["op"] == "imprint_washers":
                    self.imprint_washers(resolve(op["holes"], k, skip_gone=True), op["outer_radius"], op["ratio"],
                                         resolve(op["on"], k, skip_gone=True))
                elif op["op"] == "imprint_pad":  # (its centre and axes are recorded coordinates too)
                    c0 = Ctx(k)
                    self.imprint_pad(resolve(op["face"], k), c0.xf_point(op["center"]), op["size"], op["radius"],
                                     None if op["x_dir"] is None else c0.xf_dir(op["x_dir"]),
                                     None if op.get("normal") is None else c0.xf_dir(op["normal"]), snap=True)
                elif op["op"] == "heal":
                    self.heal(op["fix"], op["unify"], op["sew"], op["tolerance"],
                              op.get("keep_boundaries", True))
                elif op["op"] == "glue":
                    self.glue(op["tolerance"])
                elif op["op"] == "defeature":
                    sel = resolve(op["faces"], k)
                    if op["faces"].get("recipe") is None and len(sel) != len(op["faces"]["ids"]):
                        raise RevisionError(f"defeature: {len(op['faces']['ids'])} picked face(s) map to "
                                            f"{len(sel)} on the new revision; define them by a query "
                                            "(e.g. geo.features...) to replay")
                    wr = (None if op.get("removed_at") is None else
                          [[w[0], *Ctx(k).xf_point(w[1:4]), w[4]] for w in op["removed_at"]])
                    self.defeature(sel, on_patch=op.get("on_patch", "warn"), was_removed=wr)
                elif op["op"] in ("fill_holes", "resize_holes"):
                    sel = self._replay_holes(op, resolve(op["holes"], k, skip_gone=True), Ctx(k).xf_point)
                    rec_ = op["holes"].get("recipe")
                    wa = ([[*Ctx(k).xf_point(a_[:3]), *a_[3:]] for a_ in op["anchors"]]
                          if rec_ is not None and rec_[0] != "ids" and "anchors" in op else None)
                    if op["op"] == "fill_holes":
                        self.fill_holes(sel, on_patch=op.get("on_patch", "warn"), was_at=wa)
                    else:
                        self.resize_holes(sel, op["diameter"], keep_seats=op.get("keep_seats", True),
                                          on_patch=op.get("on_patch", "warn"), was_at=wa)
                elif op["op"] == "make_mesh_ready":
                    if op.get("patch_policy", "keep") == "keep" and not allow_lost:
                        kept_by = op.get("kept_by")  # None: recorded before this was kept - assume all
                        gone = [p.name for p in self.patches._p.values() if p.stage <= k and p.status == "lost"
                                and (kept_by is None or p.name in kept_by)]
                        if gone:  # those patches kept features in place: removing them now would be silent
                            raise RevisionError(
                                f"patch(es) {gone} protected features from make_mesh_ready and are lost on this "
                                "revision (see their notes); fix their definitions, pass transform= if the part "
                                "moved, or replay with allow_lost=True to prepare without that protection")
                    keep_ = resolve(op.get("keep"), k, skip_gone=True)
                    if getattr(self, "_replay_gone", False) and not allow_lost:
                        raise RevisionError("a feature picked with keep= is gone on this revision - the "
                                            "feature it protected would be removed; replay with allow_lost=True "
                                            "to prepare without that protection")
                    from .features import keep_verdict  # (the rule a generated script's LOG.protecting uses)

                    kv, kmsg = keep_verdict(keep_, len((op.get("keep") or {}).get("ids") or []))
                    if kv == "lost" and not allow_lost:
                        raise RevisionError(kmsg + "; replay with allow_lost=True to prepare without that protection")
                    if kv:
                        row = status_extra.setdefault(f"(operation #{k + 1})",
                                                      {"status": "ok", "notes": [], "info": []})
                        if kv == "lost" or row["status"] == "ok":
                            row["status"] = "lost" if kv == "lost" else "changed"
                        row["notes"].append(f"revision: {kmsg}")
                        revision_warn(f"replace_geometry: operation #{k + 1}: {kmsg}", lost=kv == "lost", stacklevel=3)
                    wk = [[w[0], *Ctx(k).xf_point(w[1:4]), w[4]] for w in op.get("kept_at") or []]
                    wl = [[w[0], *Ctx(k).xf_point(w[1:4]), w[4]] for w in op.get("left_at") or []]
                    wr = (None if "removed_at" not in op else
                          [[w[0], *Ctx(k).xf_point(w[1:4]), w[4]] for w in op["removed_at"]])
                    self.make_mesh_ready(op["size"], keep=keep_, on_patch=op.get("patch_policy", "keep"),
                                         was_kept=wk, allow_lost=allow_lost, was_left=wl, was_removed=wr,
                                         **op["policy"])
                else:
                    raise RevisionError(f"don't know how to replay {op['op']!r}")
            except Exception as exc:
                self._replay_gone = False
                self._replay_impact = None
                raise RevisionError(f"operation #{k + 1} {op['op']!r} failed on the new revision: {exc}") from exc
            self._replay_impact = None
            redefine(k + 1)
        self._replay_gone = False
        # legacy named sets and attributes (no recorded definition): final-to-final correspondence
        final = _ops.match_revisions(old_final, self.geometry, transform=transform)
        out_extra: dict[str, dict] = dict(status_extra)
        for n, s in legacy_sets.items():
            hm = final[s.kind]
            ids, lost = hm.forward(s.ids)
            low = [int(i) for i in s.ids if hm.confidence.get(int(i), 1.0) < 1.0]
            st, notes = "ok", []
            if len(lost):
                st = "lost" if not len(ids) else "changed"
                notes.append(f"{len(lost)} {s.kind}(s) not found in new revision")
            elif low:
                st = "changed"
                notes.append(f"{len(low)} {s.kind}(s) matched by surface support only")
            self.sets._set_raw(n, Selection(self.geometry, s.kind, ids, None, n))
            out_extra[f"set:{n}"] = {"status": st, "notes": notes, "info": []}
        legacy = AttributeStore(data=dict(legacy_attrs))
        lost_attrs, conflicts = legacy._carry(final, report_conflicts=True)
        self.attributes.data.update(legacy.data)
        for n in legacy_attrs:
            ln = [x for x in lost_attrs if x.startswith(n + "@")]
            cf = [x for x in conflicts if x.startswith(n + "@")]
            st = "ok" if not (ln or cf) else "changed"
            notes = ([f"{len(ln)} entity value(s) lost"] if ln else []) + \
                    ([f"conflicting values merged on {cf[:5]}"] if cf else [])
            out_extra[f"attribute:{n}"] = {"status": st, "notes": notes, "info": []}
        self.history.record(Operation("replace_geometry", {"source": str(src)}, old_rev,
                                      self.geometry.revision, maps=final,
                                      report={"stages_replayed": len(ops_log),
                                              "transform": None if transform is None else
                                              np.asarray(transform, float).reshape(4, 4).tolist()}))
        if old_final.n_solids != self.geometry.n_solids:

            out_extra["(revision)"] = {"status": "changed", "info": [], "notes": [
                f"the revision has {self.geometry.n_solids} solid(s), the recorded part {old_final.n_solids}"]}
            revision_warn(f"replace_geometry: {out_extra['(revision)']['notes'][0]} - check", stacklevel=3)
        if mesh_call is not None:  # the model was meshed: mesh the revision the same way
            out_extra["(mesh)"] = self._replay_mesh(mesh_call, resolve)
        if transform is not None:  # the recipes now describe the moved part: the next replay (or a
            self._move_recipes(transform)  # script written now) starts from this revision's frame
        for r in regs:
            for p in r._p.values():
                if (r.kind, p.name) in lost_before and not len(p.selection) and p.status in ("ok", "lost"):
                    p.status = "lost"  # (said first: why it is empty is older than this revision)
                    p.notes.insert(0, "revision: still empty - lost on an earlier revision (redefine it, or "
                                   "acknowledge with patches.acknowledge)")

        def row(p):
            return {"status": p.status, "notes": list(p.notes), "info": list(p.info)}

        return {**{n: row(p) for n, p in self.patches._p.items()},
                **{f"domain:{n}": row(p) for n, p in self.domains._p.items()}, **out_extra}

    def _move_recipes(self, T) -> None:
        """Re-express every recorded coordinate (patch/domain/set/attribute definitions, operation
        selections, the mesh call) in the frame moved by ``T``. New objects throughout: a dry run's
        snapshot keeps the old ones."""
        from .select import transform_recipe

        def ref(r):
            if not isinstance(r, dict) or r.get("recipe") is None:
                return r
            return dict(r, recipe=transform_recipe(r["recipe"], T))

        for reg in (self.patches, self.domains):
            for p in reg._p.values():
                if p.recipe is not None:
                    p.recipe = transform_recipe(p.recipe, T)
                    p.selection = Selection(p.selection.owner, p.selection.kind, p.selection.ids, p.recipe, p.name)
        self._set_defs = {n: (dict(d, recipe=transform_recipe(d["recipe"], T)) if d.get("recipe") else d)
                          for n, d in self._set_defs.items()}
        self.attributes.assigns = [dict(a, recipe=transform_recipe(a["recipe"], T)) if a.get("recipe") else a
                                   for a in self.attributes.assigns]
        self._ops = [{k: (ref(v) if k in ("holes", "keep", "on", "faces", "face") else v) for k, v in op.items()}
                     for op in self._ops]
        mc = getattr(self, "_mesh_call", None)
        if mc is not None:
            mc = dict(mc)
            if mc.get("local"):
                mc["local"] = [(ref(r), sz) for r, sz in mc["local"]]
            if isinstance(mc.get("merge"), list):
                mc["merge"] = [ref(r) for r in mc["merge"]]
            self._mesh_call = mc

    def _replay_mesh(self, mc: dict, resolve) -> dict:
        """Re-run the recorded mesh_geometry call on the replayed geometry (local sizes and merge groups
        re-resolved); a failure is reported, the replay still stands."""
        try:
            local = [(self.patches[ref["patch"]] if ref.get("patch") and ref["patch"] in self.patches._p
                      else resolve(ref, ref["stage"], skip_gone=True), sz) for ref, sz in mc.get("local", [])]
            local = [(sel_, sz) for sel_, sz in local if sel_ is not None and len(sel_)]
            merge = mc["merge"] if mc.get("merge") == "auto" else \
                [g_ for g_ in (resolve(r, r["stage"], skip_gone=True) for r in mc.get("merge") or []) if len(g_)]
            kw = {k: mc[k] for k in ("order", "dim", "element", "engine", "size_min", "size_max", "curvature_points",
                                     "optimize", "seed", "options", "timeout", "min_per_circle") if k in mc}
            mesh = self.mesh_geometry(mc["size"], local=local or None, merge=merge or None, **kw)
            n = sum(mesh.summary()["elements"].values())
            return {"status": "ok", "notes": [], "info": [f"re-meshed as recorded: {n} elements"]}
        except Exception as exc:  # noqa: BLE001 - the geometry replay stands; the mesh is reported
            return {"status": "lost", "info": [],
                    "notes": [f"the recorded mesh_geometry failed on this revision: {exc}"]}

    # ---- mesh ---------------------------------------------------------------------
    @_timed
    def mesh_geometry(self, size=None, order: int = 1, dim: int = 3, element: str | None = None,
                      engine: str = "gmsh", local: dict | list | None = None, *, size_min=None,
                      size_max=None, curvature_points: int | None = None, optimize: bool = True,
                      seed: int = 0, options: dict | None = None, merge: list | None = None,
                      timeout: float | None = None, min_per_circle: int | None = 6) -> Mesh:
        """Mesh the current geometry. Sizes accept units (``"2 mm"``).

        ``merge``: virtual topology — a list of face (or edge) selections, each meshed as one
        surface (curve) so slivers, small faces and short edges do not force tiny elements; the
        geometry is unchanged and elements stay associated with their original faces.
        ``merge="auto"`` builds the groups from what is too small for ``size`` (never across
        patch or attribute boundaries or sharp edges); if the engine fails with them, the part is
        meshed again without merging (warned).
        ``timeout`` (s) stops a mesher that does not finish (engines that run in a subprocess).
        ``min_per_circle`` (default 6): small round faces - holes, bosses, round fillets - get a local
        size of at least this many elements around a full turn (2πr/n, not below size/10), so a Ø2.5
        bore in a 4 mm mesh is resolved instead of failing the mesher; your own ``local`` sizes win.
        ``None`` turns it off.

        ``local`` maps selections to sizes: ``{holes: "0.5 mm"}`` or ``[(sel, size), ...]``.
        ``element`` defaults to ``"tet"`` for dim=3 and ``"tri"`` for dim<=2.
        ``options`` is a raw passthrough to the engine (e.g. gmsh option names).
        """
        geo = self._require_geometry()
        L = self.units
        auto_merge = isinstance(merge, str)
        if isinstance(merge, str):
            if merge != "auto":
                raise ValueError("merge must be a list of selections or 'auto'")
            if size is None:
                raise ValueError("merge='auto' needs a size")
            from . import prep

            merge = [Selection(geo, k, ids, None) for k, ids in
                     prep.merge_groups(geo, float(L.to_model(size, "length")), set(self._protected_edges()))]
        groups = [self._current(gr, None) for gr in (merge or [])]
        self._check_merge_groups(groups)
        h_ = float(L.to_model(size, "length")) if size is not None else 0.0
        loose = _touching_unglued(geo, 0.01 * h_)  # a gap under 1 % of the element size is a CAD gap
        if loose:
            import warnings

            eps = 1e-6 * max(geo.size, 1e-12) + 1e-9
            over = [(a, b, -d) for a, b, d in loose if d < 0]
            near = [(a, b, d) for a, b, d in loose if d >= 0]
            if over:
                pairs = ", ".join(f"{a}-{b} ({v:.3g} in common)" for a, b, v in over[:6])
                warnings.warn(f"mesh_geometry: solids {pairs} overlap - that volume is meshed (and its mass "
                              "counted) twice; fix the CAD, or m.glue() to cut them where they meet", stacklevel=2)
            if near:
                pairs = ", ".join(f"{a}-{b}" + (f" ({d:.3g} apart)" if d > eps else "") for a, b, d in near[:6])
                warnings.warn(f"mesh_geometry: solids {pairs} touch but share no faces - the mesh will not "
                              "connect them (m.glue() first - glue(tolerance=) closes a gap - or tie them in the "
                              "FE problem)", stacklevel=2)
        from .features import as_selection

        items = list(local.items()) if isinstance(local, dict) else list(local or [])
        items = [(as_selection(sel_), sz_) for sel_, sz_ in items]  # (a Feature or a FeatureList too)
        local_sizes = []
        for sel, sz in items:
            if not isinstance(sel, EntitySet) or sel.kind not in GEOMETRY_KINDS:
                raise TypeError("local sizes need geometry selections (faces, edges, vertices, solids)")
            if sel.owner is not None and sel.owner is not geo:
                raise ValueError("local-size selection refers to an older geometry revision")
            n = geo.count(sel.kind)
            if len(sel) and (sel.ids.min() < 1 or sel.ids.max() > n):
                raise ValueError(f"local-size {sel.kind} ids out of range 1..{n}")
            local_sizes.append(LocalSize(sel, L.to_model(sz, "length")))
        auto_note = None
        if min_per_circle is not None and size is not None:
            n_c = int(min_per_circle)
            if n_c < 3:
                raise ValueError("min_per_circle must be at least 3 (or None)")
            h0 = float(L.to_model(size, "length"))
            mine = {int(i) for sel, _ in items if sel.kind == "face" for i in sel.ids}
            ft = geo.face_table
            r = np.where(ft.type == "torus", ft.radius2, ft.radius).astype(float)
            round_ = np.isin(ft.type, ("cylinder", "sphere", "torus")) & np.isfinite(r) & (r > 0)
            ls = 2 * np.pi * np.where(round_, r, np.inf) / n_c
            floor = max(h0 / 10.0, float(L.to_model(size_min, "length")) if size_min is not None else 0.0)
            small = [f for f in np.flatnonzero(ls < h0).tolist() if f + 1 not in mine]
            buckets: dict[float, list[int]] = {}
            for f in small:  # a few distinct sizes: one gmsh field each
                buckets.setdefault(float(f"{max(ls[f], floor):.3g}"), []).append(f + 1)
            for sz_, fs in sorted(buckets.items()):
                local_sizes.append(LocalSize(Selection(geo, "face", fs, None), sz_))
            if small:
                auto_note = (f"{len(small)} small round face(s) meshed with at least {n_c} elements around "
                             f"(local size {min(buckets):.3g}-{max(buckets):.3g}; min_per_circle=None to turn off)")
        spec = MeshSpec(
            size=None if size is None else L.to_model(size, "length"),
            size_min=None if size_min is None else L.to_model(size_min, "length"),
            size_max=None if size_max is None else L.to_model(size_max, "length"),
            order=order, dim=dim, element=element or ("tet" if dim == 3 else "tri"),
            local=local_sizes, curvature_points=curvature_points, optimize=optimize, seed=seed,
            options=dict(options or {}), merge=groups,
        )
        spec.validate()
        eng = get_engine(engine)
        if hasattr(eng, "timeout"):
            if timeout is not None:
                eng.timeout = float(timeout)
            elif auto_merge and groups:  # an automatic merge that hangs the mesher is retried without
                eng.timeout = 300.0
        try:
            mesh = eng.mesh(geo, spec)
        except Exception as exc:  # noqa: BLE001 - only the automatic merge is retried
            if not (auto_merge and groups):
                raise
            import warnings

            why = (str(exc).splitlines() or [repr(exc)])[0]
            warnings.warn(f"meshing with {len(groups)} automatic merge group(s) failed ({why}); "
                          "meshed without merging", stacklevel=2)
            spec.merge = groups = []
            if hasattr(eng, "timeout"):
                eng.timeout = None if timeout is None else float(timeout)
            mesh = eng.mesh(geo, spec)
        mesh.geometry_revision = geo.revision
        self._clear_derived()
        self.mesh = mesh

        def q(v):  # sizes as given ("4 mm") or plain numbers, JSON-safe
            return v if v is None or isinstance(v, str | int | float) else str(v)

        self._mesh_call = {  # replayed on a new CAD revision and written by to_script()
            "size": q(size), "order": order, "dim": dim, "element": element, "engine": engine,
            "local": [[self._patch_ref(sel), q(sz)] for sel, sz in items], "size_min": q(size_min),
            "size_max": q(size_max), "curvature_points": curvature_points, "optimize": optimize, "seed": seed,
            "options": dict(options or {}), "merge": "auto" if auto_merge else [self._ref(g_) for g_ in groups],
            "timeout": timeout, "min_per_circle": min_per_circle}
        notes = []
        info = [auto_note] if auto_note else []
        if order == 2:  # engine-agnostic last resort: straighten curved elements that fold inside
            from .mesh.quality import invalid_elements, straighten

            for _ in range(3):
                bad = invalid_elements(mesh)
                if not bad:
                    break
                ids = np.concatenate(list(bad.values()))
                straighten(mesh, ids)
                notes.append(f"straightened {len(ids)} curved element(s) whose Jacobian changed sign")
        for gr in groups:  # faces/edges swallowed by a merge carry no nodes of their own
            empty = [int(i) for i in gr.ids if not len(mesh.nodes_on(gr.kind, Selection(geo, gr.kind, [i], None)))]
            if empty and auto_merge:  # automatic groups: only worth a word if something refers to them
                used = set()
                for reg in (self.patches, self.domains):
                    if reg.kind == gr.kind:
                        for p_ in reg._p.values():
                            used |= set(p_.selection.tolist())
                for s_ in self.sets.values():
                    if s_.kind == gr.kind:
                        used |= set(s_.tolist())
                empty = [i for i in empty if i in used]
            if empty:
                notes.append(f"merged {gr.kind}s {empty[:10]} have no mesh nodes of their own: loads, patches "
                             "or supports on them would apply to nothing - put those on the merged neighbours")
                import warnings as _w

                _w.warn(notes[-1], stacklevel=2)
        issues = mesh.validate()
        if issues:
            import warnings

            warnings.warn("mesh: " + "; ".join(issues), stacklevel=2)
        self.history.record(Operation(
            "mesh", {"engine": engine, "size": spec.size, "order": order, "dim": dim,
                     "element": spec.element}, geo.revision, geo.revision,
            report={**mesh.summary(), **({"issues": issues} if issues else {}),
                    **({"repairs": notes} if notes else {}), **({"refined": info} if info else {})}))
        if info:
            import logging

            logging.getLogger("gusset.mesh").info("%s: %s", self.name, info[0])
        return mesh

    # ---- sets, CS, fields -----------------------------------------------------------
    def _next_seq(self) -> int:
        self._seq += 1
        return self._seq

    def add_set(self, name: str, s: EntitySet) -> EntitySet:
        from .features import as_selection

        s = as_selection(s)
        if not isinstance(s, EntitySet):
            raise TypeError("expected an EntitySet")
        self.sets[name] = s  # SetDict records the definition
        return s

    def add_cs(self, cs: CoordinateSystem, id: int | None = None) -> CoordinateSystem:  # noqa: A002
        return self.cs.add(cs, id)

    def move_cs(self, transform, names=None) -> None:
        """Move coordinate systems (all of the model's, or ``names``) with a part that a revision moved:
        ``model.move_cs(report.transform)``."""
        T = np.asarray(transform, float).reshape(4, 4)
        want = None if names is None else {names} if isinstance(names, str | int) else set(names)
        for cs in self.cs:
            if cs.id == 0 or (want is not None and not want & {cs.id, cs.name}):
                continue
            if cs.parent is not None and cs.parent.id != 0:  # moves with its parent
                continue
            cs.origin = T[:3, :3] @ cs.origin + T[:3, 3]
            cs.axes = cs.axes @ T[:3, :3].T

    def add_field(self, f: Field) -> Field:
        self.fields[f.name] = f
        return f

    # ---- persistence --------------------------------------------------------------
    def save(self, path) -> Path:
        from .io.native import save_model

        return save_model(self, path)

    @classmethod
    def load(cls, path) -> Model:
        from .io.native import load_model

        return load_model(path)

    def summary(self) -> dict:
        return {
            "name": self.name,
            "units": self.units.name,
            "geometry": None if self.geometry is None else self.geometry.summary(),
            "mesh": None if self.mesh is None else self.mesh.summary(),
            "sets": {k: (v.kind, len(v)) for k, v in self.sets.items()},
            "cs": len(self.cs) - 1,
            "fields": list(self.fields),
            "history": self.history.describe(),
        }

    def __repr__(self) -> str:
        return f"<Model {self.name!r} units={self.units.name} geometry={self.geometry!r} mesh={self.mesh!r}>"
