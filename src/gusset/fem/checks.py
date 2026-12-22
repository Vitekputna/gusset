"""Checks run on every solution, whatever the solver: a wrong answer must be loud.

* static: force and moment equilibrium of the reactions against the applied loads (nodal,
  surface, reference-point and the consistent gravity loads), moments about the origin;
* modal, free-free: exactly six rigid-body modes.
"""

from __future__ import annotations

import warnings

import numpy as np

EQ_WARN, EQ_FAIL = 1e-5, 1e-3


class SolutionCheckError(RuntimeError):
    pass


def moment_point(fe) -> np.ndarray:
    """Moments are summed about the model's bounding-box centre (not the global origin, which can be
    metres away and would hide a moment error behind a large lever arm)."""
    return 0.5 * (fe.xyz.min(axis=0) + fe.xyz.max(axis=0)) if len(fe.xyz) else np.zeros(3)


def action_points(fe, backend: str = "calculix") -> dict[int, np.ndarray]:
    """Shell nodes whose forces, displacements and constraints act away from the node: {node: point}.

    CalculiX expands a shell into solids; what is put on (or tied to) a shell node goes to the mean of the
    expanded nodes, i.e. to the material mid-plane, ``offset`` away from the node along the normal. Where
    shells of different thickness, offset or direction meet it builds a rigid knot about the node itself, and
    there the node is the point. (Measured: an offset plate with its spiders' arms taken to these points gives
    the same solution to 7 digits as the plate drawn at its true height; with arms to the nodes an in-plane
    load was 54 % off.) Nastran's ZOFFS keeps loads and constraints at the grid: empty."""
    from . import surface

    if backend != "calculix" or not any(s.kind == "shell" and s.offset for s in fe.sections):
        return {}
    cached = fe.__dict__.get("_action_points")
    if cached is not None:
        return cached
    sec = {s.id: s for s in fe.sections}
    order = np.argsort(fe.node_ids)
    srt = fe.node_ids[order]
    nid, t, o, nrm = [], [], [], []
    for tname, _e, conn, sid in fe.blocks:
        if sec[sid].kind != "shell":
            continue
        X = fe.xyz[order[np.searchsorted(srt, conn.ravel())]].reshape(conn.shape + (3,))
        nid.append(conn.ravel())
        nrm.append(surface.normals_at_nodes(tname, X).reshape(-1, 3))
        t.append(np.full(conn.size, float(sec[sid].thickness)))
        o.append(np.full(conn.size, float(sec[sid].offset or 0.0)))
    nid, t, o, nrm = np.concatenate(nid), np.concatenate(t), np.concatenate(o), np.vstack(nrm)
    k = np.argsort(nid, kind="stable")
    nid, t, o, nrm = nid[k], t[k], o[k], nrm[k]
    ids, first = np.unique(nid, return_index=True)
    row = np.repeat(np.arange(len(ids)), np.diff(np.append(first, len(nid))))
    mean = np.add.reduceat(nrm, first, axis=0)
    mean /= np.maximum(np.linalg.norm(mean, axis=1, keepdims=True), 1e-300)
    same = (np.maximum.reduceat(t, first) - np.minimum.reduceat(t, first) <= 1e-9 * t.max()) \
        & (np.maximum.reduceat(o, first) - np.minimum.reduceat(o, first) <= 1e-9 * t.max()) \
        & (np.minimum.reduceat(np.einsum("ij,ij->i", nrm, mean[row]), first) > np.cos(np.radians(10)))
    off = o[first]
    use = np.flatnonzero(same & (off != 0))
    P = fe.xyz[order[np.searchsorted(srt, ids[use])]] + off[use, None] * mean[use]
    out = {int(n): p for n, p in zip(ids[use], P, strict=True)}
    fe.__dict__["_action_points"] = out
    return out


def _offset_mass_moment(problem, fe, acc) -> np.ndarray:
    """Moment (free vector) of the weight of offset shells acting in their material, not at the nodes."""
    from . import surface

    sec = {s.id: s for s in fe.sections}
    out = np.zeros(3)
    order = np.argsort(fe.node_ids)
    srt = fe.node_ids[order]
    for tname, _e, conn, sid in fe.blocks:
        s = sec[sid]
        if s.kind != "shell" or not s.offset or not s.material.rho:
            continue
        X = fe.xyz[order[np.searchsorted(srt, conn.ravel())]].reshape(conn.shape + (3,))
        w = surface.areas(tname, X) * s.thickness * s.material.rho
        out += np.cross((w[:, None] * surface.normals_at_centre(tname, X)).sum(axis=0) * s.offset, acc)
    return out


def applied_loads(problem, fe, st, points: dict | None = None) -> tuple[np.ndarray, np.ndarray]:
    """(F, M about ``moment_point``) of everything applied in static step ``st`` (FEData step dict).
    ``points``: where the solver lets the load of a node act (:func:`action_points`)."""
    from .body import body_force_nodal

    pos = {int(n): i for i, n in enumerate(fe.node_ids)}
    x0 = moment_point(fe)
    ref_xyz = {int(nid): np.asarray(x, float) for nid, x in fe.ref_nodes.values()}
    act = {**ref_xyz, **(points or {})}
    F, M = np.zeros(3), np.zeros(3)
    for n, v in st["nodal"].items():
        x = act.get(int(n), fe.xyz[pos[int(n)]] if int(n) in pos else x0) - x0
        F += v[:3]
        M += np.cross(x, v[:3]) + v[3:6]
    if st["gravity"]:
        acc = np.sum(np.asarray(st["gravity"], float), axis=0)
        for n, f in body_force_nodal(problem, acc).items():
            if n < 0:
                continue
            x = ref_xyz.get(n, fe.xyz[pos[n]] if n in pos else x0) - x0
            F += f
            M += np.cross(x, f)
        M += _offset_mass_moment(problem, fe, acc)
    return F, M


def equilibrium(problem, fe, st, reaction, backend: str = "") -> dict:
    """Relative force/moment imbalance of step ``st``. Moments are skipped (NaN) when the solver
    does not provide reaction moments at some constrained rotational DOF. ``backend`` tells where
    the forces of offset shell nodes act (:func:`action_points`)."""
    points = action_points(fe, backend)
    F, M = applied_loads(problem, fe, st, points)
    pos = {int(n): i for i, n in enumerate(fe.node_ids)}
    ref_xyz = {int(nid): np.asarray(x, float) for nid, x in fe.ref_nodes.values()} | points
    x0 = moment_point(fe)
    X = np.array([ref_xyz.get(int(n), fe.xyz[pos[int(n)]] if int(n) in pos else x0)
                  for n in reaction.ids]).reshape(-1, 3) - x0
    R = reaction.values[:, :3]
    Rm = reaction.values[:, 3:6] if reaction.values.shape[1] >= 6 else np.zeros_like(R)
    FR = R.sum(axis=0)
    moments_known = not np.isnan(Rm).any()
    MR = np.cross(X, R).sum(axis=0) + (Rm.sum(axis=0) if moments_known else np.full(3, np.nan))
    size = float(np.ptp(fe.xyz, axis=0).max()) if len(fe.xyz) else 1.0
    m_scale = max(np.linalg.norm(M), np.linalg.norm(F) * size, np.abs(np.cross(X, R)).sum(), 1e-300)
    known = np.isfinite(FR)  # a component the solver cannot report (NaN) is left out of the check
    f_scale = max(np.linalg.norm(F[known]), np.nansum(np.abs(R)), np.linalg.norm(M) / size, 1e-300)
    f_err = float(np.linalg.norm((F + FR)[known]) / f_scale) if known.any() else float("nan")
    moments_known = moments_known and bool(known.all())
    m_err = float(np.linalg.norm(M + MR) / m_scale) if moments_known else float("nan")
    out = {"step": st["name"], "applied_F": F, "applied_M": M, "reaction_F": FR, "reaction_M": MR,
           "force_error": f_err, "moment_error": m_err, "about": x0}
    unchecked = [c for c, k in zip("xyz", known, strict=True) if not k]
    if not moments_known:  # moment reactions the solver cannot report (CalculiX shells): not checked
        unchecked += ["Mx", "My", "Mz"]
    if unchecked:
        out["unchecked"] = unchecked
    return out


def rigid_mode_count(freqs: np.ndarray) -> int:
    f = np.abs(np.asarray(freqs, float))
    if not len(f) or f.max() == 0:
        return len(f)
    return int(np.sum(f < 1e-3 * f.max()))


def check_solution(problem, fe, results, solver: str) -> dict:
    """Run the checks, store them on ``results.checks`` and raise on a clearly wrong solution."""
    out, fails = {}, []
    for st in fe.steps:
        res = results.get(st["name"])
        if res is None:
            continue
        if st["kind"] == "static" and res.displacement is not None and len(fe.xyz):
            size = float(np.linalg.norm(np.ptp(fe.xyz, axis=0))) or 1.0
            umax = float(np.nanmax(np.linalg.norm(res.displacement.values[:, :3], axis=1)))
            if not np.isfinite(umax) or umax > size:  # linear statics: a mechanism, not a result
                fails.append(f"step {st['name']!r}: displacement {umax:.3g} exceeds the model size {size:.3g} — "
                             "mechanism (unconstrained rigid-body motion or a coupling that cannot carry the load)")
            elif umax > 0.1 * size:
                warnings.warn(f"{solver}: step {st['name']!r}: displacement {umax:.3g} is > 10 % of the model "
                              "size — check constraints; linear analysis is questionable", stacklevel=3)
        if st["kind"] == "static" and res.spc_force is not None:
            eq = equilibrium(problem, fe, st, res.spc_force, (getattr(results, "meta", {}) or {}).get("backend", ""))
            out[st["name"]] = eq
            worst = np.nanmax([eq["force_error"], eq["moment_error"]])
            if worst > EQ_FAIL:
                fails.append(f"step {st['name']!r}: reactions do not balance the applied loads "
                             f"(force {eq['force_error']:.1e}, moment {eq['moment_error']:.1e}) — "
                             "mechanism, missing constraint or a load the solver did not apply")
            elif worst > EQ_WARN:
                warnings.warn(f"{solver}: step {st['name']!r} equilibrium {worst:.1e}", stacklevel=3)
        elif st["kind"] == "modal" and res.frequencies is not None:
            n0 = rigid_mode_count(res.frequencies)
            out[st["name"]] = {"step": st["name"], "rigid_modes": n0, "free_free": not st["fix_names"]}
            if not st["fix_names"] and n0 != 6 and len(res.frequencies) > 6:
                fails.append(f"step {st['name']!r}: free-free structure gave {n0} rigid-body modes, expected 6")
    results.checks = out
    if fails:
        raise SolutionCheckError(f"{solver}: solution check failed:\n  " + "\n  ".join(fails))
    return out


def deck_meta(solver: str, version: str, decks, workdir, backend: str = "", dialect: str | None = None) -> dict:
    """Traceability block stored on ``results.meta`` (shown in the review report)."""
    import hashlib
    from importlib.metadata import PackageNotFoundError
    from importlib.metadata import version as pkg_version
    from pathlib import Path

    try:
        gv = pkg_version("gusset")
    except PackageNotFoundError:
        gv = "unknown"
    files = [{"file": str(d), "sha256": hashlib.sha256(Path(d).read_bytes()).hexdigest()[:16]} for d in decks]
    return {"solver": solver, "solver_version": version, "decks": files, "workdir": str(workdir),
            "gusset_version": gv, "backend": backend, "dialect": dialect}
