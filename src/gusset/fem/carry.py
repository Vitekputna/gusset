"""A problem defined on one geometry revision, used on a later one.

Selections hold entity ids, and ids are per revision: after an operation or a new CAD revision the same
number is another face. Everything a :class:`~gusset.fem.Problem` refers to is therefore brought to the
current revision before it is resolved onto the mesh, or refused - never read with old ids:

* a patch, domain or named set is taken as the model holds it now (its own query, checks and flags);
* another selection is followed through the operations' history maps; anything lost is an error;
* reference points, vectors and direction-dependent data are coordinates: when the revision moved the
  part, the problem says so and waits for :meth:`Problem.follow_part`.
"""

from __future__ import annotations

import numpy as np

from ..core.select import Selection, all_of
from ..core.sets import GEOMETRY_KINDS, EntitySet


class CarryError(ValueError):
    pass


def chain(model, rev: int) -> list:
    """The recorded operations that lead from geometry revision ``rev`` to the current one."""
    cur, out = int(rev), []
    now = model.geometry.revision
    while cur != now:
        steps = [op for op in model.history if op.rev_in == cur and op.rev_out is not None and op.rev_out > cur
                 and op.rev_out <= now]
        if not steps:
            raise CarryError(f"no recorded way from geometry revision {rev} to {now}")
        op = max(steps, key=lambda o: o.rev_out)  # (a CAD revision's own row spans the operations it replayed)
        if not op.maps:
            raise CarryError(f"{op.name} brought in another part" if op.name == "import_cad" else
                             f"{op.name} kept no record of what became what")
        out.append(op)
        cur = op.rev_out
    return out


def moved(model, rev: int) -> np.ndarray:
    """4x4 transform of the part between revision ``rev`` and now (identity unless a CAD revision came in
    other coordinates)."""
    T = np.eye(4)
    for op in chain(model, rev):
        t = op.report.get("transform")
        if t is not None:
            T = np.asarray(t, float).reshape(4, 4) @ T
    return T


def is_identity(T, size: float = 1.0) -> bool:
    return bool(np.allclose(T[:3, :3], np.eye(3), atol=1e-9)
                and np.linalg.norm(T[:3, 3]) <= 1e-9 * max(size, 1.0))


def _measure(geo, kind, ids) -> float:
    ids = np.asarray(ids, np.int64) - 1
    if kind == "face":
        return float(geo.face_table.area[ids].sum())
    if kind == "edge":
        return float(np.nansum(geo.edge_table.length[ids]))
    return float("nan")


def selection(model, sel: EntitySet) -> tuple[EntitySet, str | None]:
    """``sel`` on the current geometry, and a note when it is not exactly what it was."""
    geo = model.geometry
    if geo is None or sel.kind not in GEOMETRY_KINDS or sel.owner is None or sel.owner is geo:
        return sel, None
    if hasattr(sel, "flipped"):
        raise CarryError("it is a mid-surface map of an older geometry; map the solid faces again")
    kind, name = sel.kind, sel.name
    reg = {"face": model.patches, "solid": model.domains}.get(kind)
    held, what = None, ""
    if name and reg is not None and name in reg:
        held, what = reg[name], "patch" if kind == "face" else "domain"
        why = "; ".join(reg.info(name).notes[-3:])
    elif name and name in model.sets and model.sets[name].kind == kind:
        held, what, why = model.sets[name], "set", ""
    if held is not None:
        if not len(held) and len(sel):
            raise CarryError(f"{what} {name!r} holds nothing on the current geometry" + (f" ({why})" if why else ""))
        return Selection(geo, kind, held.ids, held.recipe, name), None
    if isinstance(sel.recipe, list | tuple) and list(sel.recipe) == ["all", kind]:
        return all_of(geo, kind), None
    old, ids, low = sel.owner, sel.ids, 0
    rev = getattr(old, "revision", None)
    if rev is None:
        raise CarryError("its geometry carries no revision number")
    for op in chain(model, rev):
        hm = op.maps.get(kind)
        if hm is None:
            raise CarryError(f"{op.name} kept no record for {kind}s")
        low += sum(hm.confidence.get(int(i), 1.0) < 1.0 for i in ids)
        ids, lost = hm.forward(ids)
        if len(lost):
            raise CarryError(f"{len(lost)} of its {len(lost) + len(ids)} {kind}(s) not found after {op.name}")
    a0, a1 = _measure(old, kind, sel.ids), _measure(geo, kind, ids)
    if a0 > 0 and not 1 / 3 < a1 / a0 < 3:
        raise CarryError(f"its {kind}s merged with others or were cut (size {a0:.4g} -> {a1:.4g})")
    note = None
    if low or (a0 > 0 and abs(a1 / a0 - 1) > 0.01):
        note = f"followed onto the new geometry, size {a0:.4g} -> {a1:.4g}: check it is the right place"
    return Selection(geo, kind, ids, None), note


def drift(model, old: EntitySet, new: EntitySet) -> float:
    """How far the faces of a coupling moved within the part (a bolt hole the designer shifted): its reference
    point stays where it was. 0 when it is small against the faces themselves."""
    if old.kind != "face" or not len(old) or not len(new):
        return 0.0

    def centre(g, ids):
        i = np.asarray(ids, np.int64) - 1
        return np.average(g.face_table.centroid[i], axis=0, weights=g.face_table.area[i])

    T = moved(model, old.owner.revision)
    i = np.asarray(new.ids, np.int64) - 1
    box = model.geometry.face_table.bbox[i]
    size = float(np.linalg.norm(box[:, 3:].max(axis=0) - box[:, :3].min(axis=0)))
    d = float(np.linalg.norm(T[:3, :3] @ centre(old.owner, old.ids) + T[:3, 3] - centre(model.geometry, new.ids)))
    return d if d > 0.1 * size else 0.0


def signed_permutation(R) -> np.ndarray | None:
    """|R| as a 0/1 matrix when the rotation maps axes onto axes (quarter turns), else None."""
    P = np.round(np.abs(R))
    return P if np.allclose(np.abs(R), P, atol=1e-9) else None


def turn_dofs(dofs: str, R) -> str | None:
    """A set of constrained directions after a rotation, or None when no axis-aligned set does it."""
    out = ""
    for base in (0, 3):
        have = [d for d in range(3) if str(base + d + 1) in dofs]
        if len(have) in (0, 3):
            out += "".join(str(base + d + 1) for d in have)
            continue
        P = signed_permutation(R)
        if P is None:
            return None
        out += "".join(sorted(str(base + int(np.argmax(P[:, d])) + 1) for d in have))
    return out


def describe(T) -> str:
    ang = np.degrees(np.arccos(np.clip((np.trace(T[:3, :3]) - 1) / 2, -1, 1)))
    t = ", ".join(f"{c:.6g}" for c in T[:3, 3])
    return (f"turned by {ang:.4g} deg and " if ang > 1e-6 else "") + f"moved by ({t})"
