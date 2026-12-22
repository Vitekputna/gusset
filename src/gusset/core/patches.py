"""Patches (named face groups) and domains (named solid groups).

Patches are exclusive: a face belongs to at most one patch. ``check()`` reports unassigned
faces, overlaps, empty patches and patches flagged by geometry changes. Nothing is ever
dropped silently: when an operation or a CAD revision changes what a patch resolves to, the
patch is *flagged* with notes until the user acknowledges it.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass, field

import numpy as np

from .history import HistoryMap
from .select import Selection, replay
from .sets import EntitySet


@dataclass
class Patch:
    name: str
    selection: Selection
    role: str | None = None
    recipe: object = None  # query that defined it (None = explicit ids / picked)
    stage: int = 0  # number of geometry ops applied when it was defined
    defined_ids: np.ndarray = field(default_factory=lambda: np.empty(0, np.int64))
    status: str = "ok"  # ok | changed | lost
    notes: list[str] = field(default_factory=list)
    move: bool = False  # took its entities away from other patches when defined
    info: list[str] = field(default_factory=list)  # non-blocking remarks (e.g. boundary changed)
    seq: int = 0  # global definition order (patches, sets, attributes) for revision replay

    @property
    def flagged(self) -> bool:
        return self.status != "ok"


def resolve_definition(kind: str, recipe, defined_ids, geo, maps: dict[str, HistoryMap], ctx, op_name: str):
    """Re-resolve a recipe-defined (or picked) entity group on a new revision.

    Returns ``(ids, status, notes, info)``. Literal ids inside the recipe (picks,
    ``geo.select``) are mapped geometrically through ``ctx``; anything not found, matched by
    surface support only, or disagreeing with the geometric image of the old entities flags
    the definition (``changed``/``lost``). Shared by patches, domains, named sets and attributes.
    """
    hm = maps[kind]
    defined_ids = np.asarray(defined_ids, dtype=np.int64)
    mapped, lost = hm.forward(defined_ids)
    low = [int(i) for i in defined_ids if hm.confidence.get(int(i), 1.0) < 1.0]
    status, notes, info = "ok", [], []
    if recipe is None:
        ids = mapped
        if len(lost) and kind == "face" and hasattr(ctx, "_outermost_rescue"):  # an end face of a longer part
            ids2, lost2 = ctx._outermost_rescue(defined_ids, mapped, lost)
            if not len(lost2):
                said = list(getattr(ctx, "resized", []) or [])
                ctx.resized = []
                return ids2, "changed", [f"{op_name}: {r} - check" for r in said], info
        if len(lost):
            status = "lost" if not len(mapped) else "changed"
            notes.append(f"{op_name}: {len(lost)} {kind}(s) not found in new revision")
        elif low:
            status = "changed"
            notes.append(f"{op_name}: {len(low)} picked {kind}(s) matched by surface support only "
                         "(boundary changed) — check")
        return ids, status, notes, info
    try:
        new = replay(recipe, geo, ctx)
    except ValueError as exc:  # the feature the definition pointed at is gone (or ambiguous): lost -
        return np.empty(0, np.int64), "lost", [f"{op_name}: {exc}"], info  # also when it was already
    try:  # (the recipe as replayed: its literal ids are the new revision's - the next replay maps those)
        ctx.new_recipe = new.recipe
    except AttributeError:
        pass
    ids = new.ids
    for kind_, d in getattr(ctx, "moves", []) or []:
        if d > 1e-6 * max(geo.size, 1.0):
            info.append(f"{op_name}: the {kind_} moved by {d:.4g}")
    resized = list(getattr(ctx, "resized", []) or [])
    if ctx is not None:
        ctx.moves = []
        if hasattr(ctx, "resized"):
            ctx.resized = []
    if resized:  # same place, other size: the definition holds, the engineer checks the load
        status = "changed"
        notes += [f"{op_name}: {r} - check" for r in resized]
    if ctx is not None and ctx.lost:
        status = "lost" if not len(new) else "changed"
        jump = getattr(ctx, "area_jump", None)
        notes.append(f"{op_name}: {len(ctx.lost)} picked {kind}(s) not found in new revision"
                     + (f" (they would map onto faces of {jump[1]:.4g} instead of {jump[0]:.4g} area: not the "
                        "same faces - define the patch by a query, e.g. the washer op's output)" if jump else ""))
        ctx.area_jump = None
    elif ctx is not None and ctx.low:
        status = "changed"
        notes.append(f"{op_name}: {len(ctx.low)} picked {kind}(s) matched by surface support only "
                     "(boundary changed) — check")
    elif not len(new):
        if len(defined_ids):
            status = "lost"
            notes.append(f"{op_name}: query now selects nothing")
    elif resized:  # already said what changed and where it was taken from
        pass
    else:
        images = {int(i): set(hm.images(int(i))) for i in defined_ids}
        newset = set(ids.tolist())
        extra = sorted(newset - set(mapped.tolist()))
        missing = [i for i, im in images.items() if im and not (im & newset)]
        partial = [i for i, im in images.items() if len(im) > 1 and not im <= newset]
        if extra or missing or len(lost):
            status = "changed"
            gone_ = sorted(missing + lost.tolist())
            if set(extra) == set(gone_):  # same numbers, other places (said as the script's check says it)
                notes.append(f"{op_name}: {len(gone_)} recorded {kind}(s) no longer selected; {len(extra)} "
                             f"{kind}(s) selected that were not before (moved or changed) - check")
            else:  # (said as the script's check says it)
                bits = [f"now {len(new)} {kind}(s) (was {len(defined_ids)})"]
                if extra:
                    bits.append(f"{len(extra)} {kind}(s) selected that were not before (other features?)")
                if gone_:
                    bits.append(f"{len(gone_)} recorded {kind}(s) no longer selected")
                notes.append(f"{op_name}: " + "; ".join(bits) + " - check")
        elif partial:
            status = "changed"
            notes.append(f"{op_name}: {len(partial)} {kind}(s) were split by the revision and the query "
                         f"selects only part of them (old ids {partial[:8]})")
        else:
            if len(new) != len(defined_ids):
                info.append(f"{op_name}: same surface, now {len(new)} {kind}(s) (was {len(defined_ids)}) — "
                            "split/merged by the revision")
            if low:
                info.append(f"{op_name}: boundary changed on {len(low)} {kind}(s) (old ids {low[:8]})")
    # a query that holds the same faces whose area changed by more than 1 % (a bigger bolt hole eats
    # into the seat a load is on): changed, as a generated script's LOG.expect says it
    old_g = getattr(ctx, "old_geometry", None)
    if callable(old_g) and isinstance(recipe, list) and recipe and recipe[0] not in (
            "ids", "at_many", "created", "at", "unassigned") and len(defined_ids) \
            and len(ids) and not any("area" in n_ for n_ in notes):  # ("the rest of the part" changes with it)
        from .features import _measure
        from .select import Selection

        try:
            m0 = _measure(Selection(old_g(), kind, defined_ids, None))
            m1 = _measure(Selection(geo, kind, ids, None))
        except Exception:  # noqa: BLE001
            m0 = m1 = None
        if m0 and m1 is not None and abs(m1 - m0) > 0.01 * abs(m0):
            what = {"face": "area", "edge": "length", "solid": "volume"}.get(kind, "size")
            status = "changed"
            notes.append(f"{op_name}: {what} {m0:.4g} -> {m1:.4g} - check")
    return ids, status, notes, info


@dataclass
class PatchReport:
    kind: str
    unassigned: EntitySet
    overlaps: dict[int, list[str]]
    empty: list[str]
    flagged: dict[str, list[str]]
    info: dict[str, list[str]] = field(default_factory=dict)  # non-blocking remarks

    @property
    def ok(self) -> bool:
        return not (len(self.unassigned) or self.overlaps or self.empty or self.flagged)

    def __str__(self) -> str:
        if self.ok:
            extra = "".join(f"\n  info {n!r}: " + "; ".join(v) for n, v in self.info.items())
            return f"{self.kind} patches: OK{extra}"
        lines = [f"{self.kind} patch check FAILED:"]
        if len(self.unassigned):
            lines.append(f"  unassigned {self.kind}s ({len(self.unassigned)}): {self.unassigned.compact()}")
        for i, names in list(self.overlaps.items())[:20]:
            lines.append(f"  {self.kind} {i} in several patches: {', '.join(names)}")
        if self.empty:
            lines.append(f"  empty: {', '.join(self.empty)}")
        for n, notes in self.flagged.items():
            lines.append(f"  flagged {n!r}: " + "; ".join(notes))
        for n, notes in self.info.items():
            lines.append(f"  info {n!r}: " + "; ".join(notes))
        return "\n".join(lines)

    __repr__ = __str__


class PatchRegistry:
    def __init__(self, model, kind: str = "face"):
        if kind not in ("face", "solid"):
            raise ValueError("patches are face groups; domains are solid groups")
        self._model = model
        self.kind = kind
        self._p: dict[str, Patch] = {}

    # ---- mapping protocol -----------------------------------------------------------
    def __getitem__(self, name: str) -> Selection:
        return self._p[name].selection

    def __contains__(self, name) -> bool:
        return name in self._p

    def __iter__(self) -> Iterator[str]:
        return iter(self._p)

    def __len__(self) -> int:
        return len(self._p)

    def keys(self):
        return self._p.keys()

    def items(self):
        return [(k, p.selection) for k, p in self._p.items()]

    def info(self, name: str) -> Patch:
        return self._p[name]

    # ---- edit ---------------------------------------------------------------------
    def add(self, name: str, selection: EntitySet, role: str | None = None, move: bool = False,
            replace: bool = False) -> Selection:
        """Define a patch (a selection, a Feature or a FeatureList). ``move=True`` takes the faces away
        from patches that hold them."""
        from .features import as_selection

        selection = as_selection(selection)
        geo = self._model._require_geometry()
        if selection.kind != self.kind:
            raise TypeError(f"{self.kind} patches need a {self.kind} selection, got {selection.kind}")
        if selection.owner is not None and selection.owner is not geo:
            raise ValueError(f"selection for {name!r} refers to an older geometry revision; "
                             "re-select on model.geometry")
        if name in self._p and not replace:
            raise KeyError(f"{name!r} already defined (use replace=True)")
        if not isinstance(selection, Selection):
            selection = Selection(geo, self.kind, selection.ids, selection.recipe)
        if not len(selection):  # (a query that matched nothing: a load put on it would be lost)
            import warnings

            warnings.warn(f"patches.add({name!r}): the selection is empty - nothing to put a load or support on",
                          stacklevel=2)
        if move:
            for other in self._p.values():
                if other.name != name and len(other.selection & selection):
                    other.selection = other.selection - selection
                    other.notes.append(f"moved {self.kind}s to {name!r}")
        p = Patch(name, Selection(geo, self.kind, selection.ids, selection.recipe, name), role,
                  selection.recipe, self._model._stage, selection.ids.copy(), move=move,
                  seq=self._model._next_seq())
        self._p[name] = p
        return p.selection

    def remove(self, name: str) -> None:
        del self._p[name]

    def acknowledge(self, name: str | None = None) -> None:
        """Clear flags after reviewing changes (all patches if ``name`` is None)."""
        for p in ([self._p[name]] if name else self._p.values()):
            p.status, p.notes, p.info = "ok", [], []

    # ---- queries ------------------------------------------------------------------
    def unassigned(self) -> Selection:
        geo = self._model._require_geometry()
        used = np.concatenate([p.selection.ids for p in self._p.values()]) if self._p else []
        allids = np.arange(1, geo.count(self.kind) + 1)
        return Selection(geo, self.kind, np.setdiff1d(allids, used), ["unassigned", self.kind])

    def of(self, entity_id: int) -> list[str]:
        return [n for n, p in self._p.items() if entity_id in p.selection]

    def check(self) -> PatchReport:
        counts: dict[int, list[str]] = {}
        for n, p in self._p.items():
            for i in p.selection:
                counts.setdefault(i, []).append(n)
        overlaps = {i: ns for i, ns in counts.items() if len(ns) > 1}
        empty = [n for n, p in self._p.items() if not len(p.selection)]
        flagged = {n: p.notes or [p.status] for n, p in self._p.items() if p.flagged}
        info = {n: list(p.info) for n, p in self._p.items() if p.info}
        return PatchReport(self.kind, self.unassigned(), overlaps, empty, flagged, info)

    # ---- carrying through geometry changes -------------------------------------------
    def _carry(self, new_geo, maps: dict[str, HistoryMap], op_name: str, expected: dict | None = None) -> None:
        """Carry the patches through an operation. ``expected`` (a replay): what the recorded run's
        operation did to each patch ({name: [faces lost, faces left]}) - the same now is no news."""
        hm = maps[self.kind]
        for p in self._p.values():
            if p.stage > self._model._stage:  # defined later (revision replay in progress)
                continue
            new_ids, lost = hm.forward(p.selection.ids)
            rec = (expected or {}).get(p.name)
            if len(lost) and rec is not None and rec[0] and (not len(new_ids)) == (not rec[1]):
                p.info.append(f"{op_name}: {len(lost)} {self.kind}(s) removed, as in the recorded run")
            elif len(lost):
                p.status = "lost" if not len(new_ids) else "changed"
                p.notes.append(f"{op_name}: {len(lost)} {self.kind}(s) deleted ({lost[:8].tolist()})")
            low = [i for i in p.selection.ids if hm.confidence.get(int(i), 1.0) < 1.0]
            if low:
                if p.status == "ok":
                    p.status = "changed"
                p.notes.append(f"{op_name}: {len(low)} {self.kind}(s) matched by support only")
            p.selection = Selection(new_geo, self.kind, new_ids, None, p.name)

    def _redefine(self, p: Patch, geo, maps: dict[str, HistoryMap], ctx_factory, op_name: str) -> None:
        from .select import recipe_uses

        ctx = ctx_factory(p)  # (picked ids too: an end face of a longer part is followed through it)
        ids, status, notes, info = resolve_definition(self.kind, p.recipe, p.defined_ids, geo, maps, ctx, op_name)
        if p.recipe is not None and recipe_uses(p.recipe, "ids"):  # literal ids are per revision: renew them
            nr = getattr(ctx, "new_recipe", None)
            p.recipe = nr if nr is not None and len(ids) else ["ids", self.kind, [int(i) for i in ids]]
        if status != "ok":
            p.status = status
        p.notes += notes
        p.info += info
        p.selection = Selection(geo, self.kind, ids, p.recipe, p.name)
        p.defined_ids = np.asarray(ids, dtype=np.int64).copy()

    def _apply_move(self, p: Patch, done: set[str] | None = None) -> None:
        """Take p's entities from patches defined *before* it (``done``: already redefined)."""
        for q in self._p.values():
            if q is p:
                break  # only patches that existed when p was defined
            if done is not None and q.name not in done:
                continue
            if q.selection.owner is not p.selection.owner:
                continue
            if len(q.selection & p.selection):
                q.selection = q.selection - p.selection

    def summary(self) -> dict:
        return {n: {"n": len(p.selection), "role": p.role, "status": p.status} for n, p in self._p.items()}

    def report(self) -> str:
        """Human-readable status of every patch, flags and informational notes."""
        lines = []
        for n, p in self._p.items():
            lines.append(f"{n:20s} {len(p.selection):5d} {self.kind}(s)  {p.status}")
            lines += [f"    ! {x}" for x in p.notes] + [f"    i {x}" for x in p.info]
        return "\n".join(lines)
