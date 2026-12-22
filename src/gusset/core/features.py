"""Feature recognition on the B-rep: holes, fillets, chamfers and small/defective geometry.

Every finder returns a :class:`FeatureList`; ``.faces`` (or ``.edges``) is a :class:`Selection`
whose recipe re-runs the recognition, so a selection like ``geo.features.fillets(max_radius=3).faces``
survives CAD revisions and history operations like any other query.

>>> geo.features.holes(diameter=(6, 9), through=True)              # doctest: +SKIP
>>> geo.features.fillets(max_radius=2).faces                        # doctest: +SKIP
>>> m.defeature(geo.features.chamfers(max_width=1.5).faces)         # doctest: +SKIP

Recognition rules (documented because a feature finder must never guess silently):

hole     concave cylinders (material normal towards the axis) and coaxial concave cones,
         with the planar annuli/bottoms between them, connected through the adjacency graph;
         together the coaxial cylinders of one radius must cover 360 degrees. ``through`` when no
         end is closed by a flat disk or a cone tip. Counterbore = larger coaxial cylinder at an
         open end; countersink = coaxial cone at an open end.
fillet   cylinder/torus/sphere faces of radius <= max_radius, angular span < 179 degrees,
         tangent (< 1 degree) to at least two other faces. Chains = tangent-connected fillet
         faces of equal radius. ``concave`` (material added, inside corner) vs convex round.
chamfer  narrow planar strips (width = 2 area / perimeter <= max_width, length/width >= 3)
         joined to both neighbours across their long edges by sharp edges of 10-80 degrees,
         and narrow coaxial cones at hole entries.
others   short edges (length), small faces (area), slivers (width) — candidates for
         virtual topology (merge for meshing) or defeaturing.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field

import numpy as np

from .select import (
    Selection,
    fmt_pt,  # noqa: F401
)


class RevisionWarning(UserWarning):
    """A recorded feature is gone, or came back changed (other size), on this CAD revision: the
    preparation went on without it - check. ``gusset.batch`` marks such a part ``warn``."""


class RevisionLost(RevisionWarning):
    """A recorded pick or feature is not on this revision (gone, or moved too far to be the same):
    what was defined on it is empty or was skipped. A generated script ends with exit status 3 when
    one occurred, unless run with ``--allow-lost``."""


_REVISION_LOGS: list = []


def keep_verdict(keep, n_keep: int, what: str = "make_mesh_ready") -> tuple[str | None, str]:
    """One rule for a replay, a batch run and a generated script on a ``keep=`` selection of a recorded
    step: empty now → ``"lost"`` (what it protected would go: stop); fewer faces than recorded →
    ``"check"`` (what it still holds stays kept, and a kept feature that would be removed now is stopped
    by the step's ``was_kept`` check); else None."""
    if keep is None or not n_keep:
        return None, ""
    n = len(keep)
    if not n:
        return "lost", f"keep= of {what} now holds nothing (recorded {n_keep} faces) - what it protected would go"
    if n < n_keep:
        return "check", f"keep= of {what} now holds {n} of its {n_keep} recorded faces - check what it protects"
    return None, ""


def revision_warn(msg: str, lost: bool = False, stacklevel: int = 2) -> None:
    """Warn a :class:`RevisionWarning` (:class:`RevisionLost` if ``lost``) and note it in every
    active :class:`RevisionLog`."""
    import warnings

    cat = RevisionLost if lost else RevisionWarning
    for log in _REVISION_LOGS:
        log.issues.append((cat, msg))
    warnings.warn(msg, cat, stacklevel=stacklevel + 1)


def _measure(sel) -> float | None:
    """Total area (faces), length (edges) or volume (solids) of a selection; None for vertices."""
    g = getattr(sel, "owner", None)
    ids = np.asarray(getattr(sel, "ids", []), np.int64)
    if g is None or not len(ids):
        return 0.0
    if sel.kind == "face":
        return float(g.face_table.area[ids - 1].sum())
    if sel.kind == "edge":
        return float(g.edge_table.length[ids - 1].sum())
    if sel.kind == "solid":
        try:
            return float(np.asarray(g.solid_volumes())[ids - 1].sum())
        except Exception:  # noqa: BLE001 - count only
            return None
    return None


class RevisionLog:
    """Collects the revision issues of a run - generated scripts open one first and
    :meth:`finish` it last: the issues are listed at the end, and a lost pick ends the script with
    exit status 3 unless it runs with ``--allow-lost``. :meth:`expect` checks a query-defined
    patch or set against what it held when recorded (as the replay does); :meth:`protecting` stops
    before an operation whose protecting patches are lost (as the replay refuses)."""

    def __init__(self, allow_lost: bool = False, exit: bool = True):
        self.issues: list[tuple[type, str]] = []
        self.allow_lost, self.exit = allow_lost, exit
        self.state: dict[str, tuple[int, int]] = {}  # label -> (recorded entities missing, new ones)
        _REVISION_LOGS.append(self)
        if exit:  # a script stopped by a RevisionError ends with status 3, its issues listed
            import sys

            prev = sys.excepthook

            def hook(t, v, tb, prev=prev):
                from .model import RevisionError

                if issubclass(t, RevisionError):
                    print(f"revision: stopped - {v}", file=sys.stderr)
                    self.finish(allow_lost=True, exit=False)
                    sys.stderr.flush()
                    import os

                    os._exit(3)
                prev(t, v, tb)

            sys.excepthook = hook

    @property
    def lost(self) -> list[str]:
        return [m for c, m in self.issues if issubclass(c, RevisionLost)]

    def expect(self, label: str, sel, n: int, measure: float | None = None, at=None, all_at: bool = True,
               lost_before: bool = False, lost_only: bool = False) -> None:
        """``sel`` (a patch/set just defined) held ``n`` entities of total ``measure`` (area, length,
        volume) on the recorded part, with an interior point of each in ``at`` (all of them when
        ``all_at``, else a sample): lost if it is now empty, changed if the count or the measure
        (beyond 1 %) differ, or if it no longer holds what was at a recorded point, or holds an
        entity that was at none (the query moved onto other features) - as the replay judges it."""
        n1 = len(sel)
        kind = getattr(sel, "kind", "entity")
        if lost_before and not n1:
            self.state[label] = (1, 0)
            revision_warn(f"{label}: still selects nothing - it was lost on an earlier revision (redefine it)",
                          lost=True, stacklevel=2)
            return
        if n and not n1:
            self.state[label] = (n, 0)
            revision_warn(f"{label}: now selects nothing (recorded {n} {kind}(s))", lost=True, stacklevel=2)
            return
        if lost_only:  # (the selection checked the rest itself: kind, pieces, area)
            self.state[label] = (0, 0)
            return
        missing, extra = 0, 0
        if at is not None and kind in ("face", "edge") and len(at):
            from .select import entity_at

            g = sel.owner
            mine = {int(i) for i in sel.ids}
            hit = set()
            tol_ = 1e-5 * max(g.size, 1e-12)  # (as the replay matches surfaces: a countersink of another angle
            for q in at:                       # through the same rim is not the recorded face)
                here = {int(i) for i in entity_at(g, kind, q, tol_).ids}
                if here & mine:
                    hit |= here & mine
                else:
                    missing += 1
            if all_at:
                extra = len(mine - hit)
        self.state[label] = (missing, extra)
        m1 = _measure(sel) if measure is not None else None
        what = {"face": "area", "edge": "length", "solid": "volume"}.get(kind, "size")
        bits = []
        if n1 != n:
            bits.append(f"{n} -> {n1} {kind}(s)")
        if m1 is not None and measure and abs(m1 - measure) > 0.01 * abs(measure):
            bits.append(f"{what} {measure:.4g} -> {m1:.4g}")
        if missing:
            bits.append(f"{missing} recorded {kind}(s) no longer selected")
        if extra:
            bits.append(f"{extra} {kind}(s) selected that were not before (other features?)")
        if bits:
            revision_warn(f"{label}: {'; '.join(bits)} - check", stacklevel=2)

    def protecting(self, model, names, what: str = "make_mesh_ready", keep=None, n_keep: int = 0) -> None:
        """Before ``what``: patches that kept features from it (``names``) must not be empty, and a
        ``keep`` selection must still hold its ``n_keep`` faces, or the features they protected would
        go silently - stop (exit 3, or RevisionError outside a script) unless lost picks are allowed."""
        # (as the replay: an emptied patch stops here; a feature it no longer covers is caught by
        # make_mesh_ready's was_kept check, which knows what would actually be removed)
        gone = [n for n in names if n in model.patches._p and not len(model.patches[n])]
        kv, kmsg = keep_verdict(keep, n_keep, what)
        if kv == "check":  # (what it still holds stays kept; a feature it kept that would go now is
            revision_warn(kmsg, stacklevel=2)  # stopped by make_mesh_ready's was_kept check)
        if not gone and kv != "lost":
            return
        who = ([f"patch(es) {gone}"] if gone else []) + (["keep= (it now holds nothing)"] if kv == "lost" else [])
        msg = (f"{' and '.join(who)} kept features from {what} and are empty on this revision - the "
               "features they protected would be removed")
        revision_warn(msg, lost=True, stacklevel=2)
        if not self.allow_lost:
            self.finish()
            from .model import RevisionError

            raise RevisionError(msg + "; nothing was prepared (run with --allow-lost to go on)")

    def after(self, result, what: str, recorded: dict) -> None:
        """After operation ``what``: a patch it emptied that the recorded run did not empty is lost
        (its load or support would vanish); one it took faces from that the recorded run did not
        touch is to check. ``recorded`` maps patch names to [faces lost, faces left] on the recorded
        part (as the replay judges it)."""
        now = (getattr(result, "report", None) or {}).get("patches_affected") or {}
        for name, v in now.items():
            rec = recorded.get(name)
            label = f"domain {name[7:]!r}" if name.startswith("domain:") else f"patch {name!r}"
            if not v.get("left") and v.get("of") and (rec is None or rec[1]):
                was = "left it untouched" if rec is None else f"left {rec[1]} of its faces"
                revision_warn(f"{label}: emptied by {what} on this revision ({v['lost']} face(s) removed; the "
                              f"recorded run {was}) - redefine it or keep those features", lost=True, stacklevel=2)
            elif v.get("lost") and (rec is None or not rec[0]):
                revision_warn(f"{label}: loses {v['lost']} of {v['of']} face(s) to {what} on this revision (the "
                              "recorded run removed none) - check", stacklevel=2)

    def finish(self, allow_lost: bool | None = None, exit: bool | None = None) -> list[tuple[type, str]]:
        import sys

        allow_lost = self.allow_lost if allow_lost is None else allow_lost
        exit = self.exit if exit is None else exit
        if self in _REVISION_LOGS:
            _REVISION_LOGS.remove(self)
        if self.issues:
            print(f"revision: {len(self.issues)} issue(s) - {len(self.lost)} lost, "
                  f"{len(self.issues) - len(self.lost)} to check:", file=sys.stderr)
            for c, m in self.issues:
                print(f"  {'LOST ' if issubclass(c, RevisionLost) else 'check'} {m}", file=sys.stderr)
        if self.lost and not allow_lost:
            print("revision: picks or features were lost on this revision - exit status 3 (run with "
                  "--allow-lost to accept that)", file=sys.stderr)
            if exit:
                raise SystemExit(3)
        return self.issues


SIZE_RATIO = 1.5  # a candidate whose main radius differs more than this is not the recorded feature
BREAK_RATIO = 0.4  # a cone at a hole's rim radially up to this share of the bore radius is an edge break

ANGLE_TANGENT = 1.0  # deg
_CURVED = ("cylinder", "torus", "sphere")


def _uv_span(geo, f: int) -> tuple[float, float, float, float]:
    from OCP.BRepTools import BRepTools

    return BRepTools.UVBounds_s(geo.shape_of("face", int(f)))


def _ang_span(geo, f: int) -> float:
    u0, u1, _v0, _v1 = _uv_span(geo, f)
    return float(np.degrees(u1 - u0))


def _neighbors(geo, f: int) -> list[tuple[int, int]]:
    """[(neighbour face, shared edge)] across manifold edges."""
    a = geo.adjacency
    m = a.pairs_of(f)
    return [(int(b), int(e)) for b, e in zip(a.pair_b[m], a.pair_edge[m], strict=True) if b != f]


def _tol(geo) -> float:
    return 1e-6 * max(geo.size, 1e-300)


def as_selection(x):
    """A Feature or FeatureList as its faces (edges for edge features); a plain list or tuple of
    features (``holes[:3]``, a comprehension) as the union of those features, each re-found by
    position on a revision; anything else unchanged."""
    if isinstance(x, Feature):
        return x.faces
    if isinstance(x, FeatureList):
        return x.edges if x.entity == "edge" else x.faces
    if isinstance(x, (list, tuple)) and x and all(isinstance(f, Feature) for f in x):
        g = x[0].faces.geometry
        return FeatureList(g, x[0].kind + "s" if not x[0].kind.endswith("s") else x[0].kind, list(x), {},
                           recipe=_union_recipe([f.faces.recipe for f in x])).faces
    return x


def _union_recipe(recipes: list):
    """One recipe for the union of several (a balanced tree of "or": thousands of picks replay
    without deep recursion)."""
    recipes = [r for r in recipes if r is not None]
    if not recipes:
        return None
    while len(recipes) > 1:
        recipes = [["or", recipes[i], recipes[i + 1]] if i + 1 < len(recipes) else recipes[i]
                   for i in range(0, len(recipes), 2)]
    return recipes[0]


@dataclass(eq=False)  # identity semantics: hashable, usable as a dict key (local mesh sizes)
class Feature:
    kind: str
    faces: Selection
    params: dict = field(default_factory=dict)

    def __getattr__(self, item):
        try:
            return self.params[item]
        except KeyError:
            raise AttributeError(item) from None

    @property
    def callout(self) -> str:
        """Drawing-style description, e.g. ``Ø9 THRU, CBORE Ø15 x 5 DEEP``."""
        return _callout(self)

    @property
    def location(self) -> np.ndarray:
        """Anchor point: hole axis midpoint, else the centroid of the feature's faces."""
        return _anchor(self.faces.geometry, self)

    @property
    def entry_point(self) -> np.ndarray:
        """Holes: where the drill enters - the counterbored / countersunk end, the open end of a blind
        hole, else the end the axis points to. Other features: :attr:`location`."""
        if self.kind == "slot" and self.params.get("center") is not None and self.params.get("axis_dir") is not None:
            return self._slot_entry()
        if self.kind != "hole":
            return self.location
        p = self.params
        d, o = np.asarray(p["axis_dir"], float), np.asarray(p["axis_origin"], float)
        t0, t1 = p["t_range"]
        ends_at = {"min": 0.0, "max": t1 - t0}
        hits = self._axis_hits(o, d)  # where the axis meets the flat face it opens on, per end
        end = self._entry_end(hits)
        return o + hits.get(end, ends_at[end]) * d

    def _slot_entry(self) -> np.ndarray:
        """A slot's entry: on its open face (away from the floor of a blind slot; the higher end of a
        through slot), as for holes."""
        p = self.params
        c, d = np.asarray(p["center"], float), np.asarray(p["axis_dir"], float)
        d = d / max(np.linalg.norm(d), 1e-300)
        h = 0.5 * float(p.get("depth") or 0.0)
        ends = [c + h * d, c - h * d]
        if not p.get("through"):
            g = self.faces.geometry
            ft = g.face_table
            fl = [int(f) for f in self.faces.ids if ft.type[int(f) - 1] == "plane"
                  and abs(abs(float(np.dot(ft.normal[int(f) - 1], d))) - 1) < 1e-6]
            if fl:
                t_f = float((np.asarray(ft.centroid[fl[0] - 1], float) - c) @ d)
                return ends[1] if t_f > 0 else ends[0]
        L = max(self.faces.geometry.size, 1e-300)
        return max(ends, key=lambda q: tuple(round(float(x) / (1e-6 * L)) for x in q[::-1]))

    def _entry_end(self, hits=None) -> str:
        """Holes: "min"/"max" - the end the drill enters: the open end of a blind hole, the end with
        the seat (counterbore, countersink), else the end higher up (z, then y, then x)."""
        p = self.params
        end = p.get("open_end")
        if end is not None:
            return end
        ends = {c.get("end") for c in p.get("counterbores") or []}
        ends |= {c.get("end") for c in p.get("countersinks") or []}
        ends.discard(None)
        if ends:
            return "min" if ends == {"min"} else "max"
        d, o = np.asarray(p["axis_dir"], float), np.asarray(p["axis_origin"], float)
        t0, t1 = p["t_range"]
        g = self.faces.geometry
        entry = p.get("entry")
        ent = {int(f) for f in (entry.ids if hasattr(entry, "ids") else entry or [])}
        inner = {"min": [], "max": []}  # an end that opens only into other bores (a feed hole's far end,
        for f in self.faces.ids:         # a radial hole's inner end in a tube): by where they meet the hole
            for b, e in _neighbors(g, int(f)):
                if b in ent:
                    t = float((np.asarray(g.edge_table.midpoint[e - 1], float) - o) @ d)
                    inner["min" if abs(t) <= abs(t - (t1 - t0)) else "max"].append(_opens_into_bore(g, b))
        flags = {k: bool(v) and all(v) for k, v in inner.items()}
        if flags["min"] != flags["max"]:
            return "max" if flags["min"] else "min"
        hits = self._axis_hits(o, d) if hits is None else hits
        pts = {k: o + hits.get(k, v) * d for k, v in {"min": 0.0, "max": t1 - t0}.items()}
        L = max(self.faces.geometry.size, 1e-300)
        return max(pts, key=lambda k: tuple(round(float(c) / (1e-6 * L)) for c in pts[k][::-1]))

    def _axis_hits(self, o, d) -> dict:
        """Axial positions (from ``o``) where the hole's axis meets the planar faces it opens on, as
        {"min"/"max": t} for the end each is nearer to - an inclined hole's entry is there, not at the
        far end of its bore."""
        p = self.params
        g = self.faces.geometry
        t0, t1 = p["t_range"]
        ft = g.face_table
        fixed = dict(p.get("run_out") or {})  # a run-out spot face: where the axis meets the boss
        out: dict = dict(fixed)
        entry = p.get("entry")
        for f in (entry.ids if hasattr(entry, "ids") else entry or []):
            if out.keys() >= {"min", "max"} and fixed:
                break
            f = int(f)
            if ft.type[f - 1] != "plane":  # a curved face it opens on (a radial hole in a shaft) - not
                if _opens_into_bore(g, f):    # another bore it runs into
                    continue
                ts = [t for t in _axis_meets(g, f, o, d) if min(abs(t), abs(t - (t1 - t0))) <= float(p["radius"])]
            else:
                n = np.asarray(ft.normal[f - 1], float)
                den = float(n @ d)
                if abs(den) < 1e-9:
                    continue
                ts = [float(n @ (np.asarray(ft.point[f - 1], float) - o)) / den]
            for t in ts:
                k = "min" if abs(t - 0.0) <= abs(t - (t1 - t0)) else "max"
                if k not in fixed and -0.5 * (t1 - t0) <= t <= 1.5 * (t1 - t0) and (
                        k not in out or abs(t - (0.0 if k == "min" else t1 - t0))
                        < abs(out[k] - (0.0 if k == "min" else t1 - t0))):
                    out[k] = t
        return out

    @property
    def axis(self) -> np.ndarray | None:
        """Holes: unit axis pointing into the part from the entry point."""
        if self.kind != "hole":
            return None
        d = np.asarray(self.params["axis_dir"], float)
        e, m = self.entry_point, self.location
        return d if np.dot(m - e, d) >= 0 else -d

    def __repr__(self) -> str:
        loc = fmt_pt(self.location, self.faces.geometry.size if self.faces is not None else 1.0)[1:-1]
        return f"<{self.kind} {self.callout} @ ({loc}) faces={self.faces.tolist()}>"


def _merge_collinear(holes) -> list[list]:
    """Pieces of one drilling: holes on the same axis line with the same diameter whose gap lies inside
    another bore (a cross hole or an inner bore splits one drill into segments - a blind drill across a
    bore leaves a through piece and a blind one) are one row of a hole chart. Coaxial holes separated by
    material or by open air (the two flanges of a C-bracket) stay separate."""
    if not len(holes):
        return []
    L = max(holes.geometry.size, 1e-300)
    keys = []
    for i, h in enumerate(holes):
        d = np.asarray(h.params["axis_dir"], float)
        d = d / np.linalg.norm(d)
        if d[np.argmax(np.abs(d))] < 0:
            d = -d
        o = np.asarray(h.params["axis_origin"], float)
        keys.append((i, d, o - np.dot(o, d) * d))
    groups, _ = _group_axes(keys, L)
    others = list(holes.geometry.features._all_holes())  # the bores that may join pieces (unfiltered)
    tol = 1e-6 * L
    out = []
    for g in groups:
        by: dict[float, list] = {}
        for i in g:  # same line, same diameter ...
            h = holes[i]
            by.setdefault(round(h.params["diameter"], 9), []).append(h)
        for segs in by.values():  # ... and joined through another bore, not through material or air
            d = keys[g[0]][1]
            span = sorted(((min(np.dot(e, d) for e in _seg_ends(h)), max(np.dot(e, d) for e in _seg_ends(h)), h)
                           for h in segs), key=lambda x: x[0])
            run = [span[0][2]]
            for (_a0, a1, _h0), (b0, _b1, h1) in zip(span[:-1], span[1:], strict=True):
                o1 = np.asarray(h1.params["axis_origin"], float)
                ends = [o1 + (t - np.dot(o1, d)) * d for t in (a1, 0.5 * (a1 + b0), b0)]
                # joined when one bore holds the gap *and* both ends at it (a cross bore that passes
                # between two blind holes without touching them joins nothing)
                if b0 - a1 <= tol or any(all(_in_bore(x, q, tol) for q in ends) for x in others if x not in segs):
                    run.append(h1)
                else:
                    out.append(run)
                    run = [h1]
            out.append(run)
    first = {id(h): k for k, h in enumerate(holes)}
    return sorted(out, key=lambda segs: min(first[id(h)] for h in segs))


def _seg_ends(h):
    o = np.asarray(h.params["axis_origin"], float)
    d = np.asarray(h.params["axis_dir"], float)
    t0, t1 = h.params["t_range"]
    return o, o + (t1 - t0) * d


def _in_bore(h, p, slack: float = 0.0) -> bool:
    """Is point ``p`` inside hole ``h``'s bore (its largest step, along its axial extent)?"""
    o = np.asarray(h.params["axis_origin"], float)
    d = np.asarray(h.params["axis_dir"], float)
    d = d / np.linalg.norm(d)
    t0, t1 = h.params["t_range"]
    t = float(np.dot(p - o, d))
    if not (min(0.0, t1 - t0) - 1e-9 - slack <= t <= max(0.0, t1 - t0) + 1e-9 + slack):
        return False
    r = _feature_scale(h)
    return float(np.linalg.norm((p - o) - t * d)) < r + slack


def _drilling(segs) -> tuple[str, np.ndarray, np.ndarray | None]:
    """(callout, entry point, axis into the part) of one drilling made of ``segs`` (see
    :func:`_merge_collinear`). A drilling with a blind piece is blind: entered at the end furthest
    from its bottom, as deep as that distance."""
    f = segs[0]
    if len(segs) == 1:
        return f.callout, f.entry_point, f.axis
    d = np.asarray(f.params["axis_dir"], float)
    d = d / np.linalg.norm(d)

    def ends(h):
        o = np.asarray(h.params["axis_origin"], float)
        t0, t1 = h.params["t_range"]
        return o, o + (t1 - t0) * np.asarray(h.params["axis_dir"], float)

    pts = [(q, h) for h in segs for q in ends(h)]
    blind = [h for h in segs if not h.params["through"]]
    suffix = f" ({len(segs)} segments)"
    if not blind:  # one drill in pieces: enter at the outermost end, pointing in
        ep, he = max(pts, key=lambda qh: float(np.dot(qh[0], d)))
        xp, hx = min(pts, key=lambda qh: float(np.dot(qh[0], d)))
        ep = _on_face(he, ep)
        core = dict(he.params, through=True, entry_chamfer=None, entry_round=None, countersinks=[],
                    counterbores=[c for h in segs for c in (h.params.get("counterbores") or [])],
                    countersink=next((h.params["countersink"] for h in segs if h.params.get("countersink")), None),
                    grooves=[g_ for h in segs for g_ in (h.params.get("grooves") or [])])
        text = _callout(Feature("hole", he.faces, core))
        return text + _end_breaks(he, ep, hx, xp) + suffix, ep, -d
    b = blind[0]
    p = b.params
    o, db = np.asarray(p["axis_origin"], float), np.asarray(p["axis_dir"], float)
    c0, c1 = p["cyl_range"]
    t_sh = p["closed_t"] if p.get("bottom") in ("flat", "filleted") else (c0 if p["open_end"] == "max" else c1)
    bottom = o + float(t_sh) * db  # the drill point's shoulder (or the floor)
    ep, he = max(pts, key=lambda qh: abs(float(np.dot(qh[0] - bottom, d))))
    if he is not b:  # where the axis meets the entry face (a chamfered mouth's entry plane)
        ep = he.entry_point
    depth = abs(float(np.dot(ep - bottom, d)))
    tmp = dict(p, bore_depth=depth, through=False, entry_chamfer=None, entry_round=None, countersinks=[],
               counterbores=[c for h in segs for c in (h.params.get("counterbores") or [])],
               countersink=next((h.params["countersink"] for h in segs if h.params.get("countersink")), None),
               grooves=[g_ for h in segs for g_ in (h.params.get("grooves") or [])])
    ax = (bottom - ep) / max(np.linalg.norm(bottom - ep), 1e-300)
    return _callout(Feature("hole", b.faces, tmp)) + _end_breaks(he, ep) + suffix, ep, ax


def _on_face(h, point):
    """Hole segment ``h``'s end nearest ``point``, where its axis meets the face it opens on."""
    p = h.params
    o, d = np.asarray(p["axis_origin"], float), np.asarray(p["axis_dir"], float)
    t0, t1 = p["t_range"]
    hits = h._axis_hits(o, d)
    t = float(np.dot(np.asarray(point, float) - o, d))
    k = "min" if abs(t) <= abs(t - (t1 - t0)) else "max"
    return o + hits[k] * d if k in hits else np.asarray(point, float)


def _seg_break(h, point):
    """Edge breaks of hole segment ``h`` at its end nearest ``point``: [("C", leg) / ("R", radius)]."""
    p = h.params
    o, d = np.asarray(p["axis_origin"], float), np.asarray(p["axis_dir"], float)
    t0, t1 = p["t_range"]
    e_ = "min" if abs(float(np.dot(np.asarray(point, float) - o, d))) <= abs(
        float(np.dot(np.asarray(point, float) - o, d)) - (t1 - t0)) else "max"
    out = []
    for sym, key in (("C", "entry_chamfer"), ("R", "entry_round")):
        v = ((p.get(key) or {}).get("by_end") or {}).get(e_)
        if v:
            out.append((sym, float(v)))
    return out


def _end_breaks(he, ep, hx=None, xp=None) -> str:
    """", C0.5 entry" / ", C0.5 both ends" / ", C0.5 entry, R1 exit" for a drilling's outer ends."""
    geo = he.faces.geometry
    k = 1000.0 if str(getattr(geo, "length_unit", "mm")) in ("m", "meter", "metre") else 1.0
    ent = _seg_break(he, ep)
    ext = _seg_break(hx, xp) if hx is not None else []
    parts = []
    for sym in ("C", "R"):
        a = next((v for s_, v in ent if s_ == sym), None)
        b = next((v for s_, v in ext if s_ == sym), None)
        if a is not None and b is not None and abs(a - b) <= 0.01 * max(a, b):
            parts.append(f"{sym}{_n(k * max(a, b))} both ends")
            continue
        if a is not None:
            parts.append(f"{sym}{_n(k * a)} entry")
        if b is not None:
            parts.append(f"{sym}{_n(k * b)} exit")
    return "".join(", " + x for x in parts)


def _n(v: float) -> str:
    return f"{v:.4g}"


def _callout(f: Feature) -> str:
    """Drawing callout. Sizes are in the model's length unit - in millimetres (marked) for a model in
    metres, as drawings give them."""
    geo = f.faces.geometry if f.faces is not None else None
    if str(getattr(geo, "length_unit", "mm")) in ("m", "meter", "metre"):
        text = _callout_k(f, 1000.0)
        return text + " (mm)" if any(ch.isdigit() for ch in text) else text
    return _callout_k(f, 1.0)


def _callout_k(f: Feature, k: float) -> str:
    def L(v):  # a length, scaled to the unit shown
        return _n(k * v)

    p = f.params
    if f.kind == "hole":
        parts = []
        if p["through"]:
            parts.append(f"Ø{L(p['diameter'])} THRU")
        else:
            b = p.get("bottom")
            tip = next((s_ for s_ in p.get("segments", []) if s_["kind"] == "cone" and s_.get("tip")), None)
            point = f", {_n(2 * abs(tip['half_angle'])) if tip else '?'}° drill point"
            extra = {"cone": point, "flat": ", flat bottom", "ball": ", ball end",
                     "filleted": ", filleted bottom"}.get(b, "")
            parts.append(f"Ø{L(p['diameter'])} x {L(p['bore_depth'])} DEEP{extra}")
        entry = f._entry_end() if p.get("axis_dir") is not None else "max"
        cbs = list(p.get("counterbores") or [])
        done_ = set()
        for i, cb in enumerate(cbs):  # a shallow one (under a tenth of its diameter) is a spot face
            if i in done_:
                continue
            kind_ = "SPOTFACE" if cb["depth"] <= 0.1 * 2 * cb["radius"] else "CBORE"
            text = f"{kind_} Ø{L(2 * cb['radius'])} x {L(cb['depth'])} DEEP"
            if cb.get("floor_angle"):  # a counterdrill: its floor is a drill point's shoulder
                text += f" ({_n(cb['floor_angle'])}° floor)"
            twin = next((j for j in range(i + 1, len(cbs)) if j not in done_ and cbs[j].get("end") != cb.get("end")
                         and text == f"{kind_} Ø{L(2 * cbs[j]['radius'])} x {L(cbs[j]['depth'])} DEEP"), None)
            if twin is not None:  # the same seat at both ends (bearing seats)
                done_.add(twin)
                text += " both ends"
            elif cb.get("end") is not None and p.get("through") and cb["end"] != entry:
                text += " far side"
            parts.append(text)
        sinks = p.get("countersinks") or ([dict(p["countersink"], end=entry)] if p.get("countersink") else [])
        for cs in sorted(sinks, key=lambda c_: c_.get("end") != entry):
            parts.append(f"CSK Ø{L(2 * cs['radius'])} x {_n(2 * abs(cs['half_angle']))}°"
                         + (" far side" if cs.get("end", entry) != entry else ""))

        def breaks(sym, rec, key, suffix=""):  # edge breaks: "C0.5 both ends", per end "C0.5 entry, C0.8 exit"
            per = rec.get("by_end") or {entry: rec[key]}
            vals = list(per.values())

            def lab(v):
                return f"{sym}{L(v)}" if not suffix else f"{L(v)}{suffix}"

            if len(per) == 2 and abs(vals[0] - vals[1]) <= 0.01 * max(vals):
                return [f"{lab(max(vals))} both ends"]
            return [f"{lab(v)} {'entry' if e_ == entry else 'exit'}"
                    for e_, v in sorted(per.items(), key=lambda kv: kv[0] != entry)]

        if p.get("entry_chamfer"):  # C = 45°; another angle is given: "0.5 x 32°" (radial leg, angle to the axis)
            ha = float(p["entry_chamfer"].get("half_angle", 45.0))
            parts += breaks("C", p["entry_chamfer"], "leg",
                            "" if abs(ha - 45.0) <= 1.0 else f" x {_n(round(ha, 1))}°")
        if p.get("entry_round"):
            parts += breaks("R", p["entry_round"], "radius")
        if p.get("grooves"):  # e.g. "groove Ø12 x 2 wide" (several alike: "2x groove ...")
            gs_: dict = {}
            for g_ in p["grooves"]:
                k_ = (L(2 * g_["radius"]), L(g_["width"]))
                gs_[k_] = gs_.get(k_, 0) + 1
            parts += [f"{'' if n_ == 1 else f'{n_}x '}groove Ø{a_} x {w_} wide" for (a_, w_), n_ in gs_.items()]
        for u_ in p.get("undercuts") or []:  # e.g. "undercut Ø4.1 x 0.4 entry"
            parts.append(f"undercut Ø{L(2 * u_['radius'])} x {L(u_['depth'])} "
                         + ("entry" if u_.get("end", entry) == entry else "exit"))
        return ", ".join(parts)
    if f.kind == "fillet":
        return f"R{L(p['radius'])} {'concave' if p['concave'] else 'convex'}, {p['n_faces']} face(s)"
    if f.kind == "chamfer":  # as dimensioned: legs (and the face width, which meshing sees)
        if p.get("undercut"):
            return f"undercut Ø{L(2 * p['radius'])} x {L(p['depth'])} at a hole"
        legs = p.get("legs")
        wide = f"{L(p['width'])} wide"
        if not legs:
            a = p.get("angles") or []
            return wide + (f" ({'/'.join(_n(x) for x in a)}°)" if a else "")
        l1, l2 = legs
        if abs(l1 - l2) <= 0.01 * max(l1, l2):
            return f"{L(l1)} x 45° ({wide})" + (" at a hole" if p.get("hole") else "")
        return f"{L(l1)} x {L(l2)} ({wide})" + (" at a hole" if p.get("hole") else "")
    if f.kind == "spotface":
        return f"SPOTFACE Ø{L(2 * p['radius'])} x {L(p['depth'])} DEEP (on Ø{L(p['hole_diameter'])})"
    if f.kind == "slot" and p.get("arc_radius"):
        return f"arc slot {L(p['width'])} wide, R{L(p['arc_radius'])} x {_n(p['arc_deg'])}°" + (
            " THRU" if p.get("through") else f" x {L(p['depth'])} DEEP")
    if f.kind == "slot":
        return f"slot {L(p['width'])} x {L(p['length'])}" + (" open" if p.get("open") else "") + (
            " THRU" if p.get("through") else f" x {L(p['depth'])} DEEP")
    if f.kind == "knife_edge":
        return f"CSK Ø{L(2 * p['outer_radius'])} x {_n(2 * p['half_angle'])}° through to Ø{L(2 * p['radius'])}"
    if f.kind == "taper":
        return f"tapered bore Ø{L(2 * p['outer_radius'])} / Ø{L(2 * p['radius'])} x {L(p['depth'])} THRU"
    if p.get("face_groove"):
        return (f"face groove Ø{L(2 * p['outer_radius'])} / Ø{L(2 * p['inner_radius'])} x "
                f"{L(p.get('depth', p.get('height', 0.0)))} DEEP")
    if f.kind == "step" and p.get("groove"):
        return f"groove Ø{L(p['diameter'])} x {L(p['width'])} wide ({L(p['height'])} deep)"
    if f.kind == "notch":  # more than half round: a partial bore inside the part (a keyhole), else at an edge
        what = "partial bore" if p["span_deg"] > 180.0 + 1e-6 else "edge notch"
        return f"{what} R{L(p['radius'])} ({_n(p['span_deg'])}°)"
    keys = [k_ for k_ in ("width", "height", "length", "area") if k_ in p]
    return ", ".join(f"{k_} {_n(p[k_] * (k * k if k_ == 'area' else k))}" for k_ in keys) or f.kind


def _fmt(v):
    if isinstance(v, float):
        return f"{v:.4g}"
    if isinstance(v, np.ndarray):
        return "(" + ", ".join(f"{x:.4g}" for x in v) + ")"
    return repr(v)


def _as_point(point) -> np.ndarray:
    """(x, y, z) from a tuple/array, a build123d ``Vector``/``Location`` or anything with X, Y, Z."""
    if hasattr(point, "position"):  # a Location
        point = point.position
    if all(hasattr(point, k) for k in ("X", "Y", "Z")):
        return np.array([float(point.X), float(point.Y), float(point.Z)])
    p = np.asarray(point, float).reshape(-1)
    if p.shape != (3,):
        raise ValueError(f"a point is (x, y, z), got {point!r}")
    return p


class FeatureList(list):
    """Features of one kind; ``.faces``/``.edges`` give the union as a replayable selection.
    Hashable by identity, so it can key a dict (``mesh_geometry(local={holes: "0.5 mm"})``)."""

    def __hash__(self):
        return id(self)

    def __init__(self, geo, kind: str, items, args: dict, entity: str = "face", recipe=None):
        super().__init__(items)
        self.geometry, self.kind, self.args, self.entity = geo, kind, args, entity
        self.recipe = recipe  # how the union replays, when not "the <kind> query" (holes_at)
        base = json.loads(json.dumps(args, default=float))
        for f in self:  # each feature replays as "the <kind> nearest to where it was" (and its size)
            f.faces.recipe = ["feature_at", kind, base, [float(c) for c in _anchor(geo, f)],
                              float(_feature_scale(f)), _main_radius(f), _probes(geo, f)]

    def __add__(self, other):
        """``holes(diameter=6) + holes(diameter=8)``: the features of both (once each), a list that replays
        as both queries; features of another kind give the union of their faces (a selection)."""
        if not isinstance(other, FeatureList):
            return NotImplemented
        if other.kind != self.kind or other.geometry is not self.geometry or other.entity != self.entity:
            return getattr(self, self.entity + "s") | getattr(other, other.entity + "s")
        rec = _union_recipe([self._union(self.entity).recipe, other._union(other.entity).recipe])
        mine = {id(f) for f in self}
        out = FeatureList(self.geometry, self.kind, [*self, *(f for f in other if id(f) not in mine)], {},
                          self.entity, recipe=rec)
        return out

    __or__ = __add__

    def _union(self, entity: str) -> Selection:
        ids = sorted({int(i) for f in self for i in f.faces.ids}) if entity == self.entity else []
        recipe = self.recipe
        if recipe is None:  # the query - unless this list is a hand-picked part of what it finds now
            q = ["feature", self.kind, json.loads(json.dumps(self.args, default=float))]
            try:
                full = recognise(self.geometry, self.kind, self.args)
                same = {int(i) for f in full for i in f.faces.ids} == set(ids)
            except Exception:  # noqa: BLE001 - (a list not from a finder)
                same = False
            recipe = q if same else _union_recipe([f.faces.recipe for f in self])
        return Selection(self.geometry, entity, ids, recipe)

    def __getitem__(self, k):
        out = super().__getitem__(k)
        if isinstance(k, slice):  # a hand-picked part: replays as those features, not the whole query
            return FeatureList(self.geometry, self.kind, out, self.args, self.entity,
                               recipe=_union_recipe([f.faces.recipe for f in out]))
        return out

    @property
    def faces(self) -> Selection:
        if self.entity != "face":
            raise AttributeError(f"{self.kind} are {self.entity}s: use .edges")
        return self._union("face")

    @property
    def edges(self) -> Selection:
        if self.entity != "edge":
            return self.faces.edges()
        return self._union("edge")

    def nearest(self, point) -> Feature:
        """The feature nearest to ``point``: for holes the one whose axis (from entry to bottom) passes
        nearest - the entry point a hole chart prints picks that hole, not a shorter one whose midpoint
        happens to be closer - ties going to the nearer entry point; otherwise by anchor (face centroid)."""
        if not len(self):
            raise ValueError(f"no {self.kind}")
        p = _as_point(point)
        if self.kind == "holes":
            tol = 1e-6 * max(self.geometry.size, 1e-300)

            def key(f):
                return (round(_hole_distance(f, p) / tol), float(np.linalg.norm(f.entry_point - p)))

            return min(self, key=key)
        return min(self, key=lambda f: float(np.linalg.norm(_anchor(self.geometry, f) - p)))

    @property
    def drillings(self) -> list[list[Feature]]:
        """Holes grouped as drilled: segments of one drill split by a cross hole or an inner bore are
        one drilling (what the hole chart counts); ``len(holes)`` counts segments."""
        groups = _merge_collinear(self) if self.kind == "holes" else [[f] for f in self]
        out = []
        for grp in groups:  # each a list of its pieces that also passes to fill_holes / patches.add
            fl = FeatureList(self.geometry, self.kind, grp, self.args)
            rec = grp[0].faces.recipe
            for f in grp[1:]:
                rec = ["or", rec, f.faces.recipe]
            fl.recipe = rec
            out.append(fl)
        return out

    def show(self, screenshot=None, **kw):
        """Highlight these features on the part (with their anchor points marked); ``screenshot=
        "file.png"`` renders off-screen - a quick visual check before ``defeature``/``fill_holes``."""
        from ..viz.viewer import show

        hl = self.faces if self.entity == "face" else self.edges
        pts = np.array([f.location for f in self]) if len(self) else None
        return show(self.geometry, highlight=hl, mark=pts, screenshot=screenshot, **kw)

    def table(self, fmt: str = "text", group: bool = True):
        """Feature table like a drawing's hole chart. ``group`` merges identical callouts
        ("4x Ø9 THRU, CBORE Ø15 x 5 DEEP"). ``fmt``: ``"text"`` / ``"markdown"`` / ``"csv"`` (strings)
        or ``"rows"`` (list of dicts; ``pandas.DataFrame(rows)`` if you want a frame)."""
        unit = _short_unit(getattr(self.geometry, "length_unit", ""))
        items = _merge_collinear(self) if self.kind == "holes" else [[f] for f in self]
        rows = []
        for i, segs in enumerate(items, start=1):
            callout, ep, ax = _drilling(segs) if self.kind == "holes" else (segs[0].callout, segs[0].entry_point,
                                                                             segs[0].axis)
            x, y, z = (float(c) for c in ep)
            rows.append({"id": i, "callout": callout, "x": x, "y": y, "z": z,
                         "axis": None if ax is None else [round(float(c), 6) for c in ax],
                         "faces": sorted(int(x_) for s_ in segs for x_ in s_.faces.ids)})
        if group:
            by: dict[str, dict] = {}
            for r in rows:
                g = by.setdefault(r["callout"], {"qty": 0, "callout": r["callout"], "ids": [], "locations": [],
                                                 "axes": []})
                g["qty"] += 1
                g["ids"].append(r["id"])
                g["locations"].append((r["x"], r["y"], r["z"]))
                g["axes"].append(r["axis"])
            rows = list(by.values())
        if fmt == "rows":
            return rows
        tiny = 1e-9 * max(self.geometry.size, 1e-300)

        def num(c):  # no "-7.889e-31" or "-0" in a chart
            c = float(c)
            return f"{(0.0 if abs(c) < tiny else c) + 0.0:.4g}"

        def pt(loc):
            return "(" + ", ".join(num(c) for c in loc) + ")"

        def axs(a):
            if a is None:
                return ""
            names = {(1, 0, 0): "+X", (-1, 0, 0): "-X", (0, 1, 0): "+Y", (0, -1, 0): "-Y", (0, 0, 1): "+Z",
                     (0, 0, -1): "-Z"}
            key = tuple(int(round(c)) for c in a)
            return names.get(key) if np.allclose(a, key, atol=1e-9) and key in names else pt(a)

        if group:
            head = ["qty", "callout", "axis", f"entry points [{unit}]"]
            body = []
            for r in rows:
                locs = [pt(loc) for loc in r["locations"]]
                if fmt == "text" and len(locs) > 4:  # a chart, not a coordinate dump: group=False lists all
                    locs = locs[:3] + [f"... {len(locs) - 3} more"]
                ax = {axs(a) for a in r["axes"]}
                body.append([f"{r['qty']}x", r["callout"], ax.pop() if len(ax) == 1 else "various", "; ".join(locs)])
        else:
            head = ["#", "callout", f"x [{unit}]", f"y [{unit}]", f"z [{unit}]", "axis", "faces"]
            body = [[str(r["id"]), r["callout"], num(r["x"]), num(r["y"]), num(r["z"]), axs(r["axis"]),
                     " ".join(map(str, r["faces"]))] for r in rows]
        if fmt == "csv":
            import csv
            import io

            buf = io.StringIO()
            w = csv.writer(buf)
            w.writerow(head)
            w.writerows(body)
            return buf.getvalue()
        if fmt == "markdown":
            lines = ["| " + " | ".join(head) + " |", "|" + "|".join("---" for _ in head) + "|"]
            lines += ["| " + " | ".join(r) + " |" for r in body]
            return "\n".join(lines)
        if fmt != "text":
            raise ValueError("fmt must be 'text', 'markdown', 'csv' or 'rows'")
        wid = [max(len(h), *(len(r[k]) for r in body)) if body else len(h) for k, h in enumerate(head)]
        out = ["  ".join(h.ljust(w) for h, w in zip(head, wid, strict=True))]
        out += ["  ".join(c.ljust(w) for c, w in zip(r, wid, strict=True)) for r in body]
        if self.kind == "holes" and not any(v is not None for v in (self.args or {}).values()):
            fx = self.geometry.features  # round openings that are not holes, so none goes unseen
            cnt: dict[str, int] = {}
            for e in [*fx.grooves(), *fx.tapered_bores()]:
                cnt[e.callout] = cnt.get(e.callout, 0) + 1
            if cnt:
                out.append("not holes: " + "; ".join(f"{n}x {c}" for c, n in cnt.items())
                           + " (features.grooves(), features.tapered_bores())")
        return "\n".join(out)

    def __repr__(self) -> str:
        if not len(self):
            return f"<FeatureList {self.kind}: 0>"
        rows = self.table("rows")
        lines = [f"  {r['qty']}x {r['callout']}" for r in rows[:12]]
        more = f"\n  ... {len(rows) - 12} more groups" if len(rows) > 12 else ""
        nd = len(self.drillings) if self.kind == "holes" else len(self)
        count = f"{len(self)}" + (f" segments in {nd} drillings" if nd != len(self) else "")
        return f"<FeatureList {self.kind}: {count}\n" + "\n".join(lines) + more + ">"


def _is_unit_tuple(v) -> bool:
    return isinstance(v, tuple) and len(v) == 2 and isinstance(v[1], str) and v[1][:1].isalpha()


def _length(geo, v, name: str, power: int = 1):
    """Model-unit float from a number (model units), ``"9 mm"``, ``(9, "mm")`` or a pint quantity;
    rejects negatives and warns when the value is larger than the whole part (wrong unit?)."""
    import warnings

    from .units import as_quantity, ureg

    if v is None:
        return None
    if isinstance(v, (tuple, list)) and not (len(v) == 2 and isinstance(v[1], str)
                                              and not any(ch.isdigit() for ch in v[1])):
        raise TypeError(f"{name} takes one length (e.g. {name}='5 mm'), not a range: got {v!r}")
    q = as_quantity(v)
    if q is None:
        if isinstance(v, (tuple, list, dict, set)):
            raise TypeError(f"{name} must be a single value here, got {v!r}")
        x = float(v)
    else:
        try:
            x = float(q.to(ureg().Unit(geo.length_unit) ** power).magnitude)
        except Exception as exc:  # noqa: BLE001 - pint DimensionalityError
            raise ValueError(f"{name}={v!r} is not a {'length' if power == 1 else 'area'}") from exc
    if not np.isfinite(x) and x > 0:
        return x
    if x < 0 or not np.isfinite(x):
        raise ValueError(f"{name} must be a non-negative {'length' if power == 1 else 'area'}, got {v!r}")
    big = geo.size ** power
    if q is None and x > big > 0:
        u = _short_unit(geo.length_unit)
        warnings.warn(f"{name}={v!r} is larger than the whole part (diagonal {geo.size:.4g} {u}); plain numbers "
                      f"are in model units ({u}) - pass e.g. '{v} mm' to be explicit", stacklevel=3)
    return x


def bores_of(holes) -> list[int]:
    """Main bore face ids (the cylinder of the hole's own diameter) of hole features."""
    out = set()
    for h in holes:
        for s_ in h.params["segments"]:
            if s_["kind"] == "cylinder" and abs(s_["radius"] - h.params["radius"]) <= 1e-9 * max(1.0, s_["radius"]):
                out.add(int(s_["faces"][0]))
    return sorted(out)


def bores_of_selection(sel) -> Selection:
    """Main bores of the holes touched by a face selection (keeps a replayable recipe)."""
    g = sel.geometry
    holes = [h for h in g.features.holes() if set(h.faces.tolist()) & set(sel.tolist())]
    return Selection(g, "face", bores_of(holes), ["bores", sel.recipe] if sel.recipe else None)


def _flag(v, name: str):
    """None or a real bool (numpy bools too): 'no' or 0 must not quietly mean something."""
    if v is None or isinstance(v, (bool, np.bool_)):
        return None if v is None else bool(v)
    raise TypeError(f"{name} must be True, False or None, got {v!r}")


def _short_unit(u: str) -> str:
    try:
        from .units import ureg

        return f"{ureg().Unit(u):~}"
    except Exception:  # noqa: BLE001
        return str(u)


def _length_range(geo, v, name: str):
    """Single length or (lo, hi) range (either bound may be None) -> float or (lo, hi) floats."""
    if v is None:
        return None
    if isinstance(v, (tuple, list)) and not _is_unit_tuple(v):
        if len(v) != 2:
            raise ValueError(f"{name} must be a value or a (min, max) pair, got {v!r}")
        lo = 0.0 if v[0] is None else _length(geo, v[0], f"{name}[0]")
        hi = np.inf if v[1] is None else _length(geo, v[1], f"{name}[1]")
        if lo > hi:
            raise ValueError(f"{name}: min {v[0]!r} is larger than max {v[1]!r}")
        return (lo, hi)
    return _length(geo, v, name)


class FeatureFinder:
    """``geo.features``: recognisers bound to one geometry revision (results are cached)."""

    def __init__(self, geo):
        self.geo = geo
        self._cache: dict = {}

    # ---- holes ---------------------------------------------------------------------
    def _all_holes(self) -> list[Feature]:
        if "holes" in self._cache:
            return self._cache["holes"]
        from ..core.ops import _is_hole

        g, ft, tol = self.geo, self.geo.face_table, _tol(self.geo)
        L = max(g.size, 1e-300)
        cyl = [f for f in range(1, g.n_faces + 1) if ft.type[f - 1] == "cylinder" and _is_hole(g, f)]
        cone = [f for f in range(1, g.n_faces + 1) if ft.type[f - 1] == "cone" and _is_concave_cone(g, f)]

        def axis_key(f):
            d = ft.axis_dir[f - 1] / np.linalg.norm(ft.axis_dir[f - 1])
            if d[np.argmax(np.abs(d))] < 0:
                d = -d
            o = ft.axis_origin[f - 1]
            o = o - np.dot(o, d) * d  # foot point of the axis line closest to the origin
            return d, o

        keys = [(f, *axis_key(f)) for f in cyl + cone]
        groups, reps = _group_axes(keys, L)
        # concave tori (bottom fillets) and spheres (ball ends) on a hole axis close the hole
        blends = [f for f in range(1, g.n_faces + 1)
                  if ft.type[f - 1] in ("torus", "sphere") and _blend_concave(g, f)]
        for f in blends:
            t = ft.type[f - 1]
            for k, (d0, o0) in enumerate(reps):
                c = ft.axis_origin[f - 1]
                v = c - o0
                on_axis = np.linalg.norm(v - np.dot(v, d0) * d0) < 1e-6 * L
                if on_axis and (t == "sphere" or abs(abs(np.dot(ft.axis_dir[f - 1], d0)) - 1) < 1e-9):
                    groups[k].append(f)
                    break
        # convex tori on a hole axis touching its bore are entry rounds (edge breaks): part of the hole,
        # like a chamfered entry, so filling or resizing the hole takes them along
        a = g.adjacency
        for f in range(1, g.n_faces + 1):
            if ft.type[f - 1] != "torus" or _blend_concave(g, f):
                continue
            nb = set(a.pair_b[a.pairs_of(f)].tolist())
            for k, (d0, o0) in enumerate(reps):
                v = ft.axis_origin[f - 1] - o0
                if np.linalg.norm(v - np.dot(v, d0) * d0) < 1e-6 * L \
                        and abs(abs(np.dot(ft.axis_dir[f - 1], d0)) - 1) < 1e-9 \
                        and any(ft.type[x - 1] == "cylinder" for x in nb & set(groups[k])):
                    groups[k].append(f)
                    break
        # a break along a rim that is no circle (a chamfer on a cross-drilled hole's rim) comes as a
        # freeform face: part of the hole when it lies in a ring of the bore it touches, from the bore
        # radius out to half as much again (as an edge break is judged)
        in_grp = {f: k for k, grp in enumerate(groups) for f in grp if ft.type[f - 1] == "cylinder"}
        for f in range(1, g.n_faces + 1):
            if ft.type[f - 1] in ("plane", "cylinder", "cone", "torus", "sphere"):
                continue
            for b in sorted(set(a.pair_b[a.pairs_of(f)].tolist()) & in_grp.keys()):
                k = in_grp[b]
                d0, o0 = reps[k]
                r_c = float(ft.radius[b - 1])
                pts = np.vstack([_edge_points(g, int(e)) for e in a.face_edges.row(f)
                                 if not g.edge_table.degenerated[e - 1]])
                v = pts - o0
                rr = np.linalg.norm(v - np.outer(v @ d0, d0), axis=1)
                if rr.min() >= r_c * (1 - 1e-3) and 1e-3 * r_c < rr.max() - rr.min() \
                        and rr.max() <= (1 + BREAK_RATIO) * r_c and _rings_round(g, f, b, d0, o0):
                    groups[k].append(f)
                    break
        # a bore closed by a piece of another surface (a riser that ended in a gallery, the gallery filled:
        # it now ends on the gallery's cylinder) - a face bounded by one bore alone, inside its radius, is
        # that bore's floor, whatever its type
        in_any = {f for grp in groups for f in grp}
        cyl_grp = {f: k for k, grp in enumerate(groups) for f in grp if ft.type[f - 1] == "cylinder"}
        for f in range(1, g.n_faces + 1):
            if f in in_any or ft.type[f - 1] == "plane":
                continue
            nb = set(a.pair_b[a.pairs_of(f)].tolist())
            ks = {cyl_grp.get(b) for b in nb}
            if not nb or None in ks or len(ks) != 1:
                continue
            k = ks.pop()
            d0, o0 = reps[k]
            r_c = max(float(ft.radius[b - 1]) for b in nb)
            pts = np.vstack([_edge_points(g, int(e)) for e in a.face_edges.row(f)
                             if not g.edge_table.degenerated[e - 1]])
            v = pts - o0
            if np.linalg.norm(v - np.outer(v @ d0, d0), axis=1).max() <= r_c * (1 + 1e-6):
                groups[k].append(f)
        holes, grooves = [], []
        for grp, (d, o) in zip(groups, reps, strict=True):
            for comp in _components(g, grp, d, o, tol):
                h = _describe_hole(g, comp, d, o, tol, grp)
                if h is not None:
                    (grooves if h.kind == "groove" else holes).append(h)
        self._cache["holes"] = holes
        self._cache["face_grooves"] = grooves
        return holes

    def tapered_bores(self) -> FeatureList:
        """Conical bores open at both ends with no cylinder (a taper reamed hole, a tapered port):
        ``tapered bore Ø10 / Ø9 x 20 THRU``. Not holes (no bore diameter); listed so none goes unseen."""
        if "tapers" in self._cache:
            return self._cache["tapers"]
        g, ft, a = self.geo, self.geo.face_table, self.geo.adjacency
        in_holes = {int(f) for h in self._all_holes() for f in h.faces.ids}
        out = []
        for f in range(1, g.n_faces + 1):
            if ft.type[f - 1] != "cone" or f in in_holes or not _is_concave_cone(g, f):
                continue
            circ = [e for e in a.face_edges.row(f) if g.edge_table.type[e - 1] == "circle"
                    and not g.edge_table.degenerated[e - 1]]
            if len(circ) != 2:
                continue
            rr = sorted(float(g.edge_table.radius[e - 1]) for e in circ)
            ha = abs(float(ft.half_angle[f - 1]))
            if not (rr[0] > 0 and ha < 30.0):  # (a wide cone is a countersink or a knife edge)
                continue
            d = ft.axis_dir[f - 1] / np.linalg.norm(ft.axis_dir[f - 1])
            o = ft.axis_origin[f - 1]
            t0, t1 = _axial_range(g, f, d, o)
            out.append(Feature("taper", Selection(g, "face", [f], None),
                               {"radius": rr[0], "outer_radius": rr[1], "depth": t1 - t0, "half_angle": ha,
                                "axis_dir": d, "axis_origin": o}))
        res = FeatureList(g, "tapered_bores", out, {})
        self._cache["tapers"] = res
        return res

    def grooves(self, max_depth=None) -> FeatureList:
        """Face grooves: an annular channel cut into a face round a coaxial island (an O-ring gland round a
        port), ``face groove Ø16 / Ø11 x 1.8 DEEP``; ``max_depth`` filters. Not holes; ``steps()`` lists
        the shallow ones, so ``make_mesh_ready`` removes them with its steps rule."""
        self._all_holes()
        md = _length(self.geo, max_depth, "max_depth")
        out = [x for x in self._cache["face_grooves"] if md is None or x.params["depth"] <= md * (1 + 1e-9)]
        return FeatureList(self.geo, "grooves", out, {"max_depth": md})

    def holes(self, diameter=None, through: bool | None = None, max_depth=None,
              counterbore: bool | None = None, countersink: bool | None = None) -> FeatureList:
        """Holes; ``diameter`` = value or (min, max) range of the smallest bore diameter; ``through``
        filters drills (a blind drill across a bore is blind in both its pieces); ``counterbore`` /
        ``countersink`` filter fastener seats (a small entry chamfer is not a countersink)."""
        diameter = _length_range(self.geo, diameter, "diameter")
        max_depth = _length(self.geo, max_depth, "max_depth")
        through = _flag(through, "through")
        counterbore = _flag(counterbore, "counterbore")
        countersink = _flag(countersink, "countersink")
        args = {"diameter": diameter, "through": through, "max_depth": max_depth, "counterbore": counterbore}
        if countersink is not None:
            args["countersink"] = countersink
        out, n_dia = [], 0
        for h in self._all_holes():
            dia = 2 * h.params["radius"]
            if diameter is not None:
                lo, hi = (diameter, diameter) if np.isscalar(diameter) else diameter
                t = max(1e-6 * max(abs(lo), abs(hi) if np.isfinite(hi) else 0.0), _tol(self.geo))
                if np.isscalar(diameter):  # a nominal size: drawing tolerance (0.354 in finds Ø9)
                    t = max(t, 5e-3 * abs(lo))
                if not lo - t <= dia <= hi + t:
                    continue
            n_dia += 1
            if through is not None and self._drill_through(h) != through:
                continue
            # the depth the chart gives: a blind hole's drilled depth, a through hole's length
            dep = h.params["depth"] if h.params["through"] else h.params["bore_depth"]
            if max_depth is not None and dep > max_depth * (1 + 1e-6) + _tol(self.geo):
                continue
            if counterbore is not None and (h.params["counterbore"] is not None) != counterbore:
                continue
            if countersink is not None and (h.params.get("countersink") is not None) != countersink:
                continue
            out.append(h)
        if not out and diameter is not None and np.isscalar(diameter):
            if not n_dia:
                self._diameter_hint(float(diameter))
            else:  # the diameter was found: the other filters left none - say which
                import warnings

                rest = ", ".join(f"{k}={v:.6g}" if isinstance(v, float) else f"{k}={v}"
                                 for k, v in _clean({k: v for k, v in args.items() if k != "diameter"}).items())
                warnings.warn(f"holes(diameter={float(diameter):.6g}): {n_dia} such hole(s), but none with {rest}"
                              + (" (the depth a hole chart gives)" if max_depth is not None else ""), stacklevel=2)
        return FeatureList(self.geo, "holes", out, _clean(args))

    def _diameter_hint(self, d: float) -> None:
        """Nothing matched a nominal diameter: say so when it looks like a near miss or a unit slip."""
        import warnings

        dias = sorted({round(2 * h.params["radius"], 6) for h in self._all_holes()})
        if not dias or d <= 0:
            return
        unit = _short_unit(getattr(self.geo, "length_unit", "")) or "model units"
        near = min(dias, key=lambda x: abs(np.log(x / d)))
        if abs(near / d - 1) <= 0.1:  # (a pin hole that became Ø2.4 on a revision of a Ø2.5 query)
            warnings.warn(f"holes(diameter={d:.6g}): none within 0.5 %; the nearest is Ø{near:.6g} "
                          f"({100 * (near / d - 1):+.2g} %) - give a range, e.g. diameter=({near * 0.99:.4g}, "
                          f"{near * 1.01:.4g})", stacklevel=3)
            return
        for k in (1000.0, 1e-3, 25.4, 1 / 25.4, 10.0, 0.1):
            hit = [x for x in dias if abs(x / (d * k) - 1) <= 0.01]
            if hit:
                warnings.warn(f"holes(diameter={d:.6g}): no such hole, but Ø{hit[0]:.6g} exists ({k:.4g} x the "
                              f"value) - a unit slip? Plain numbers are {unit}; give units in a string "
                              f"(e.g. '{hit[0]:.4g} {unit}')", stacklevel=3)
                return

    def _drill_through(self, h) -> bool:
        """Through-ness of the drilling a hole segment belongs to: the entry piece of a blind drill
        across a bore is open at both ends but the drill is blind (``holes(through=...)`` filters
        drills, as the chart lists them)."""
        if "drill_through" not in self._cache:
            m = {}
            for segs in _merge_collinear(FeatureList(self.geo, "holes", self._all_holes(), {})):
                t = all(x.params["through"] for x in segs)
                for x in segs:
                    m[id(x)] = t
            self._cache["drill_through"] = m
        return self._cache["drill_through"].get(id(h), h.params["through"])

    # ---- fillets -------------------------------------------------------------------
    def fillets(self, max_radius=None, concave: bool | None = None) -> FeatureList:
        """Blend chains (constant radius cylinder/torus/sphere faces)."""
        g, ft, a = self.geo, self.geo.face_table, self.geo.adjacency
        max_radius = _length(g, max_radius, "max_radius")
        concave = _flag(concave, "concave")
        rmax = np.inf if max_radius is None else float(max_radius)
        # hole faces are not fillets - except a hole's entry round, which is both (like a chamfered entry
        # is a chamfer): make_mesh_ready can then remove a small edge break and keep the hole
        hole_faces = {int(f) for h in self._all_holes() for f in h.faces.ids
                      if not (ft.type[int(f) - 1] == "torus" and h.params.get("entry_round")
                              and not _blend_concave(self.geo, int(f)))}
        hole_faces |= {int(f) for s_ in self._all_slots() for f in s_.faces.ids}  # (an arc slot's walls)
        cand = {}
        for f in range(1, g.n_faces + 1):
            t = ft.type[f - 1]
            if t not in _CURVED or f in hole_faces:
                continue
            r = float(ft.radius2[f - 1] if t == "torus" else ft.radius[f - 1])
            if not r <= rmax * (1 + 1e-9):
                continue
            if t == "cylinder" and _ang_span(g, f) >= 179.0:
                continue
            if t == "torus":
                _u0, _u1, v0, v1 = _uv_span(g, f)
                if np.degrees(v1 - v0) >= 179.0:  # the tube angle, not the sweep around the axis
                    continue
            tangent = {b for b, e in _neighbors(g, f) if a.edge_angle[e - 1] < ANGLE_TANGENT}
            if len(tangent) < 2:
                continue
            cand[f] = (r, _blend_concave(g, f))
        # chains: tangent-connected candidates of equal radius
        seen, out = set(), []
        for f in sorted(cand):
            if f in seen:
                continue
            chain, stack = [], [f]
            seen.add(f)
            while stack:
                x = stack.pop()
                chain.append(x)
                for b, e in _neighbors(g, x):
                    if b in cand and b not in seen and a.edge_angle[e - 1] < ANGLE_TANGENT and \
                            abs(cand[b][0] - cand[x][0]) <= 1e-3 * cand[x][0]:
                        seen.add(b)
                        stack.append(b)
            r = cand[f][0]
            conc = sum(cand[x][1] for x in chain) * 2 >= len(chain)
            if concave is not None and conc != concave:
                continue
            out.append(Feature("fillet", Selection(g, "face", sorted(chain), None),
                               {"radius": r, "concave": bool(conc), "n_faces": len(chain)}))
        return FeatureList(g, "fillets", out, _clean({"max_radius": max_radius, "concave": concave}))

    # ---- chamfers ------------------------------------------------------------------
    def chamfers(self, max_width=None, max_leg=None) -> FeatureList:
        """Chamfers; ``max_width`` limits the chamfer face's width (the slant: 0.707 for 0.5 x 45°),
        ``max_leg`` the legs as dimensioned on a drawing (0.5 for 0.5 x 45°)."""
        g, ft, a = self.geo, self.geo.face_table, self.geo.adjacency
        max_width = _length(g, max_width, "max_width")
        max_leg = _length(g, max_leg, "max_leg")
        if max_leg is not None:  # a leg is at most the face width: search wide, filter by legs below
            out = [c for c in self.chamfers(max_width) if max(c.params["legs"]) <= max_leg * (1 + 1e-9)]
            return FeatureList(g, "chamfers", out, _clean({"max_width": max_width, "max_leg": max_leg}))
        wmax = np.inf if max_width is None else float(max_width)
        perim = _perimeters(g)
        width = 2 * ft.area / np.maximum(perim, 1e-300)
        out = []
        for f in range(1, g.n_faces + 1):
            if ft.type[f - 1] != "plane":
                continue
            w = width[f - 1]
            length = perim[f - 1] / 2 - w
            if not w <= wmax or length < 3 * w:
                continue
            sharp = [(b, e) for b, e in _neighbors(g, f) if 10.0 <= a.edge_angle[e - 1] <= 80.0]
            if len({b for b, _ in sharp}) < 2:
                continue
            # a chamfer is narrow compared with the faces it cuts between (rejects e.g. the top face
            # left between two chamfers)
            if any(w > 0.5 * width[b - 1] for b, e in sharp if g.edge_table.length[e - 1] >= 0.5 * length):
                continue
            long_edges = [e for _b, e in sharp if g.edge_table.length[e - 1] >= 0.5 * length]
            if len(long_edges) < 2:
                continue
            ang = [float(a.edge_angle[e - 1]) for e in long_edges[:2]]
            half_p, area_ = perim[f - 1] / 2, float(ft.area[f - 1])
            disc = half_p * half_p - 4 * area_
            if disc >= 0:  # a strip: width and length are the roots of x^2 - (P/2) x + A (2A/P is short)
                w = float((half_p - np.sqrt(disc)) / 2)
                length = float(half_p - w)
            tA, tB = np.radians(ang[0]), np.radians(ang[1])
            legs = [float(w * np.sin(tB) / max(np.sin(tA + tB), 1e-12)),
                    float(w * np.sin(tA) / max(np.sin(tA + tB), 1e-12))]  # along each cut face (law of sines)
            out.append(Feature("chamfer", Selection(g, "face", [f], None),
                               {"width": float(w), "length": float(length), "angles": ang, "legs": legs,
                                "convex": bool(all(a.edge_convexity[e - 1] > 0 for e in long_edges))}))
        hole_cones = {f for h in self._all_holes() for s_ in h.params["segments"] if s_["kind"] == "cone"
                      for f in s_["faces"]}
        for f in range(1, g.n_faces + 1):  # narrow convex cones between sharp edges (boss/shaft chamfers)
            if ft.type[f - 1] != "cone" or f in hole_cones or _is_concave_cone(g, f):
                continue
            e = a.face_edges.row(f)
            circ = [x for x in e if g.edge_table.type[x - 1] == "circle" and not g.edge_table.degenerated[x - 1]
                    and g.edge_table.radius[x - 1] > 0]
            if len(circ) != 2 or not all(10.0 <= a.edge_angle[x - 1] <= 80.0 for x in circ):
                continue
            ha = abs(float(ft.half_angle[f - 1]))
            r = sorted(float(g.edge_table.radius[x - 1]) for x in circ)
            slant = (r[1] - r[0]) / max(np.sin(np.radians(ha)), 1e-12)
            if slant <= wmax and 2 * np.pi * r[0] >= 3 * slant:
                out.append(Feature("chamfer", Selection(g, "face", [f], None),
                                   {"width": float(slant), "length": 2 * np.pi * r[1], "angles": [ha],
                                    "legs": [r[1] - r[0], float(slant * np.cos(np.radians(ha)))],
                                    "convex": True}))
        for h in self._all_holes():  # small entry undercuts: removed by re-drilling the bore to the face
            for u_ in h.params.get("undercuts") or []:
                w_ = max(u_["slant"], u_["radius"] - u_["r_mouth"])
                if w_ <= wmax and u_["radius"] - u_["r_mouth"] <= BREAK_RATIO * u_["r_mouth"]:
                    out.append(Feature("chamfer", Selection(g, "face", sorted(u_["faces"]), None),
                                       {"width": float(w_), "length": 2 * np.pi * u_["radius"], "angles": [],
                                        "convex": False, "hole": True, "edge_break": True, "undercut": True,
                                        "legs": [u_["radius"] - u_["r_mouth"], u_["depth"]],
                                        "radius": u_["radius"], "depth": u_["depth"]}))
        for h in self._all_holes():  # narrow cones at hole entries (edge breaks - a countersink is the
            for seg in h.params["segments"]:  # screw's seat, part of the hole's callout, not a chamfer)
                if seg["kind"] == "cone" and seg["open"] and seg["slant"] <= wmax \
                        and seg["r_max"] - seg["r_min"] <= BREAK_RATIO * seg["r_min"]:  # (inner rims too)
                    out.append(Feature("chamfer", Selection(g, "face", seg["faces"], None),
                                       {"width": seg["slant"], "length": 2 * np.pi * seg["r_max"],
                                        "angles": [seg["half_angle"]], "convex": True, "hole": True,
                                        "edge_break": True,
                                        "legs": [seg["r_max"] - seg["r_min"],
                                                 float(seg["slant"] * np.cos(np.radians(seg["half_angle"])))]}))
        return FeatureList(g, "chamfers", out, _clean({"max_width": max_width}))

    # ---- slots / edge notches ---------------------------------------------------------
    def _arc_slot(self, c1: int, endset: set, used: set):
        """A kidney (arc) slot from its half-round end ``c1``: two coaxial cylindrical walls tangent to
        it, ``2r`` apart in radius, on an axis parallel to the end's, and the other half-round end."""
        g, ft, a = self.geo, self.geo.face_table, self.geo.adjacency
        r, d = float(ft.radius[c1 - 1]), np.asarray(ft.axis_dir[c1 - 1], float)
        tol = _tol(g)
        walls = sorted({b for b, e in _neighbors(g, c1) if ft.type[b - 1] == "cylinder" and b not in endset
                        and a.edge_angle[e - 1] < ANGLE_TANGENT
                        and abs(abs(float(np.dot(ft.axis_dir[b - 1], d))) - 1) < 1e-9})
        if len(walls) != 2:
            return None
        w1, w2 = walls
        o1, o2 = np.asarray(ft.axis_origin[w1 - 1], float), np.asarray(ft.axis_origin[w2 - 1], float)
        v = o2 - o1
        if np.linalg.norm(v - np.dot(v, d) * d) > 10 * tol:  # the walls share their axis
            return None
        R1, R2 = sorted((float(ft.radius[w1 - 1]), float(ft.radius[w2 - 1])))
        if abs((R2 - R1) - 2 * r) > 1e-6 * max(r, 1.0):
            return None
        c2 = next((b for b, e in _neighbors(g, w1) if b in endset and b != c1 and b not in used
                   and abs(float(ft.radius[b - 1]) - r) <= 1e-6 * max(r, 1.0)
                   and w2 in {x for x, _ in _neighbors(g, b)}), None)
        if c2 is None:
            return None
        core = {c1, c2, w1, w2}
        oc = o1
        e1 = np.asarray(ft.axis_origin[c1 - 1], float) - oc
        e2 = np.asarray(ft.axis_origin[c2 - 1], float) - oc
        e1, e2 = e1 - np.dot(e1, d) * d, e2 - np.dot(e2, d) * d
        Rm = 0.5 * (R1 + R2)
        ang = float(np.degrees(np.arctan2(np.linalg.norm(np.cross(e1, e2)), float(np.dot(e1, e2)))))
        t0, t1 = _axial_range(g, c1, d, np.asarray(ft.axis_origin[c1 - 1], float))
        cb = np.asarray([ft.bbox[f - 1] for f in core], float)
        lo, hi = cb[:, :3].min(axis=0) - 10 * tol, cb[:, 3:].max(axis=0) + 10 * tol
        floor = [b for b in {x for f in core for x, _ in _neighbors(g, f)} - core
                 if ft.type[b - 1] == "plane" and abs(abs(np.dot(ft.normal[b - 1], d)) - 1) < 1e-6
                 and np.all(ft.bbox[b - 1][:3] >= lo) and np.all(ft.bbox[b - 1][3:] <= hi)]
        mid = e1 + e2
        mid = mid / max(np.linalg.norm(mid), 1e-300) * Rm
        return Feature("slot", Selection(g, "face", sorted(core | set(floor[:1])), None),
                       {"width": 2 * r, "length": Rm * np.radians(ang) + 2 * r, "depth": t1 - t0,
                        "through": not floor, "axis_dir": d, "radius": r, "arc_radius": Rm, "arc_deg": ang,
                        "center": oc + mid + 0.5 * (t0 + t1) * d, "tol": tol, "ends": [c1, c2]})

    def _all_slots(self) -> list[Feature]:
        if "slots" in self._cache:
            return self._cache["slots"]
        from .ops import _is_hole

        g, ft, a = self.geo, self.geo.face_table, self.geo.adjacency
        tol = _tol(g)
        hole_faces = {int(f) for h in self._all_holes() for f in h.faces.ids}
        ends = [f for f in range(1, g.n_faces + 1) if ft.type[f - 1] == "cylinder" and f not in hole_faces
                and _is_hole(g, f) and 170.0 <= _ang_span(g, f) <= 190.0]
        endset, used, out = set(ends), set(), []
        for c1 in ends:
            if c1 in used:
                continue
            r, d = float(ft.radius[c1 - 1]), ft.axis_dir[c1 - 1]
            walls = [b for b, e in _neighbors(g, c1) if ft.type[b - 1] == "plane"
                     and a.edge_angle[e - 1] < ANGLE_TANGENT and abs(np.dot(ft.normal[b - 1], d)) < 1e-6]
            if len(set(walls)) != 2:
                arc = self._arc_slot(c1, endset, used)
                if arc is not None:
                    used |= set(arc.params["ends"])
                    out.append(arc)
                continue
            w1, w2 = sorted(set(walls))
            c2 = next((b for b, e in _neighbors(g, w1) if b in endset and b != c1 and b not in used
                       and a.edge_angle[e - 1] < ANGLE_TANGENT and abs(ft.radius[b - 1] - r) <= 1e-6 * max(r, 1)
                       and abs(abs(np.dot(ft.axis_dir[b - 1], d)) - 1) < 1e-9
                       and w2 in {x for x, _ in _neighbors(g, b)}), None)
            o1 = ft.axis_origin[c1 - 1]
            t0, t1 = _cyl_range(g, c1, d, o1)  # (refined: a keyway's rim on a shaft is no straight line)
            mouth = None
            if c2 is None:  # open at one end (a U-notch at the edge): the walls run out onto the outer
                if float(np.dot(ft.normal[w1 - 1], ft.normal[w2 - 1])) > -1 + 1e-6:  # face (split by it)
                    continue

                def ends(w, c1=c1, d=d, nw=ft.normal[w1 - 1]):  # (the edge may meet the notch at an angle)
                    return [x for x, _ in _neighbors(g, w) if x != c1 and ft.type[x - 1] == "plane"
                            and abs(np.dot(ft.normal[x - 1], d)) < 1e-6 and abs(np.dot(ft.normal[x - 1], nw)) < 0.98]

                mouth = next((x for x in ends(w1) for y in ends(w2)
                              if float(np.dot(ft.normal[x - 1], ft.normal[y - 1])) > 1 - 1e-6 and abs(float(
                                  np.dot(np.asarray(ft.point[x - 1]) - ft.point[y - 1], ft.normal[x - 1]))) <= tol),
                             None)
                if mouth is None:
                    continue
            core = {c1, w1, w2} | ({c2} if c2 is not None else set())
            # the floor: a face square to the axis bounded by the slot (a step's floor may have the
            # narrower slot or hole through it); the face the slot opens on is bigger than the slot
            if c2 is not None:
                o2 = ft.axis_origin[c2 - 1]
                v = o2 - o1
                dist = float(np.linalg.norm(v - np.dot(v, d) * d))
                length = dist + 2 * r
                centre = 0.5 * (o1 + o2 + (t0 + t1) * d)
            else:  # along the walls from the round end to where the slot's centre line meets the edge
                nm = np.asarray(ft.normal[mouth - 1], float)
                u = np.cross(d, np.asarray(ft.normal[w1 - 1], float))
                u = u / max(np.linalg.norm(u), 1e-300)
                if float(np.dot(np.asarray(ft.point[mouth - 1]) - o1, u)) < 0:
                    u = -u
                dist = abs(float(np.dot(np.asarray(ft.point[mouth - 1]) - o1, nm) / max(abs(float(u @ nm)), 1e-12)))
                length = dist + r
                centre = o1 + 0.5 * (dist - r) * u + 0.5 * (t0 + t1) * d
            cb = np.asarray([ft.bbox[f - 1] for f in core], float)
            lo, hi = cb[:, :3].min(axis=0) - 10 * tol, cb[:, 3:].max(axis=0) + 10 * tol
            floor = [b for b in {x for f in core for x, _ in _neighbors(g, f)} - core
                     if ft.type[b - 1] == "plane" and abs(abs(np.dot(ft.normal[b - 1], d)) - 1) < 1e-6
                     and np.all(ft.bbox[b - 1][:3] >= lo) and np.all(ft.bbox[b - 1][3:] <= hi)]
            blends: set[int] = set()
            if not floor:  # a floor with a radius round it: the concave blends between walls and floor
                lo2, hi2 = lo - r, hi + r  # (the floor and its radius lie below the walls)
                stack = [b for b in {x for f in core for x, _ in _neighbors(g, f)} - core]
                while stack:
                    b = stack.pop()
                    if b in blends or b in core or ft.type[b - 1] not in ("cylinder", "torus") \
                            or not _blend_concave(g, b) or not (np.all(ft.bbox[b - 1][:3] >= lo2)
                                                                 and np.all(ft.bbox[b - 1][3:] <= hi2)):
                        continue
                    blends.add(b)
                    stack += [x for x, _ in _neighbors(g, b) if x not in blends]
                floor = [b for b in {x for f in blends for x, _ in _neighbors(g, f)} - core - blends
                         if ft.type[b - 1] == "plane" and abs(abs(np.dot(ft.normal[b - 1], d)) - 1) < 1e-6
                         and np.all(ft.bbox[b - 1][:3] >= lo2) and np.all(ft.bbox[b - 1][3:] <= hi2)] if blends else []
                if not floor:
                    blends = set()
            if floor:  # deep from the mouth to the floor (a radius round the floor shortens the walls)
                t_f = float(np.dot(np.asarray(ft.point[floor[0] - 1]) - o1, d))
                t0, t1 = (t0, t_f) if abs(t_f - t0) >= abs(t_f - t1) else (t_f, t1)
            faces = sorted(core | set(floor[:1]) | blends)
            used |= core
            out.append(Feature("slot", Selection(g, "face", faces, None),
                               {"width": 2 * r, "length": length, "depth": t1 - t0, "through": not floor,
                                "open": c2 is None, "axis_dir": d, "radius": r, "center": centre, "tol": tol}))
        self._cache["slots"] = out
        return out

    def holes_at(self, points, sizes=None, diameters=None, missing: str = "warn", **filters) -> FeatureList:
        """The holes recorded at ``points`` (a picked set of holes written as positions, e.g. by
        ``Model.to_script``), each re-found by the same rule as a revision replay
        (:func:`match_feature`: within its own size, unambiguous, about the same diameter).
        ``sizes``: the recorded largest radii (counterbore included); ``diameters``: the recorded main
        bore diameters. A hole that is gone is skipped with a :class:`RevisionWarning`
        (``missing="warn"``, the replay's behaviour) or raises (``"raise"``); a hole that changed
        diameter is kept and warned about."""

        if missing not in ("warn", "raise"):
            raise ValueError("missing must be 'warn' or 'raise'")
        out, seen, gone, notes = [], set(), [], []
        for i, pt in enumerate(points):
            size = None if sizes is None else float(sizes[i])
            rad = None if diameters is None else 0.5 * float(diameters[i])
            f, info = match_feature(self.geo, "holes", filters, _as_point(pt), size,
                                    recorded_radius=rad, notes=notes)
            if f is None:
                if missing == "raise":
                    raise ValueError(f"holes_at: point {i}: {info}")
                gone.append(info)
            elif id(f) not in seen:
                seen.add(id(f))
                out.append(f)
        n = len(points)
        if gone:
            revision_warn(f"holes_at: {len(gone)} of {n} recorded hole(s) gone on this revision, skipped "
                          f"({gone[0]})", lost=True, stacklevel=2)
        if notes:
            revision_warn(f"holes_at: {len(notes)} of {n} recorded hole(s) changed size ({notes[0]})",
                          stacklevel=2)
        rec = ["holes_at", [[float(c) for c in _as_point(q)] for q in points],
               None if sizes is None else [float(x) for x in sizes],
               None if diameters is None else [float(x) for x in diameters],
               json.loads(json.dumps(_clean(dict(filters)), default=float))]
        return FeatureList(self.geo, "holes", out, _clean(dict(filters)), recipe=rec)

    def feature_at(self, kind: str, point, size=None, radius=None, missing: str = "warn", probes=None,
                   **filters) -> Selection:
        """The faces (edges for ``short_edges``) of the one ``kind`` feature recorded at ``point`` -
        what ``holes().nearest(p).faces`` is written as in a script - re-found by the replay's rule
        (:func:`match_feature`; ``size`` = recorded largest radius, ``radius`` = recorded main
        radius). Gone: an empty selection with a :class:`RevisionWarning` (``missing="warn"``, so a
        patch defined on it is empty, as the replay marks it ``lost``) or ValueError (``"raise"``)."""

        if missing not in ("warn", "raise"):
            raise ValueError("missing must be 'warn' or 'raise'")
        args = _clean(dict(filters))
        notes: list[str] = []
        pt = _as_point(point)
        probes = None if probes is None else [[float(c) for c in _as_point(q)] for q in probes]
        f, info = match_feature(self.geo, kind, args, pt, None if size is None else float(size),
                                recorded_radius=None if radius is None else float(radius), notes=notes,
                                probes=probes)
        entity = "edge" if kind == "short_edges" else "face"
        base = json.loads(json.dumps(args, default=float))
        recipe = ["feature_at", kind, base, [float(c) for c in pt], None if size is None else float(size),
                  None if radius is None else float(radius), probes]
        if f is None:
            if missing == "raise":
                raise ValueError(f"feature_at: {info}")
            revision_warn(f"feature_at: {info}", lost=True, stacklevel=2)
            return Selection(self.geo, entity, np.empty(0, np.int64), recipe)
        moved = float(info)  # match_feature's distance (across the axis for holes)
        if moved > 1e-6 * max(self.geo.size, 1e-300):  # the replay marks such a patch "changed": say so
            notes.append(f"the {kind.rstrip('s')} moved by {moved:.4g} - check what is defined on it")
        if notes:
            revision_warn(f"feature_at: {'; '.join(notes)}", stacklevel=2)
        return Selection(self.geo, f.faces.kind, f.faces.ids, recipe)

    def slots(self, width=None) -> FeatureList:
        """Straight slots: two concave half-cylinders joined by two tangent flat walls (plus a floor
        when blind). ``width`` = value or (min, max)."""
        width = _length_range(self.geo, width, "width")
        out = []
        for s_ in self._all_slots():
            w = s_.params["width"]
            if width is not None:
                lo, hi = (width, width) if np.isscalar(width) else width
                t = max(1e-6 * w, _tol(self.geo))
                if not lo - t <= w <= hi + t:
                    continue
            out.append(s_)
        return FeatureList(self.geo, "slots", out, _clean({"width": width}))

    def notches(self, max_radius=None) -> FeatureList:
        """Partial holes cut by an outer face (half holes, edge notches): concave cylinders that are
        neither a hole, a slot end nor a fillet (not tangent to their neighbours)."""
        from .ops import _is_hole

        g, ft, a = self.geo, self.geo.face_table, self.geo.adjacency
        max_radius = _length(g, max_radius, "max_radius")
        taken = {int(f) for h in self._all_holes() for f in h.faces.ids}
        taken |= {int(f) for s_ in self._all_slots() for f in s_.faces.ids}
        out = []
        for f in range(1, g.n_faces + 1):
            if ft.type[f - 1] != "cylinder" or f in taken or not _is_hole(g, f):
                continue
            r = float(ft.radius[f - 1])
            if max_radius is not None and r > max_radius * (1 + 1e-9):
                continue
            span = _ang_span(g, f)
            if span >= 359.0:
                continue
            if sum(1 for _b, e in _neighbors(g, f) if a.edge_angle[e - 1] < ANGLE_TANGENT) >= 2:
                continue  # tangent on both sides: a fillet
            out.append(Feature("notch", Selection(g, "face", [f], None),
                               {"radius": r, "span_deg": float(span), "axis_dir": ft.axis_dir[f - 1]}))
        return FeatureList(g, "notches", out, _clean({"max_radius": max_radius}))

    # ---- small / defective geometry --------------------------------------------------
    def short_edges(self, max_length, exclude_recognised: bool = False) -> FeatureList:
        """Edges shorter than ``max_length`` (seams and degenerate edges left out). With
        ``exclude_recognised``, edges lying only on recognised holes, slots, fillets and chamfers are
        left out too (those are counted as features)."""
        g, et, a = self.geo, self.geo.edge_table, self.geo.adjacency
        max_length = _length(g, max_length, "max_length")
        skip: set[int] = set()
        if exclude_recognised:
            mine = {int(f) for h in self._all_holes() for f in h.faces.ids}
            mine |= {int(f) for s_ in self._all_slots() for f in s_.faces.ids}
            for fl in (self.fillets(), self.chamfers()):
                mine |= {int(f) for f in fl.faces.tolist()}
            for e in range(1, g.n_edges + 1):
                fs = [int(x) for x in a.edge_faces.row(e).tolist()]
                if fs and any(f in mine for f in fs):
                    skip.add(e)
        out = [Feature("short_edge", Selection(g, "edge", [e], None), {"length": float(et.length[e - 1])})
               for e in range(1, g.n_edges + 1)
               if et.length[e - 1] < float(max_length) and not et.degenerated[e - 1] and not a.edge_is_seam[e - 1]
               and e not in skip]
        return FeatureList(g, "short_edges", out, {"max_length": float(max_length),
                                                   "exclude_recognised": exclude_recognised or None}, entity="edge")

    def small_faces(self, max_area) -> FeatureList:
        g, ft = self.geo, self.geo.face_table
        max_area = _length(g, max_area, "max_area", power=2)
        out = [Feature("small_face", Selection(g, "face", [f], None), {"area": float(ft.area[f - 1])})
               for f in range(1, g.n_faces + 1) if ft.area[f - 1] < float(max_area)]
        return FeatureList(g, "small_faces", out, {"max_area": float(max_area)})

    def slivers(self, max_width, exclude_recognised: bool = True) -> FeatureList:
        """Thin faces (width = 2 area / perimeter) that are not fillets, chamfers or hole faces."""
        g, ft = self.geo, self.geo.face_table
        max_width = _length(g, max_width, "max_width")
        perim = _perimeters(g)
        skip = set()
        if exclude_recognised:
            for fl in (self.fillets(), self.chamfers(max_width=max_width)):
                skip |= set(fl.faces.tolist())
            skip |= {int(f) for h in self._all_holes() for f in h.faces.ids}
        out = []
        for f in range(1, g.n_faces + 1):
            w = _strip_width(float(ft.area[f - 1]), float(perim[f - 1]))
            if w < float(max_width) and f not in skip:
                out.append(Feature("sliver", Selection(g, "face", [f], None),
                                   {"width": float(w), "area": float(ft.area[f - 1])}))
        return FeatureList(g, "slivers", out, {"max_width": float(max_width),
                                                 "exclude_recognised": exclude_recognised})

    def steps(self, max_height) -> FeatureList:
        """Thin pads/pockets: a ring of sliver side faces (height < max_height) closing around one
        face (the pad top or pocket floor). Removing all of it (``m.defeature(...faces)``) works where
        removing only the slivers cannot."""
        g, a = self.geo, self.geo.adjacency
        max_height = _length(g, max_height, "max_height")
        sl = {int(f) for f in self.slivers(max_height).faces.ids}
        perim = _perimeters(g)
        seen, out = set(), []
        for f in sorted(sl):
            if f in seen:
                continue
            comp, stack = [], [f]
            seen.add(f)
            while stack:
                x = stack.pop()
                comp.append(x)
                for b, _e in _neighbors(g, x):
                    if b in sl and b not in seen:
                        seen.add(b)
                        stack.append(b)
            cset = set(comp)
            around = {b for x in comp for b, _e in _neighbors(g, x) if b not in cset}
            caps = []
            for c in around:
                ring = [e for e in a.face_edges.row(c) if not a.edge_is_seam[e - 1]]
                if ring and all(set(a.edge_faces.row(e).tolist()) & cset for e in ring):
                    caps.append(c)
            if len(caps) != 1:
                continue  # not a closed pad/pocket: leave it to the slivers list
            h = float(np.mean([_strip_width(float(g.face_table.area[x - 1]), float(perim[x - 1])) for x in comp]))
            cap = caps[0]
            out.append(Feature("step", Selection(g, "face", sorted(cset | {cap}), None),
                               {"height": h, "cap": cap, "n_side_faces": len(comp)}))
        out += self._outer_grooves(sl)
        taken = {int(f) for x in out for f in x.faces.ids}
        for gr in self.grooves(max_height):  # O-ring face grooves shallower than the limit
            if not {int(f) for f in gr.faces.ids} & taken:
                out.append(Feature("step", gr.faces, {"height": gr.params["depth"], "face_groove": True,
                                                       **{k: gr.params[k] for k in ("outer_radius", "inner_radius")}}))
        return FeatureList(g, "steps", out, {"max_height": float(max_height)})

    def _outer_grooves(self, sl: set) -> list:
        """External grooves (a circlip groove on a shaft): a band of a convex cylinder between two sliver
        walls square to its axis, each stepping out to a wider coaxial convex cylinder - a thin ring
        like a step; removing its three faces fills it."""
        from ..core.ops import _is_hole

        g, a, ft = self.geo, self.geo.adjacency, self.geo.face_table
        tol = _tol(g)
        out = []
        for f in range(1, g.n_faces + 1):
            if ft.type[f - 1] != "cylinder" or _is_hole(g, f):
                continue
            nb = {b for b, e in _neighbors(g, f) if not a.edge_is_seam[e - 1]}
            if len(nb) != 2 or not nb <= sl:
                continue
            d = np.asarray(ft.axis_dir[f - 1], float)
            o = np.asarray(ft.axis_origin[f - 1], float)
            r = float(ft.radius[f - 1])
            ok = True
            for w in nb:
                if ft.type[w - 1] != "plane" or abs(abs(float(np.dot(ft.normal[w - 1], d))) - 1) > 1e-9:
                    ok = False
                    break
                outer = [x for x, _e in _neighbors(g, w) if x != f]
                for x in outer:
                    v = np.asarray(ft.axis_origin[x - 1], float) - o
                    if ft.type[x - 1] != "cylinder" or _is_hole(g, x) or float(ft.radius[x - 1]) <= r * (1 + 1e-6) \
                            or np.linalg.norm(v - np.dot(v, d) * d) > 1e3 * tol:
                        ok = False
                        break
                if not ok or not outer:
                    ok = False
                    break
            if not ok:
                continue
            t0, t1 = _cyl_range(g, f, d, o)
            R = min(float(ft.radius[x - 1]) for w in nb for x, _e in _neighbors(g, w) if x != f)
            out.append(Feature("step", Selection(g, "face", sorted(nb | {f}), None),
                               {"height": R - r, "width": t1 - t0, "cap": f, "n_side_faces": 2,
                                "groove": True, "diameter": 2 * r}))
        return out

    def spotfaces(self, max_depth) -> FeatureList:
        """Counterbores shallower than ``max_depth`` (spot faces, thin seat bands) as features of their
        own - the band's wall and floor (and floor round): removing them leaves the hole and its bore,
        with the entry face closed over the band."""
        g = self.geo
        max_depth = _length(g, max_depth, "max_depth")
        out = []
        for h in self._all_holes():
            p = h.params
            for cb in p.get("counterbores") or []:
                if not cb["depth"] < float(max_depth) * (1 - 1e-9):
                    continue
                r_cb = float(cb["radius"])
                faces = list(cb.get("faces") or [])  # (a seat that runs out: its floor and walls, recorded)
                for s_ in [] if faces else (p.get("segments") or []):
                    k = s_["kind"]
                    if k == "cylinder" and abs(s_["radius"] - r_cb) <= 1e-9 * max(r_cb, 1.0) and s_.get("at_open_end"):
                        faces += s_["faces"]
                    elif k == "annulus" and abs(s_.get("r_out", 0.0) - r_cb) <= 1e-6 * max(r_cb, 1.0):
                        faces += s_["faces"]
                    elif k == "torus" and _blend_concave(g, s_["faces"][0]) and s_.get("radius", 0) < cb["depth"] * 2:
                        faces += s_["faces"]
                if faces:
                    out.append(Feature("spotface", Selection(g, "face", sorted(set(faces)), None),
                                       {"radius": r_cb, "depth": float(cb["depth"]), "hole_diameter": p["diameter"],
                                        "axis_dir": p["axis_dir"]}))
        return FeatureList(g, "spotfaces", out, {"max_depth": float(max_depth)})

    def mesh_blockers(self, size) -> dict[str, FeatureList]:
        """Features that would force elements much smaller than ``size``: candidates for
        ``m.defeature(...)`` / ``m.fill_holes(...)`` or for ``mesh_geometry(merge=[...])``."""
        h = _length(self.geo, size, "size")
        return {"fillets": self.fillets(max_radius=0.5 * h), "chamfers": self.chamfers(max_width=0.5 * h),
                "holes": self.holes(diameter=(0.0, 0.5 * h)), "slots": self.slots(width=(0.0, 0.5 * h)),
                "steps": self.steps(0.25 * h), "spotfaces": self.spotfaces(0.25 * h),
                "slivers": self.slivers(0.25 * h), "short_edges": self.short_edges(0.25 * h)}

    def summary(self, small: float | None = None) -> dict:
        """Feature counts, and short edges / slivers below ``small`` that are not part of a recognised
        feature. Default ``small``: 1 % of the part's size, at most a quarter of its thinnest overall
        extent (a plate's own thickness edges and side faces are not defects). For what blocks a mesh
        of a given size, see :meth:`mesh_blockers`."""
        if small is not None:
            s = _length(self.geo, small, "small")
        else:
            thin, diag = _own_extents(self.geo)
            s = min(0.01 * diag, 0.25 * thin) if thin > 0 else 0.01 * diag
        out = {"holes": len(self.holes()), "slots": len(self.slots()), "notches": len(self.notches()),
               "fillets": len(self.fillets()), "chamfers": len(self.chamfers()),
               f"short_edges<{s:.3g}": len(self.short_edges(s, exclude_recognised=True)),
               f"slivers<{s:.3g}": len(self.slivers(s))}
        ke = self.knife_edges()
        if ke:
            out["knife_edges"] = len(ke)
        for k_, fl in (("grooves", self.grooves()), ("tapered_bores", self.tapered_bores())):
            if len(fl):
                out[k_] = len(fl)
        return out

    def knife_edges(self) -> FeatureList:
        """Countersinks that go right through the part, leaving no bore (a 100° countersink deeper than
        the sheet is thick): a drawing error to check - listed, never removed silently."""
        if "knife" in self._cache:
            return self._cache["knife"]
        g, ft, a = self.geo, self.geo.face_table, self.geo.adjacency
        in_holes = {int(f) for h in self._all_holes() for f in h.faces.ids}
        out = []
        for f in range(1, g.n_faces + 1):
            if ft.type[f - 1] != "cone" or f in in_holes or not _is_concave_cone(g, f):
                continue
            e = [x for x in a.face_edges.row(f) if g.edge_table.type[x - 1] == "circle"
                 and not g.edge_table.degenerated[x - 1]]
            if len(e) != 2:
                continue
            rads = sorted(float(g.edge_table.radius[x - 1]) for x in e)
            if rads[0] <= 1e3 * _tol(g):
                continue
            # both rims open on the part's faces (no bore below): a knife edge
            nb = {b for b, _e in _neighbors(g, f)}
            if any(ft.type[b - 1] == "cylinder" and _opens_into_bore(g, b) for b in nb):
                continue
            ha = abs(float(ft.half_angle[f - 1]))
            if ha < 30.0:  # a slim cone through the part is a tapered bore (tapered_bores()), no countersink
                continue
            out.append(Feature("knife_edge", Selection(g, "face", [f], None),
                               {"radius": rads[0], "outer_radius": rads[1], "half_angle": ha,
                                "axis_dir": np.asarray(ft.axis_dir[f - 1], float)}))
        fl = FeatureList(g, "knife_edges", out, {})
        self._cache["knife"] = fl
        return fl


def _strip_width(area: float, perim: float) -> float:
    """Width of a face as a strip: the smaller root of x^2 - (P/2) x + A (exact for a rectangle, also
    developed on a cylinder - a pad's side wall); 2A/P where that has no root."""
    half = 0.5 * perim
    disc = half * half - 4.0 * area
    if disc >= 0:
        return float((half - np.sqrt(disc)) / 2)
    return float(2 * area / max(perim, 1e-300))


def _own_extents(g) -> tuple[float, float]:
    """(thinnest overall extent, diagonal) of the part in its own frame (principal axes of inertia):
    the same whether the part is modelled square to the axes or rotated."""
    bb = np.asarray(g.bounding_box(), float)
    box = bb[3:] - bb[:3]
    V = np.asarray(g.vertex_xyz, float).reshape(-1, 3)
    try:
        if len(V) < 4:
            raise ValueError
        c, I_ = g.inertia_frame()
        _w, E = np.linalg.eigh(np.asarray(I_, float))
        ext = np.ptp((V - np.asarray(c, float)) @ E, axis=0)
        from scipy.spatial import ConvexHull
        from scipy.spatial.distance import pdist

        H = V[ConvexHull(V).vertices] if len(V) >= 4 else V
        if len(H) > 1500:
            H = H[np.linspace(0, len(H) - 1, 1500).astype(int)]
        return float(ext.min()), float(pdist(H).max())  # (the part's own diameter: any orientation)
    except Exception:  # noqa: BLE001 - the box then
        return float(box.min()), float(np.linalg.norm(box))


def _clean(d: dict) -> dict:
    return {k: (list(v) if isinstance(v, tuple) else v) for k, v in d.items() if v is not None}


def _perimeters(g) -> np.ndarray:
    a, et = g.adjacency, g.edge_table
    out = np.zeros(g.n_faces)
    for f in range(1, g.n_faces + 1):
        e = a.face_edges.row(f)
        e = e[~a.edge_is_seam[e - 1]]
        out[f - 1] = et.length[e - 1].sum()
    return out


def _is_concave_cone(g, f: int) -> bool:
    ft = g.face_table
    o, d, p, n = ft.axis_origin[f - 1], ft.axis_dir[f - 1], ft.point[f - 1], ft.normal[f - 1]
    v = p - o
    radial = v - np.dot(v, d) * d
    return bool(np.dot(radial, n) < 0)


def _blend_concave(g, f: int) -> bool:
    ft = g.face_table
    t, p, n = ft.type[f - 1], ft.point[f - 1], ft.normal[f - 1]
    o, d = ft.axis_origin[f - 1], ft.axis_dir[f - 1]
    if t == "cylinder":
        return _is_concave_cone(g, f)
    if t == "sphere":
        return bool(np.dot(o - p, n) > 0)
    v = p - o  # torus: centre of the tube cross-section nearest to p
    radial = v - np.dot(v, d) * d
    c = o + ft.radius[f - 1] * radial / max(np.linalg.norm(radial), 1e-300)
    return bool(np.dot(c - p, n) > 0)


def _axial_range(g, f: int, d, o) -> tuple[float, float]:
    a = g.adjacency
    e = a.face_edges.row(f)
    pts = np.vstack([g.edge_table.midpoint[e - 1], g.vertex_xyz[a.edge_vertices.rows_of(e) - 1]])
    pts = pts[~np.isnan(pts).any(axis=1)]
    t = (pts - o) @ d
    return float(t.min()), float(t.max())


def _group_axes(keys, L):
    """Group (face, dir, foot point) by common axis line in O(n log n) (KD-tree on the 6-D key;
    the exact test is applied to every candidate)."""
    from scipy.spatial import cKDTree

    groups: list[list[int]] = []
    reps: list[tuple[np.ndarray, np.ndarray]] = []
    if not keys:
        return groups, reps
    D = np.array([k[1] for k in keys])
    O = np.array([k[2] for k in keys])
    # 1e-9 on |cos| is ~4.5e-5 rad; scale directions so that angle and offset tolerances are comparable
    X = np.hstack([D * (1e-6 * L / 4.5e-5), O])
    tree = cKDTree(X)
    rep_of = np.full(len(keys), -1)
    for i, (f, d, o) in enumerate(keys):
        if rep_of[i] >= 0:
            groups[rep_of[i]].append(f)
            continue
        rep_of[i] = len(groups)
        groups.append([f])
        reps.append((d, o))
        for j in tree.query_ball_point(X[i], r=2e-6 * L + 1e-300):
            if j > i and rep_of[j] < 0 and abs(abs(np.dot(D[j], d)) - 1) < 1e-9 \
                    and np.linalg.norm(O[j] - o) < 1e-6 * L:
                rep_of[j] = rep_of[i]
    return groups, reps


def _components(g, faces: list[int], d, o, tol) -> list[list[int]]:
    """Connect coaxial hole faces, including the planar annuli / bottoms that join them."""
    ft, a = g.face_table, g.adjacency
    member = set(faces)
    # planar faces perpendicular to the axis whose circular edges are all coaxial
    extra = set()
    for f in faces:
        for b, _e in _neighbors(g, f):
            if b in member or ft.type[b - 1] != "plane":
                continue
            if abs(abs(np.dot(ft.normal[b - 1], d)) - 1) > 1e-6:
                continue
            edges = a.face_edges.row(b)
            ok = True
            n_circ = 0
            for e in edges:
                if g.edge_table.type[e - 1] == "line":  # a floor piece beside a bore it breaks into (a
                    nb_ = [x for x in a.edge_faces.row(e).tolist() if x != b]  # cavity milled into a gallery)
                    if nb_ and all(ft.type[x - 1] == "cylinder" and _opens_into_bore(g, x)
                                   and abs(float(np.dot(ft.axis_dir[x - 1], d))) < 1e-6 for x in nb_):
                        continue
                    ok = False
                    break
                if g.edge_table.type[e - 1] != "circle":
                    ok = False
                    break
                n_circ += 1
                # every edge must border a hole face: a counterbore step or a bottom, not e.g. the top
                # of a boss around a hole (whose outer circle borders the boss's convex cylinder)
                if not set(a.edge_faces.row(e).tolist()) & member:
                    ok = False
                    break
                c = g.edge_table.center[e - 1]
                v = c - o
                if np.linalg.norm(v - np.dot(v, d) * d) > 1e3 * tol:
                    ok = False
                    break
            if ok and n_circ:
                extra.add(b)
    allf = member | extra
    seen, out = set(), []
    for f in sorted(allf):
        if f in seen:
            continue
        comp, stack = [], [f]
        seen.add(f)
        while stack:
            x = stack.pop()
            comp.append(x)
            for b, _e in _neighbors(g, x):
                if b in allf and b not in seen:
                    seen.add(b)
                    stack.append(b)
        out.append(sorted(comp))
    return out


def _rings_round(g, f: int, b: int, d, o) -> bool:
    """Face ``f`` meets bore face ``b`` all the way round the axis (a rim band, not a piece of another
    feature the bore cuts through)."""
    a = g.adjacency
    shared = set(a.face_edges.row(f).tolist()) & set(a.face_edges.row(b).tolist())
    if not shared:
        return False
    pts = np.vstack([_edge_points(g, int(e), 48) for e in shared])
    v = pts - o
    v = v - np.outer(v @ d, d)
    e1 = v[int(np.argmax(np.linalg.norm(v, axis=1)))]
    e1 = e1 / max(np.linalg.norm(e1), 1e-300)
    e2 = np.cross(d, e1)
    ang = np.degrees(np.arctan2(v @ e2, v @ e1)) % 360.0
    return len(set((ang // 10).astype(int).tolist())) >= 36


def _opens_into_bore(g, f: int) -> bool:
    """Face ``f`` (one a hole opens on) is another hole's bore: a concave cylinder."""
    from ..core.ops import _is_hole

    return g.face_table.type[f - 1] == "cylinder" and bool(_is_hole(g, f))


def _axis_meets(g, f: int, o, d) -> list[float]:
    """Axial positions (from ``o`` along ``d``) where the axis line meets the surface of face ``f``
    (untrimmed: the hole has cut the face away where its axis meets it)."""
    from OCP.BRep import BRep_Tool
    from OCP.Geom import Geom_Line
    from OCP.GeomAPI import GeomAPI_IntCS
    from OCP.gp import gp_Dir, gp_Pnt

    o, d = np.asarray(o, float), np.asarray(d, float)
    it = GeomAPI_IntCS(Geom_Line(gp_Pnt(*map(float, o)), gp_Dir(*map(float, d))),
                       BRep_Tool.Surface_s(g.shape_of("face", int(f))))
    if not it.IsDone():
        return []
    out = []
    for i in range(1, it.NbPoints() + 1):
        q = it.Point(i)
        out.append(float((np.array([q.X(), q.Y(), q.Z()]) - o) @ d))
    return out


def _edge_points(g, e: int, n: int = 24) -> np.ndarray:
    from OCP.BRepAdaptor import BRepAdaptor_Curve

    c = BRepAdaptor_Curve(g.shape_of("edge", int(e)))
    u0, u1 = c.FirstParameter(), c.LastParameter()
    out = []
    for u in np.linspace(u0, u1, n):
        q = c.Value(float(u))
        out.append((q.X(), q.Y(), q.Z()))
    return np.array(out)


def _edge_range(g, e: int, fn, n: int = 32) -> tuple[float, float]:
    """(min, max) of ``fn`` (point -> number) along edge ``e``: sampled, then each extreme refined
    by golden-section search on the curve parameter (to ~1e-12 of the edge: the trims of inclined or
    curved entries are no circles, and their sampled extremes are off by up to ~1e-3 of the rim)."""
    from OCP.BRepAdaptor import BRepAdaptor_Curve

    c = BRepAdaptor_Curve(g.shape_of("edge", int(e)))
    u0, u1 = c.FirstParameter(), c.LastParameter()

    def f(u):
        q = c.Value(float(u))
        return float(fn(np.array([q.X(), q.Y(), q.Z()])))

    us = np.linspace(u0, u1, n)
    vs = np.array([f(u) for u in us])
    out = []
    for sign in (1.0, -1.0):  # min, then max
        k = int(np.argmin(sign * vs))
        a_, b_ = us[max(k - 1, 0)], us[min(k + 1, n - 1)]
        gr = 0.6180339887498949
        x1, x2 = b_ - gr * (b_ - a_), a_ + gr * (b_ - a_)
        f1, f2 = sign * f(x1), sign * f(x2)
        for _ in range(40):
            if f1 < f2:
                b_, x2, f2 = x2, x1, f1
                x1 = b_ - gr * (b_ - a_)
                f1 = sign * f(x1)
            else:
                a_, x1, f1 = x1, x2, f2
                x2 = a_ + gr * (b_ - a_)
                f2 = sign * f(x2)
        out.append(sign * min(sign * vs[k], f1, f2))
    return out[0], out[1]


def _flat_circle(g, e: int, d) -> bool:
    """Edge ``e`` is a circle in a plane square to ``d`` (constant along ``d``)."""
    if g.edge_table.type[e - 1] != "circle":
        return False
    from OCP.BRepAdaptor import BRepAdaptor_Curve

    try:
        n = BRepAdaptor_Curve(g.shape_of("edge", int(e))).Circle().Axis().Direction()
    except Exception:  # noqa: BLE001
        return False
    return abs(abs(n.X() * d[0] + n.Y() * d[1] + n.Z() * d[2]) - 1.0) < 1e-12


def _cyl_range(g, f: int, d, o) -> tuple[float, float]:
    """Axial extent of a face from its edges: exact for lines and square circles, refined extremes
    for the trims of inclined or curved entries ((u, v) bounding boxes of spline p-curves
    overshoot)."""
    a = g.adjacency
    t = []
    for e in a.face_edges.row(f):
        e = int(e)
        if g.edge_table.degenerated[e - 1]:
            continue
        if g.edge_table.type[e - 1] == "line" or _flat_circle(g, e, d):
            t += ((_edge_points(g, e, 2) - o) @ d).tolist()
        else:
            t += list(_edge_range(g, e, lambda q: float((q - o) @ d)))
    if not t:
        return _axial_range(g, f, d, o)
    return float(min(t)), float(max(t))


def _radial_range(g, edges, d, o) -> tuple[float, float]:
    """(min, max) distance from the axis (o, d) over ``edges`` (circles square to it exact)."""
    lo, hi = np.inf, -np.inf

    def rad(q):
        v = q - o
        return float(np.linalg.norm(v - (v @ d) * d))

    for e in edges:
        e = int(e)
        if g.edge_table.degenerated[e - 1]:
            continue
        if g.edge_table.type[e - 1] == "line":
            vals = [rad(q) for q in _edge_points(g, e, 2)]
            r0, r1 = min(vals), max(vals)
        elif _flat_circle(g, e, d):
            r0 = r1 = rad(_edge_points(g, e, 2)[0])
        else:
            r0, r1 = _edge_range(g, e, rad)
        lo, hi = min(lo, r0), max(hi, r1)
    return lo, hi


def _edge_break(g, seg) -> bool:
    """A small break of a hole's rim: a convex round, or an open cone whose radial size is at most a
    0.4 of the radius it starts from (C1 on a Ø6; a screw's countersink is as wide as the bore or wider)."""
    if seg["kind"] == "torus":
        return not _blend_concave(g, seg["faces"][0])
    if seg["kind"] == "cone" and seg.get("open") and seg["r_min"] > 0:
        return seg["r_max"] - seg["r_min"] <= BREAK_RATIO * seg["r_min"]
    return False


def _coaxial_face(g, f: int, d, o) -> bool:
    ft = g.face_table
    if ft.type[f - 1] not in ("cylinder", "cone", "torus"):
        return True
    v = ft.axis_origin[f - 1] - o
    return (abs(abs(float(np.dot(ft.axis_dir[f - 1], d))) - 1) < 1e-9
            and np.linalg.norm(v - np.dot(v, d) * d) < 1e-6 * max(g.size, 1.0))


def _describe_hole(g, comp: list[int], d, o, tol, axis_group=None) -> Feature | None:
    ft, a = g.face_table, g.adjacency
    foreign = {f for f in comp if not _coaxial_face(g, f, d, o)}  # a floor on another surface
    cyl = [f for f in comp if ft.type[f - 1] == "cylinder" and f not in foreign]
    if not cyl:
        return None
    # each cylinder radius must close to 360 degrees
    by_r: dict[float, list[int]] = {}
    for f in cyl:
        r = float(ft.radius[f - 1])
        k = next((x for x in by_r if abs(x - r) <= 1e-6 * max(r, 1.0)), r)
        by_r.setdefault(k, []).append(f)
    for fs in by_r.values():
        span = sum(_ang_span(g, f) for f in fs)
        if span < 359.0 or abs(span / 360.0 - round(span / 360.0)) > 0.01:
            return None
    member = set(comp)
    segs, t_all = [], []
    for f in comp:
        typ = ft.type[f - 1]
        t0, t1 = _cyl_range(g, f, d, o) if typ == "cylinder" and f not in foreign else _axial_range(g, f, d, o)
        t_all += [t0, t1]
        if f in foreign:
            segs.append({"kind": "floor", "faces": [f], "t0": t0, "t1": t1})
        elif typ == "cylinder":
            segs.append({"kind": "cylinder", "faces": [f], "radius": float(ft.radius[f - 1]), "t0": t0, "t1": t1})
        elif typ == "cone":
            e = a.face_edges.row(f)
            rads = [float(g.edge_table.radius[x - 1]) for x in e
                    if g.edge_table.type[x - 1] == "circle" and not g.edge_table.degenerated[x - 1]]
            rads = [r for r in rads if r > 1e3 * tol]  # an apex may come as a zero-radius circle
            ha = abs(float(ft.half_angle[f - 1]))  # OCC's semi-angle sign depends on the parametrisation
            tip = len(rads) < 2  # apex closes the cone: drill point
            trimmed = False
            r_max = max(rads) if rads else 0.0
            r_min = 0.0 if tip else min(rads)
            if any(g.edge_table.type[x - 1] not in ("circle", "line") and not g.edge_table.degenerated[x - 1]
                   for x in e):  # a rim that is no circle (a chamfer meeting a curved face): not an apex -
                lo_, hi_ = _radial_range(g, e, d, o)  # its radii from the boundary
                tip = lo_ <= 1e3 * tol
                # its only circle at the bore, narrowing away from it: what is left of a drill point that
                # broke into a cross bore - not an exit chamfer (which widens towards the face it opens on)
                if not tip and rads and abs(hi_ - max(rads)) <= 1e-6 * max(1.0, hi_) and lo_ < hi_ - 1e3 * tol:
                    tip = True
                r_min, r_max = (0.0 if tip else lo_), hi_
                trimmed = True
            slant = (r_max - r_min) / max(np.sin(np.radians(ha)), 1e-12)
            rims = {}  # axial place of its widest and narrowest circle (which way it widens)
            for x in e:
                if g.edge_table.type[x - 1] == "circle" and not g.edge_table.degenerated[x - 1]:
                    rims[float(g.edge_table.radius[x - 1])] = float(np.mean(_edge_points(g, int(x), 3) @ d - o @ d))
            segs.append({"kind": "cone", "faces": [f], "half_angle": ha, "r_min": r_min, "r_max": r_max,
                         "t0": t0, "t1": t1, "slant": float(slant), "open": not tip, "tip": tip,
                         "trimmed": trimmed, "rims": rims})
        elif typ in ("torus", "sphere"):
            segs.append({"kind": typ, "faces": [f], "radius": float(ft.radius2[f - 1] if typ == "torus"
                                                                    else ft.radius[f - 1]), "t0": t0, "t1": t1})
        elif typ != "plane":  # a freeform rim break (taken in by the hole finder): a chamfer-like band
            r_min, r_max = _radial_range(g, a.face_edges.row(f), d, o)
            slant = float(ft.area[f - 1]) / (np.pi * (r_min + r_max))  # band width
            ha = float(np.degrees(np.arcsin(min(1.0, (r_max - r_min) / max(slant, 1e-300)))))
            if abs(ha - 45.0) <= 5.0:  # (an estimate from the band's area: a chamfer of a curved rim is 45°)
                ha = 45.0
            r_max = r_min + float(f"{r_max - r_min:.3g}")  # its leg, to drawing precision
            segs.append({"kind": "cone", "faces": [f], "half_angle": ha, "r_min": r_min, "r_max": r_max,
                         "t0": t0, "t1": t1, "slant": slant, "open": True, "tip": False, "freeform": True})
        else:
            e = a.face_edges.row(f)
            rads = sorted(float(g.edge_table.radius[x - 1]) for x in e if g.edge_table.type[x - 1] == "circle")
            segs.append({"kind": "disk" if len(set(np.round(rads, 9))) == 1 else "annulus", "faces": [f],
                         "r_in": rads[0], "r_out": rads[-1], "t0": t0, "t1": t1})
    tmin, tmax = min(t_all), max(t_all)
    span = tmax - tmin
    # open ends = where the hole meets faces outside it; an end without such edges is closed,
    # whatever closes it (flat, drill point, ball end, filleted bottom, anything else)
    entry_t, entry_faces, entry_by = [], set(), []
    for f in comp:
        for b, e in _neighbors(g, f):
            if b in member:
                continue
            entry_faces.add(b)
            pts = _edge_points(g, e)
            ts_ = ((pts - o) @ d).tolist()
            entry_t += ts_
            entry_by += [(t_, b) for t_ in ts_]
    # an end is open when an entry edge reaches it (inclined entries are sampled along the edge)
    eps = max(1e-6 * max(g.size, 1.0), 0.05 * span)
    open_lo = bool(entry_t) and min(entry_t) <= tmin + eps
    open_hi = bool(entry_t) and max(entry_t) >= tmax - eps

    def into_other_hole(b):  # another hole's bore or drill point
        return _opens_into_bore(g, b) or (ft.type[b - 1] == "cone" and _is_concave_cone(g, b))

    # a drill point that another hole broke into (two drill points that meet: a drilled elbow) still ends
    # the drilling there - blind, as drilled, not open
    for end_, t_end in (("min", tmin), ("max", tmax)):
        tip_here = any(s_["kind"] == "cone" and s_.get("tip") and abs((s_["t0"] if end_ == "min" else s_["t1"])
                                                                     - t_end) <= eps for s_ in segs)
        near = {b for t_, b in entry_by if abs(t_ - t_end) <= eps}
        if tip_here and near and all(into_other_hole(b) for b in near):
            if end_ == "min" and open_hi:
                open_lo = False
            elif end_ == "max" and open_lo:
                open_hi = False
    through = open_lo and open_hi
    if not (open_lo or open_hi):
        return None  # a closed cavity, not a hole
    closed_t = tmax if open_lo else tmin
    # a bore that opens at one end onto a ring-shaped face round a coaxial island (the island's convex wall
    # inside it): an O-ring face groove whose floor is that ring
    from ..core.ops import _is_hole as _is_bore

    cyl_r = {round(s_["radius"], 9) for s_ in segs if s_["kind"] == "cylinder"}
    if through and len(cyl_r) == 1 and all(s_["kind"] == "cylinder" for s_ in segs):
        R_ = next(iter(cyl_r))
        for F in entry_faces:
            if ft.type[F - 1] != "plane" or abs(abs(float(np.dot(ft.normal[F - 1], d))) - 1) > 1e-9:
                continue
            circ = [e for e in a.face_edges.row(F) if g.edge_table.type[e - 1] == "circle"
                    and not g.edge_table.degenerated[e - 1]]
            if len(circ) != 2 or len(a.face_edges.row(F)) != 2:
                continue
            rr = sorted(float(g.edge_table.radius[e - 1]) for e in circ)
            if abs(rr[1] - R_) > 1e-6 * max(1.0, R_) or rr[0] >= rr[1]:
                continue
            isl = [b for b, _e in _neighbors(g, F) if ft.type[b - 1] == "cylinder" and not _is_bore(g, b)
                   and _coaxial_face(g, b, d, o) and abs(float(ft.radius[b - 1]) - rr[0]) <= 1e-6 * max(1.0, rr[0])]
            if not isl:
                continue
            t_floor = float(np.dot(ft.point[F - 1] - o, d))
            t_mouth = tmax if abs(tmax - t_floor) >= abs(t_floor - tmin) else tmin
            return Feature("groove", Selection(g, "face", sorted(member | {int(F)}), None),
                           {"outer_radius": rr[1], "inner_radius": rr[0], "depth": abs(t_mouth - t_floor),
                            "axis_dir": d, "axis_origin": o, "t_range": (tmin, tmax), "face_groove": True,
                            "center": o + t_mouth * d, "island": isl})
    # a ring-shaped floor round a coaxial island (the convex wall inside it is no hole wall): an O-ring face
    # groove, not a hole - listed by grooves(), never as a hole running through
    from ..core.ops import _is_hole

    for s_ in segs:
        if s_["kind"] != "annulus":
            continue
        isl = [b for b, _e in _neighbors(g, s_["faces"][0]) if b not in member and ft.type[b - 1] == "cylinder"
               and not _is_hole(g, b) and _coaxial_face(g, b, d, o)
               and abs(float(ft.radius[b - 1]) - s_["r_in"]) <= 1e-6 * max(1.0, s_["r_in"])]
        walls = [x for x in segs if x["kind"] == "cylinder" and abs(x["radius"] - s_["r_out"]) <= 1e-6 * max(
            1.0, x["radius"])]
        if isl and walls and len([x for x in segs if x["kind"] == "cylinder"]) == len(walls):
            t_floor = 0.5 * (s_["t0"] + s_["t1"])
            t_mouth = tmax if abs(tmax - t_floor) >= abs(t_floor - tmin) else tmin
            return Feature("groove", Selection(g, "face", sorted(member), None),
                           {"outer_radius": s_["r_out"], "inner_radius": s_["r_in"], "depth": abs(t_mouth - t_floor),
                            "axis_dir": d, "axis_origin": o, "t_range": (tmin, tmax), "face_groove": True,
                            "center": o + t_mouth * d, "island": isl})
    # where the axis meets the faces the hole opens on, per open end (an inclined or curved entry): a
    # chamfer or countersink trimmed by such a face is sized there, as drawn, not by its widest point
    end_t: dict = {}
    need = any(s_.get("trimmed") for s_ in segs) or not [
        f for f in entry_faces if ft.type[f - 1] == "plane" and abs(abs(float(np.dot(ft.normal[f - 1], d))) - 1) < 1e-9]
    for end_, is_open, t_end in (("min", open_lo, tmin), ("max", open_hi, tmax)):
        if not (is_open and need):
            continue
        ts_ = [t for F in entry_faces if not _opens_into_bore(g, F) for t in _axis_meets(g, F, o, d)
               if abs(t - t_end) <= max(0.5 * span, eps)]
        if ts_:
            end_t[end_] = min(ts_, key=lambda t: abs(t - t_end))
    for s_ in segs:
        if s_["kind"] != "cone" or not s_.get("trimmed") or s_["tip"]:
            continue
        end_ = "min" if abs(s_["t0"] - tmin) <= abs(tmax - s_["t1"]) else "max"
        if end_ not in end_t:
            continue
        t_in = s_["t1"] if end_ == "min" else s_["t0"]
        r_e = s_["r_min"] + abs(end_t[end_] - t_in) * np.tan(np.radians(s_["half_angle"]))
        if s_["r_min"] < r_e < s_["r_max"]:
            s_["r_max"] = float(r_e)
            s_["slant"] = float((r_e - s_["r_min"]) / max(np.sin(np.radians(s_["half_angle"])), 1e-12))
    # (a cross hole opening into a bore - a radial port into a gland bore - is no open end of it)
    real_entry = {F for F in entry_faces if not _opens_into_bore(g, F)} or entry_faces
    for s_ in segs:
        s_["at_open_end"] = bool(set(s_["faces"]) & {f for f in comp if any(
            b in real_entry for b, _e in _neighbors(g, f))})
    # a cone at the mouth that widens *into* the part (narrowest at the face it opens on) is an undercut,
    # not a chamfer or countersink: removing it as an edge break would close the mouth over the hole
    undercuts = []
    for s_ in segs:
        rims = s_.get("rims") or {}
        if s_["kind"] != "cone" or not s_.get("open") or not s_["at_open_end"] or len(rims) != 2:
            continue
        (r_lo, t_lo), (r_hi, t_hi) = sorted(rims.items())
        t_mouth = tmax if abs(tmax - 0.5 * (s_["t0"] + s_["t1"])) <= abs(0.5 * (s_["t0"] + s_["t1"]) - tmin) else tmin
        if abs(t_hi - t_mouth) > abs(t_lo - t_mouth) + 1e3 * tol:
            s_["kind"] = "undercut"
            nb_ = {x for f in s_["faces"] for x, _e in _neighbors(g, f)}  # (and the shoulder it stands on)
            sh = [f for x in segs if x["kind"] == "annulus" and set(x["faces"]) & nb_
                  and abs(x["r_out"] - r_hi) <= 1e-6 * max(1.0, r_hi) for f in x["faces"]]
            undercuts.append({"radius": r_hi, "r_mouth": r_lo, "depth": abs(t_hi - t_lo), "slant": s_["slant"],
                              "end": "max" if t_mouth == tmax else "min", "faces": list(s_["faces"]) + sh})
    # an edge break at the mouth (a convex round, or a cone that is small next to the bore it breaks)
    # does not move the mouth: the cylinder behind it is still at the open end (a counterbore with a
    # rounded or chamfered rim is a counterbore)
    by_face = {f: s_ for s_ in segs for f in s_["faces"]}
    for s_ in segs:
        if s_["at_open_end"] and _edge_break(g, s_):
            for f in s_["faces"]:
                for b, _e in _neighbors(g, f):
                    t_ = by_face.get(b)
                    if t_ is not None and t_["kind"] == "cylinder":
                        t_["at_open_end"] = True
                        s_["breaks"] = t_["radius"]
    bottom = None
    if not through:
        near = [s_ for s_ in segs if s_["kind"] != "cylinder" and min(abs(s_["t0"] - closed_t),
                                                                     abs(s_["t1"] - closed_t)) <= eps]
        kinds = {s_["kind"] for s_ in near}
        bottom = ("ball" if "sphere" in kinds else "filleted" if "torus" in kinds else
                  "cone" if any(s_["kind"] == "cone" and s_["tip"] for s_ in near) else
                  "flat" if "disk" in kinds else "other")
    radius = min(s_["radius"] for s_ in segs if s_["kind"] == "cylinder")
    main = max((s_ for s_ in segs if s_["kind"] == "cylinder" and abs(s_["radius"] - radius) < 1e-9),
               key=lambda s_: s_["t1"] - s_["t0"])
    big = [s_ for s_ in segs if s_["kind"] == "cylinder" and s_["radius"] > radius * (1 + 1e-6)]
    cyls = [s_ for s_ in segs if s_["kind"] == "cylinder"]

    def narrower_beyond(b, side):  # a narrower bore between b and that end
        if side == "min":
            return any(c_["radius"] < b["radius"] * (1 - 1e-6) and c_["t1"] <= b["t0"] + eps for c_ in cyls)
        return any(c_["radius"] < b["radius"] * (1 - 1e-6) and c_["t0"] >= b["t1"] - eps for c_ in cyls)

    cb_c, grooves = [], []
    for s_ in big:  # a wider bore open to one end (through wider ones) is a step of a counterbore;
        if s_["at_open_end"]:  # with narrower bores on both sides it is a groove
            cb_c.append(s_)
            continue
        free = [e_ for e_ in ("min", "max") if not narrower_beyond(s_, e_) and (open_lo if e_ == "min" else open_hi)]
        if len(free) == 1:
            s_["step"] = free[0]
            cb_c.append(s_)
        else:
            grooves.append({"radius": s_["radius"], "width": s_["t1"] - s_["t0"], "t0": s_["t0"]})
    cb = None
    # depths are measured from the entry *plane* where there is one: a counterbore that also cuts into
    # a fillet or a wall reaches higher on one side, but the drawing depth is from the flat face
    ft_ = g.face_table
    planes_t = [float(np.dot(ft_.point[f - 1] - o, d)) for f in entry_faces
                if ft_.type[f - 1] == "plane" and abs(abs(float(np.dot(ft_.normal[f - 1], d))) - 1) < 1e-9]

    def cb_ref(b, end):  # the entry plane above a counterbore - past a rim chamfer or round (as drawn)
        reach = 0.25 * b["radius"] + eps
        if end == "max":
            ts = [t for t in planes_t if b["t0"] + eps < t <= b["t1"] + reach]
            return max(ts) if ts else end_t.get("max", b["t1"])  # (inclined/curved: where the axis enters)
        ts = [t for t in planes_t if b["t0"] - reach <= t < b["t1"] - eps]
        return min(ts) if ts else end_t.get("min", b["t0"])

    def with_floor(b):  # a round in the floor corner belongs to the depth (to the floor, as drawn)
        nb = {x for f in b["faces"] for x, _e in _neighbors(g, f)}
        for t_ in segs:
            if t_["kind"] == "torus" and set(t_["faces"]) & nb and _blend_concave(g, t_["faces"][0]):
                b = dict(b, t0=min(b["t0"], t_["t0"]), t1=max(b["t1"], t_["t1"]))
        return b

    cbs, t_ref = [], {}
    # a spot face that runs out of the side of a small round boss (or breaks into a neighbouring
    # counterbore): its floor (a plane square to the axis round the bore) borders wider coaxial walls that
    # do not close - its depth is from where the axis meets the boss, the floor is the seat (first: the
    # counterbores below it are as deep as from there)
    run_out: dict = {}
    in_hole: set[int] = set()
    entry_swap: dict[int, set] = {}
    for end_, is_open in (("min", open_lo), ("max", open_hi)):
        if not is_open:
            continue
        for F in entry_faces:
            if ft_.type[F - 1] != "plane" or abs(abs(float(np.dot(ft_.normal[F - 1], d))) - 1) > 1e-9:
                continue
            tF = float(np.dot(ft_.point[F - 1] - o, d))
            if abs(tF - (tmin if end_ == "min" else tmax)) > eps:
                continue
            walls = []  # (the wider walls on this axis - the hole finder's axis group - that touch F:
            for b in axis_group or ():  # not F's neighbours, which on a plate are every other hole)
                if b in member or ft_.type[b - 1] != "cylinder" or float(ft_.radius[b - 1]) <= radius * (1 + 1e-6):
                    continue
                if F in {x for x, _e in _neighbors(g, b)} and _opens_into_bore(g, b):
                    walls.append(b)
            if not walls or len({round(float(ft_.radius[b - 1]), 9) for b in walls}) != 1:
                continue
            outer = {x for b in walls for x, _e in _neighbors(g, b) if x != F and x not in member and x not in walls}
            sgn = -1.0 if end_ == "min" else 1.0
            hits = [t for x in outer for t in _axis_meets(g, x, o, d) if sgn * (t - tF) > 1e3 * tol]
            if not hits:
                continue
            t_top = min(hits, key=lambda t: abs(t - tF))
            R = float(ft_.radius[walls[0] - 1])
            t_ref[end_] = t_top
            run_out[end_] = t_top - tmin
            # a counterbore that only "runs out" into a neighbouring hole (its walls border nothing but the
            # entry face and other bores) is a whole counterbore cut by that hole: part of this hole, so
            # filling the hole fills it (a seat running out of a boss's side stays a spot face of its own)
            cut_only = all(_opens_into_bore(g, x) or (ft_.type[x - 1] == "plane" and abs(abs(float(np.dot(
                ft_.normal[x - 1], d))) - 1) <= 1e-9) for x in outer)
            if cut_only:
                in_hole |= {int(F), *map(int, walls)}
                tops = {int(x) for x in outer if ft_.type[x - 1] == "plane"}
                if tops:  # the hole now opens on the face above the counterbore, not on its floor
                    entry_swap[int(F)] = tops
            cbs.append({"radius": R, "depth": abs(t_top - tF), "end": end_, "runs_out": not cut_only,
                        "faces": sorted({int(F), *map(int, walls)})})  # (its floor and walls: spotfaces())
            break
    outer = sorted((s_ for s_ in cb_c if "step" not in s_), key=lambda s_: -s_["radius"])
    for b in outer:
        b = with_floor(b)
        end = "min" if abs(b["t0"] - tmin) <= abs(tmax - b["t1"]) else "max"
        t_ref.setdefault(end, cb_ref(b, end))
        cb_ = {"radius": b["radius"], "depth": (t_ref[end] - b["t0"]) if end == "max" else
               (b["t1"] - t_ref[end]), "end": end}
        nb_ = {x for f in b["faces"] for x, _e in _neighbors(g, f)}
        for s_ in segs:  # a cone from this wall straight down to the bore: a counterdrill's floor
            if s_["kind"] == "cone" and not s_.get("tip") and set(s_["faces"]) & nb_ \
                    and abs(s_["r_max"] - b["radius"]) <= 1e-6 * max(1.0, b["radius"]) \
                    and abs(s_["r_min"] - radius) <= 1e-6 * max(1.0, radius) and s_["half_angle"] >= 30.0:
                cb_["floor_angle"] = 2.0 * float(s_["half_angle"])
        cbs.append(cb_)
    for b in (s_ for s_ in cb_c if "step" in s_):  # inner steps: depth from the same entry plane
        b, end = with_floor(b), b["step"]
        ref = t_ref.get(end, tmax if end == "max" else tmin)
        cbs.append({"radius": b["radius"], "depth": (ref - b["t0"]) if end == "max" else (b["t1"] - ref),
                    "end": end})
    merged: dict = {}  # one counterbore interrupted by a groove is one counterbore, as deep as its deepest piece
    for c_ in cbs:
        k_ = (round(c_["radius"] / max(radius, 1e-300), 6), c_["end"])
        if k_ not in merged or c_["depth"] > merged[k_]["depth"]:
            merged[k_] = c_
    cbs = sorted(merged.values(), key=lambda c_: -c_["radius"])
    if cbs:
        cb = {k: v for k, v in max(cbs, key=lambda c_: c_["radius"]).items() if k != "end"}
    def end_of(s_):  # which end of the hole a segment is at
        return "min" if abs(s_["t0"] - tmin) <= abs(tmax - s_["t1"]) else "max"

    def by_end(ss, size):  # the largest size per end
        out_: dict = {}
        for s_ in ss:
            e_ = end_of(s_)
            out_[e_] = max(out_.get(e_, 0.0), float(size(s_)))
        return out_

    cs = None
    open_cones = [s_ for s_ in segs if s_["kind"] == "cone" and s_["open"] and s_["at_open_end"]
                  and not _edge_break(g, s_)]
    for s_ in segs:  # a countersink in a counterbore's floor (a flat-head screw sunk in a counterbore)
        if s_["kind"] != "cone" or not s_["open"] or s_["at_open_end"] or s_.get("tip") or _edge_break(g, s_):
            continue
        nbf = {x for f in s_["faces"] for x, _e in _neighbors(g, f)}
        if any(x["kind"] == "annulus" and set(x["faces"]) & nbf
               and abs(x["r_in"] - s_["r_max"]) <= 1e-6 * max(1.0, s_["r_max"]) for x in segs):
            open_cones.append(s_)
    countersinks = []
    for e_ in ("min", "max"):
        here = [s_ for s_ in open_cones if end_of(s_) == e_]
        if here:
            c = max(here, key=lambda s_: s_["r_max"])
            countersinks.append({"radius": c["r_max"], "half_angle": c["half_angle"], "end": e_})
    if countersinks:
        cs = max(countersinks, key=lambda c_: c_["radius"])
    edge_chamfers = [s_ for s_ in segs if s_["kind"] == "cone" and s_["open"] and s_["at_open_end"]
                     and _edge_break(g, s_)]
    legs = by_end(edge_chamfers, lambda s_: s_["r_max"] - s_["r_min"])
    entry_chamfer = {"leg": max(legs.values()), "half_angle": edge_chamfers[0]["half_angle"], "ends": len(legs),
                     "by_end": legs} if edge_chamfers else None
    rounds = [s_ for s_ in segs if s_["kind"] == "torus" and s_["at_open_end"]
              and not _blend_concave(g, s_["faces"][0])]
    radii = by_end(rounds, lambda s_: s_["radius"])
    entry_round = {"radius": max(radii.values()), "ends": len(radii), "by_end": radii} if rounds else None
    cyl_t0 = min(s_["t0"] for s_ in segs if s_["kind"] == "cylinder")
    cyl_t1 = max(s_["t1"] for s_ in segs if s_["kind"] == "cylinder")
    bore_depth = main["t1"] - main["t0"]
    if not through:  # a drilled depth is from the entry plane (or where the axis meets a curved entry
        end_ = "min" if open_lo else "max"  # face), through a counterbore, edge break or countersink at
        t_open = tmin if open_lo else tmax  # the mouth, to the floor (the shoulder of a drill point)
        t_e = t_ref.get(end_)
        if t_e is None and planes_t:
            t_e = min(planes_t, key=lambda t: abs(t - t_open))
        if t_e is None:  # an inclined or curved entry: where the axis meets it
            t_e = end_t.get(end_)
        t_deep = (main["t0"] if open_hi else main["t1"]) if bottom not in ("flat", "filleted") else closed_t
        if t_e is not None:
            bore_depth = max(bore_depth, abs(t_e - t_deep))
    params = {"radius": radius, "diameter": 2 * radius, "axis_origin": o + d * tmin, "axis_dir": d,
              "depth": span, "bore_depth": bore_depth, "through": through,
              "bottom": bottom, "counterbore": cb, "counterbores": cbs, "countersink": cs,
              "countersinks": countersinks, "grooves": grooves, "undercuts": undercuts,
              "entry_round": entry_round, "entry_chamfer": entry_chamfer,
              "segments": segs, "closed_t": None if through else closed_t - tmin,
              "entry": Selection(g, "face", sorted((set(entry_faces) - set(entry_swap)) | {
                  x for v in entry_swap.values() for x in v}), None), "t_range": (tmin, tmax),
              "cyl_range": (cyl_t0 - tmin, cyl_t1 - tmin), "open_end": None if through else
              ("max" if open_hi else "min"), "run_out": run_out}
    return Feature("hole", Selection(g, "face", sorted(set(comp) | in_hole), None), params)


def _anchor(geo, f: Feature) -> np.ndarray:
    """Representative point of a feature: hole axis midpoint, else the area-weighted face centroid."""
    if f.kind == "hole":
        t0, t1 = f.params["t_range"]
        return np.asarray(f.params["axis_origin"]) + 0.5 * (t1 - t0) * np.asarray(f.params["axis_dir"])
    ids = np.asarray(f.faces.ids, np.int64)
    if f.faces.kind == "edge":
        return geo.edge_table.midpoint[ids - 1].mean(axis=0)
    A = geo.face_table.area[ids - 1]
    return (geo.face_table.centroid[ids - 1] * A[:, None]).sum(axis=0) / max(A.sum(), 1e-300)


def _feature_scale(f: Feature) -> float:
    """A feature's own size: hole/slot/fillet radius (largest step for holes), else half the diagonal
    of its faces' (edges') bounding box."""
    p = f.params
    if f.kind == "hole":
        return max([p["radius"]] + [c["radius"] for c in p.get("counterbores") or []]
                   + ([p["countersink"]["radius"]] if p.get("countersink") else []))
    if "radius" in p and p["radius"] is not None and np.isfinite(p["radius"]):
        return float(p["radius"])
    g = f.faces.geometry
    tab = g.edge_table if f.faces.kind == "edge" else g.face_table
    bb = tab.bbox[np.asarray(f.faces.ids, np.int64) - 1]
    return 0.5 * float(np.linalg.norm(bb[:, 3:].max(axis=0) - bb[:, :3].min(axis=0)))


def _main_radius(f: Feature) -> float | None:
    """The radius that identifies a feature across revisions (a hole's main bore, a fillet's
    radius); None for features without one."""
    r = f.params.get("radius")
    return float(r) if r is not None and np.isfinite(r) else None


PROBES_MAX = 8  # points on a recorded feature's faces (a fillet chain is re-found by them if it grows)


def _probes(geo, f: Feature):
    """Points on a feature's faces (one per face, up to PROBES_MAX) - for chains (fillets, chamfers),
    whose anchor moves when they grow; None for holes (their axis finds them)."""
    if f.kind == "hole" or f.faces.kind != "face":
        return None
    ids = np.asarray(f.faces.ids, np.int64)
    if len(ids) > PROBES_MAX:
        ids = ids[np.linspace(0, len(ids) - 1, PROBES_MAX).astype(int)]
    return [[float(c) for c in geo.face_table.point[i - 1]] for i in ids]


def _by_probes(geometry, fl, probes, radius):
    """The candidate whose faces hold most of the recorded probe points (at least half, and more
    than any other), or None."""
    from .select import entity_at

    owner = {int(x): k for k, f in enumerate(fl) for x in f.faces.ids}
    tol = max(1e-6 * max(geometry.size, 1.0), 0.05 * float(radius or 0.0))
    count: dict[int, int] = {}
    for q in probes:
        here = {owner[int(x)] for x in entity_at(geometry, "face", q, tol).ids if int(x) in owner}
        for k in here:
            count[k] = count.get(k, 0) + 1
    if not count:
        return None
    best = sorted(count.items(), key=lambda kv: -kv[1])
    if best[0][1] * 2 < len(probes) or (len(best) > 1 and best[1][1] == best[0][1]):
        return None
    return best[0][0]


def _candidates(geometry, kind: str, args: dict):
    """(features, anchors, KD-tree) of ``kind``/``args`` on this revision, cached on the finder so
    re-finding many recorded features costs one recognition and one tree."""
    from scipy.spatial import cKDTree

    finder = geometry.features
    key = ("_match", kind, json.dumps(args, sort_keys=True, default=float))
    c = finder._cache.get(key)
    if c is None:
        fl = recognise(geometry, kind, args)
        pts = np.array([_anchor(geometry, f) for f in fl], float).reshape(-1, 3)
        c = finder._cache[key] = (fl, pts, cKDTree(pts) if len(fl) else None)
    return c


def _hole_distance(h: Feature, p) -> float:
    """Distance from ``p`` to hole ``h``'s axis segment (0 anywhere on its axis inside the hole)."""
    o = np.asarray(h.params["axis_origin"], float)
    d = np.asarray(h.params["axis_dir"], float)
    d = d / np.linalg.norm(d)
    t0, t1 = h.params["t_range"]
    t = float(np.dot(p - o, d))
    lo, hi = min(0.0, t1 - t0), max(0.0, t1 - t0)
    gap = lo - t if t < lo else (t - hi if t > hi else 0.0)
    return float(np.hypot(np.linalg.norm((p - o) - t * d), gap))


def match_feature(geometry, kind: str, args: dict, point, recorded_size: float | None = None,
                  max_shift: float | None = None, recorded_radius: float | None = None,
                  notes: list | None = None, probes=None):
    """The feature of ``kind``/``args`` that is the recorded one at ``point``, or (None, reason).

    One rule for every replay (recipes, picked holes, generated scripts): the nearest candidate counts
    as the same feature moved if it is within the recorded feature's own size - its diameter (twice its
    radius, largest step for holes) - clearly nearer than the next candidate, and of about the same
    size (main radius within ``SIZE_RATIO``); otherwise the recorded feature is gone. A size change
    within that ratio is appended to ``notes``. ``max_shift`` overrides the size-based limit.

    The filters the pick was made with (``holes(diameter="9 mm").nearest(p)``) only served to make
    the pick: a hole opened up from Ø9 to Ø11 is still that hole. If no candidate passes them, the
    feature is looked for without them (same position and size rules) and the change is noted.

    ``probes`` (points recorded on a chain's faces): a fillet or chamfer chain that holds most of them
    is the recorded one even if it grew (its anchor moved more than its size)."""
    f, info = _match_feature(geometry, kind, args, point, recorded_size, max_shift, recorded_radius, notes,
                             probes)
    if f is not None or not args or recorded_radius is None:
        return f, info
    more: list[str] = []
    f2, info2 = _match_feature(geometry, kind, {}, point, recorded_size, max_shift, recorded_radius, more,
                               probes)
    flt = ", ".join(f"{k}={v!r}" for k, v in args.items())
    if f2 is None:  # (the reason of the search without the filter when none passes it at all)
        if str(info).startswith("no "):
            return f, f"{info2} (and none passes the filter it was picked with: {flt})"
        return f, info
    if notes is not None:
        notes.extend(more)
        notes.append(f"the {kind.rstrip('s')} no longer passes the filter it was picked with ({flt}) - "
                     f"taken as the same {kind.rstrip('s')}")
    return f2, info2


def _match_feature(geometry, kind: str, args: dict, point, recorded_size, max_shift, recorded_radius, notes,
                   probes=None):
    fl, pts, tree = _candidates(geometry, kind, args)
    name = kind.rstrip("s")
    if not len(fl):
        return None, f"no {kind} left on this revision"
    p = np.asarray(point, float)
    if probes and kind != "holes" and max_shift is None:  # a chain on the recorded faces (grown or not)
        k = _by_probes(geometry, fl, probes, recorded_radius)
        if k is not None:
            f = fl[k]
            r_new = _main_radius(f)
            q = (r_new / recorded_radius) if (recorded_radius and r_new) else 1.0
            if 1.0 / SIZE_RATIO <= q <= SIZE_RATIO:
                if abs(q - 1.0) > 1e-3 and notes is not None:
                    notes.append(f"the {name} changed size: R{recorded_radius:.4g} -> R{r_new:.4g}")
                dk = float(np.linalg.norm(np.asarray(_anchor(geometry, f), float) - p))
                if dk > 1e-6 * geometry.size and notes is not None:
                    notes.append(f"the {name} still runs over its recorded faces but grew or shrank")
                return f, dk
    if kind == "holes":  # a hole is a line segment: distance across its axis, plus beyond its ends
        dq, iq = tree.query(p, k=min(16, len(fl)))  # (a thicker plate moves a through hole's midpoint)
        iq = np.atleast_1d(iq)
        dd = np.array([_hole_distance(fl[int(i)], p) for i in iq])
        o_ = np.argsort(dd, kind="stable")
        d, idx = dd[o_][:2], iq[o_][:2]
    else:
        d, idx = tree.query(p, k=min(2, len(fl)))
        d, idx = np.atleast_1d(d), np.atleast_1d(idx)
    k, dk = int(idx[0]), float(d[0])
    f = fl[k]
    size = recorded_size if recorded_size is not None else _feature_scale(f)
    lim = max_shift if max_shift is not None else max(2.0 * size, 1e-6 * geometry.size)
    sym = "Ø" if kind == "holes" else "R"

    def _sz(r):
        return f"{sym}{(2 * r if kind == 'holes' else r):.4g}"

    if dk > lim:
        why = "the given max_shift" if max_shift is not None else (
            f"its size ({_sz(size)})" if kind == "holes" else f"twice its size ({size:.4g})")
        return None, (f"the recorded {name} is gone: the nearest {name} is {dk:.4g} away, more than "
                      f"{why} - not taken as the same {name} moved")
    if len(d) > 1 and dk > 1e-6 * geometry.size and float(d[1]) < 2.0 * dk:
        return None, (f"the recorded {name} is gone: the nearest candidates are {dk:.4g} and "
                      f"{float(d[1]):.4g} away - ambiguous")
    r_new = _main_radius(f)
    if recorded_radius is not None and r_new is not None and recorded_radius > 0:
        q = r_new / recorded_radius
        if q > SIZE_RATIO or q < 1.0 / SIZE_RATIO:
            return None, (f"the recorded {_sz(recorded_radius)} {name} is gone: the nearest {name}, "
                          f"{dk:.4g} away, is {_sz(r_new)} - a different {name}")
        if abs(q - 1.0) > 1e-3 and notes is not None:
            notes.append(f"the {name} changed size: {_sz(recorded_radius)} -> {_sz(r_new)}")
    return f, dk


def recognise_one(geometry, kind: str, args: dict, point, max_shift: float | None = None,
                  recorded_size: float | None = None, recorded_radius: float | None = None,
                  notes: list | None = None, probes=None) -> Feature:
    """Recipe hook for a single feature (see :func:`match_feature`); raises ValueError if gone."""
    f, info = match_feature(geometry, kind, args, point, recorded_size, max_shift, recorded_radius, notes,
                            probes=probes)
    if f is None:
        raise ValueError(info)
    return f


def recognise(geometry, kind: str, args: dict) -> FeatureList:
    """Recipe hook: re-run finder ``kind`` with ``args`` on ``geometry``."""
    finder = geometry.features
    fn = getattr(finder, kind, None)
    if fn is None or kind.startswith("_"):
        raise ValueError(f"unknown feature finder {kind!r}")
    kw = {k: (tuple(v) if isinstance(v, list) else v) for k, v in args.items()}
    return fn(**kw)
