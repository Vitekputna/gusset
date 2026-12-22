"""Pick-to-code: click faces in a viewer, get replayable query code.

The interactive window (``pick(geo)``) is a thin pyvista shell over :class:`PickSession`,
which holds all the logic and is fully scriptable/testable:

>>> s = PickSession(geo)                              # doctest: +SKIP
>>> s.click(face_id=12)                               # replace selection
>>> s.click(face_id=14, mode="add")                   # shift-click
>>> s.suggestions(12)                                 # ranked query alternatives
>>> print(s.code())                                   # code for the current selection
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..core.select import Selection, entity_at


@dataclass
class Suggestion:
    code: str
    selection: Selection
    note: str

    def __repr__(self) -> str:
        return f"{self.code}   # {len(self.selection)} face(s): {self.note}"


def _fmt(v: float) -> str:
    return f"{v:.6g}"


def suggest_queries(geo, face_id: int, point=None, root: str = "geo") -> list[Suggestion]:
    """Ranked query expressions that select ``face_id`` (most specific first).

    Every suggestion is verified: evaluating its code on ``geo`` gives exactly its selection,
    and the selection contains ``face_id``.
    """
    ft = geo.face_table
    i = int(face_id) - 1
    p = np.asarray(point if point is not None else ft.point[i], float)
    out: list[Suggestion] = []

    def add(sel: Selection, note: str):
        if face_id not in sel:
            return
        code = sel.to_code(root)
        if any(s.code == code for s in out):
            return
        out.append(Suggestion(code, sel, note))

    at = entity_at(geo, "face", p)
    if len(at) != 1:  # picked on an edge: use the face's own interior point
        at = entity_at(geo, "face", ft.point[i])
    add(at, "the picked face")
    t = ft.type[i]
    faces = geo.faces
    if t in ("cylinder", "cone", "sphere", "torus"):
        r = float(np.round(ft.radius[i], 6))
        same_r = faces.where(type=t, radius=r)
        add(same_r, f"all {t}s with radius {_fmt(r)}")
        if t in ("cylinder", "cone", "torus"):
            ax = np.round(ft.axis_dir[i], 6)
            ax = ax * (1 if ax[np.argmax(np.abs(ax))] > 0 else -1)
            add(faces.where(type=t, radius=r, axis=tuple(float(a) for a in ax)),
                f"{t}s with radius {_fmt(r)} along {tuple(float(a) for a in ax)}")
    elif t == "plane":
        n = np.round(ft.normal[i], 6)
        add(faces.where(normal=tuple(float(a) for a in n)), "planar faces with the same normal")
    sim = at.similar()
    if len(sim) > 1:
        add(sim, "geometrically identical faces")
    grown = at.grow("tangent")
    if len(grown) > 1:
        add(grown, "tangent-connected chain")
    grown30 = at.grow("angle", angle=30)
    if len(grown30) > len(grown):
        add(grown30, "connected within 30 deg")
    return out


class PickSession:
    """Selection state behind the pick viewer: click / shift-add / ctrl-remove / clear."""

    def __init__(self, geo, root: str = "geo"):
        self.geo = geo
        self.root = root
        self.parts: list[tuple[str, Selection]] = []  # ("+"|"-", selection)

    def suggestions(self, face_id: int, point=None) -> list[Suggestion]:
        return suggest_queries(self.geo, face_id, point, self.root)

    def click(self, face_id: int, point=None, mode: str = "replace", choice: int = 0) -> Selection:
        """Apply a pick; ``choice`` selects among :meth:`suggestions` (0 = picked face only)."""
        sug = self.suggestions(face_id, point)[choice]
        if mode == "replace":
            self.parts = [("+", sug.selection)]
        elif mode == "add":
            self.parts.append(("+", sug.selection))
        elif mode == "remove":
            self.parts.append(("-", sug.selection))
        else:
            raise ValueError("mode must be replace, add or remove")
        return self.selection

    def clear(self) -> None:
        self.parts = []

    @property
    def selection(self) -> Selection:
        sel = Selection(self.geo, "face", [], None)
        for sign, s in self.parts:
            sel = (sel | s) if sign == "+" else (sel - s)
        return sel

    def code(self) -> str:
        if not self.parts:
            return f'{self.root}.select("face", [])'
        expr = self.parts[0][1].to_code(self.root)
        for sign, s in self.parts[1:]:
            expr = f"({expr} {'|' if sign == '+' else '-'} {s.to_code(self.root)})"
        return expr


def pick(geo, root: str = "geo", choice_keys: str = "123456789"):  # pragma: no cover - interactive
    """Open an interactive picking window. Click = select, Shift = add, Ctrl = remove,
    number keys switch the last pick between suggested queries, ``c`` clears, ``p`` prints."""
    import pyvista as pv

    from .viewer import HIGHLIGHT, edges_polydata, geometry_polydata

    poly = geometry_polydata(geo)
    sess = PickSession(geo, root)
    p = pv.Plotter()
    p.add_mesh(poly, color="#b8c4cc", pickable=True)
    p.add_mesh(edges_polydata(geo), color="black", line_width=1.5, pickable=False)
    state = {"last": None, "actor": None}

    def redraw():
        if state["actor"] is not None:
            p.remove_actor(state["actor"])
        ids = sess.selection.ids
        if len(ids):
            cells = np.flatnonzero(np.isin(poly.cell_data["face_id"], ids))
            state["actor"] = p.add_mesh(poly.extract_cells(cells), color=HIGHLIGHT, pickable=False)
        print(sess.code())

    def on_pick(point, picker):
        cid = picker.GetCellId()
        if cid < 0:
            return
        fid = int(poly.cell_data["face_id"][cid])
        iren = p.iren.interactor
        mode = "add" if iren.GetShiftKey() else "remove" if iren.GetControlKey() else "replace"
        state["last"] = (fid, point, mode)
        sess.click(fid, point, mode)
        for k, s in enumerate(sess.suggestions(fid, point)):
            print(f"  [{k + 1}] {s!r}")
        redraw()

    def choose(k):
        if state["last"] is None:
            return
        fid, point, mode = state["last"]
        sess.parts.pop()
        sess.click(fid, point, mode if mode != "replace" or sess.parts else "replace", choice=k)
        redraw()

    p.enable_point_picking(on_pick, use_picker=True, show_message=False, left_clicking=True)
    for k, key in enumerate(choice_keys):
        p.add_key_event(key, lambda k=k: choose(k))
    p.add_key_event("c", lambda: (sess.clear(), redraw()))
    p.add_key_event("p", lambda: print(sess.code()))
    p.show()
    return sess
