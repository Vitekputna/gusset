"""G1: complete patch sets for three parts, defined purely by query script.

Each part ends with ``patches.check().ok`` — every face in exactly one patch.
"""

from __future__ import annotations

import gusset as gs
from gusset.testing import refmodels


def bracket(rev: str = "A") -> gs.Model:
    m = gs.Model("bracket")
    geo = m.import_cad(refmodels.get("bracket", **({} if rev == "A" else {"rev": rev})).path)
    f = geo.faces
    m.patches.add("bolt_holes", f.where(type="cylinder", radius=3.3), role="bolt")
    m.patches.add("pin_hole", f.where(type="cylinder", axis=(1, 0, 0)), role="load")
    m.patches.add("base_bottom", f.where(z=0), role="support")
    m.patches.add("inner_skin", geo.face_at((40, 25, 6)).grow("tangent"))  # base top+bend+upright
    m.patches.add("outer", m.patches.unassigned())
    washers = m.imprint_washers(m.patches["bolt_holes"], ratio=1.8)
    m.patches.add("washers", washers.washers, move=True, role="clamp")
    return m


def nozzle(rev: str = "A") -> gs.Model:
    m = gs.Model("nozzle")
    geo = m.import_cad(refmodels.get("flanged_nozzle", **({} if rev == "A" else {"rev": rev})).path)
    f = geo.faces
    m.patches.add("inner_wall", geo.face_at((0, 30, 5)).grow("tangent"), role="wetted")
    m.patches.add("bolt_holes", f.where(type="cylinder", radius=4.0).similar(), role="bolt")
    m.patches.add("flange_front", f.where(type="plane", z=0), role="interface")
    m.patches.add("outlet", f.where(type="plane", z=150))
    m.patches.add("flange_rim", f.where(type="cylinder", radius=70.0))
    m.patches.add("outer_wall", geo.face_at((0, 34, 15)).grow("tangent", stop_at=m.patches["flange_rim"]))
    m.patches.add("flange_back", m.patches.unassigned().where(type="plane", z=10))
    return m


def panel(rev: str = "A") -> gs.Model:
    m = gs.Model("panel")
    geo = m.import_cad(refmodels.get("stiffened_panel", **({} if rev == "A" else {"rev": rev})).path)
    f = geo.faces
    m.patches.add("skin_outer", f.where(z=0), role="pressure")
    m.patches.add("rib_tops", f.where(type="plane", normal=(0, 0, 1), z=(3, None)))
    m.patches.add("ends", f.where(normal=(1, 0, 0)) | f.where(normal=(-1, 0, 0)), role="support")
    m.patches.add("sides", f.where(normal=(0, 1, 0), y=50) | f.where(normal=(0, -1, 0), y=-50))
    m.patches.add("inner", m.patches.unassigned())
    return m


PARTS = {"bracket": bracket, "nozzle": nozzle, "panel": panel}


def revise(name: str) -> tuple[gs.Model, dict]:
    """Build rev A by script, then swap in rev B (the G1 revision scenario)."""
    m = PARTS[name]("A")
    src = {"bracket": ("bracket", {}), "nozzle": ("flanged_nozzle", {}), "panel": ("stiffened_panel", {})}[name]
    rep = m.replace_geometry(refmodels.get(src[0], rev="B").path)
    return m, rep

if __name__ == "__main__":
    for name, build in PARTS.items():
        m = build()
        print(name, m.patches.summary())
        print(m.patches.check())
