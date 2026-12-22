"""Solver-neutral structural FE problem.

Everything is defined on geometry selections (patches, queries) and resolved onto the mesh
only at :meth:`Problem.build`, so a re-mesh never invalidates the setup. After a geometry operation or a
CAD revision patches are taken as the model holds them now, other selections are followed through the
recorded history, and what cannot be followed is an error that names it (``fem/carry.py``). When the
revision came in other coordinates, :meth:`Problem.follow_part` takes points and loads along.

>>> prob = fem.Problem(model)                                                        # doctest: +SKIP
>>> prob.solid_section("body", model.materials["steel"], geo.solids)
>>> pin = prob.distributing_coupling("pin", ref=(3, 25, 30), on=model.patches["pin"])  # RBE3
>>> prob.fix("clamp", model.patches["washers"], dofs="xyz")
>>> prob.static("pull", loads=[prob.force(pin, (0, 0, "-1 kN"))])
>>> prob.modal("modes", n_modes=6)
>>> prob.validate("nastran").raise_if_errors(); prob.export("nastran", "bracket.bdf")
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from ..core.fields import Field
from ..core.materials import Material
from ..core.select import Selection, fmt_pt
from ..core.sets import GEOMETRY_KINDS, EntitySet
from . import surface

DOF_NAMES = {"x": 1, "y": 2, "z": 3, "rx": 4, "ry": 5, "rz": 6}


def parse_dofs(dofs: str | tuple | list) -> str:
    """'xyz' / 'all' / '123' / ('x', 'rz') -> Nastran component string like '123'."""
    if isinstance(dofs, str):
        s = dofs.strip().lower()
        if s == "all":
            return "123456"
        if s.isdigit():
            if any(c not in "123456" for c in s):
                raise ValueError(f"bad dof string {dofs!r}")
            return "".join(sorted(set(s)))
        out = set()
        i = 0
        while i < len(s):
            if s[i] == "r" and i + 1 < len(s) and s[i + 1] in "xyz":
                out.add(DOF_NAMES["r" + s[i + 1]])
                i += 2
            elif s[i] in "xyz":
                out.add(DOF_NAMES[s[i]])
                i += 1
            elif s[i] in " ,":
                i += 1
            else:
                raise ValueError(f"bad dof string {dofs!r}")
        return "".join(str(d) for d in sorted(out))
    return parse_dofs(" ".join(str(d) for d in dofs))


class ProblemError(ValueError):
    pass


# ======================================================================================
# definition objects
# ======================================================================================

@dataclass
class Section:
    name: str
    kind: str  # solid | shell
    material: Material
    region: EntitySet
    thickness: float | None = None
    offset: float = 0.0
    id: int = 0


@dataclass
class RefPoint:
    name: str
    xyz: np.ndarray
    node_id: int | None = None  # set at build
    rev: int | None = None  # geometry revision whose axes xyz is given in


@dataclass
class NodeRegion:
    """Mesh nodes of geometry ``entities`` (faces / edges of the model) that lie inside an axis-aligned
    ``box`` (xmin ymin zmin xmax ymax zmax), plus every node of ``also`` - resolved on the mesh when
    the problem is built (a chunk's attachment to the shell around it)."""
    entities: EntitySet
    box: np.ndarray
    also: EntitySet | None = None
    name: str = ""

    @property
    def kind(self) -> str:
        return "node_region"

    def __len__(self) -> int:
        return len(self.entities) + (len(self.also) if self.also is not None else 0)

    def resolve(self, mesh) -> np.ndarray:
        ids = mesh.nodes_on(self.entities.kind, self.entities).ids if len(self.entities) else np.zeros(0, np.int64)
        X = mesh.coords(ids) if len(ids) else np.zeros((0, 3))
        b = np.asarray(self.box, float)
        inside = np.all(X >= b[:3], axis=1) & np.all(X <= b[3:], axis=1) if len(ids) else np.zeros(0, bool)
        out = set(np.asarray(ids)[inside].tolist())
        if self.also is not None and len(self.also):
            out |= set(mesh.nodes_on(self.also.kind, self.also).ids.tolist())
        return np.array(sorted(out), dtype=np.int64)

    def __repr__(self) -> str:
        box = np.round(self.box, 4).tolist()
        return f"<NodeRegion nodes of {len(self.entities)} {self.entities.kind}s in box {box}>"


@dataclass
class Coupling:
    name: str
    kind: str  # rigid (RBE2) | distributing (RBE3)
    ref: RefPoint
    on: EntitySet
    dofs: str
    weighting: str = "uniform"  # uniform | area (RBE3)
    rev: int | None = None


@dataclass
class PointMass:
    name: str
    at: RefPoint
    mass: float
    inertia: tuple | None = None  # (Ixx, Iyy, Izz, Ixy, Iyz, Izx) about the point
    rev: int | None = None


@dataclass
class Spring:
    """Six uncoupled springs between two reference points, in global axes: (kx, ky, kz) force per
    length and (krx, kry, krz) moment per radian (Nastran CELAS2, CalculiX SPRING2). A zero entry is
    no spring in that direction."""
    name: str
    a: RefPoint
    b: RefPoint
    k: tuple[float, float, float, float, float, float]
    rev: int | None = None


@dataclass
class Fix:
    name: str
    on: EntitySet | RefPoint
    dofs: str
    rev: int | None = None


@dataclass
class Load:
    kind: str  # force | moment | pressure | traction | gravity | nodal
    target: Any
    value: Any
    name: str = ""
    flip: tuple = ()  # shell faces whose normal points opposite to the intended side (pressure)
    rev: int | None = None  # geometry revision whose axes the vector is given in


@dataclass
class Step:
    name: str
    kind: str  # static | modal
    loads: list[Load] = field(default_factory=list)
    fixes: list[str] | None = None  # None = all fixes
    n_modes: int = 10
    f_min: float | None = None
    f_max: float | None = None


@dataclass
class Issues:
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    info: list[str] = field(default_factory=list)

    def __bool__(self) -> bool:
        return bool(self.errors)

    def raise_if_errors(self) -> None:
        if self.errors:
            raise ProblemError("problem is not valid:\n  " + "\n  ".join(self.errors))

    def __str__(self) -> str:
        parts = [f"ERROR: {e}" for e in self.errors] + [f"warning: {w}" for w in self.warnings] + \
            [f"info: {i}" for i in self.info]
        return "\n".join(parts) or "OK"

    __repr__ = __str__


# ======================================================================================
# resolved (mesh-level) data handed to backends
# ======================================================================================

@dataclass
class FEData:
    node_ids: np.ndarray
    xyz: np.ndarray
    blocks: list[tuple[str, np.ndarray, np.ndarray, int]]  # (type, eids, conn node ids, section id)
    sections: list[Section]
    materials: list[Material]
    ref_nodes: dict[str, tuple[int, np.ndarray]]
    rigid: list[tuple[int, int, str, np.ndarray]]  # (eid, ref nid, dofs, dependent nids)
    distributing: list[tuple[int, int, str, np.ndarray, np.ndarray]]  # (+ weights)
    masses: list[tuple[int, int, float, tuple | None]]
    fixes: dict[str, tuple[str, np.ndarray]]
    steps: list[dict]
    max_eid: int
    raw: dict[str, dict[str, list[str]]]
    springs: list[tuple[int, int, int, tuple]] = field(default_factory=list)  # (first eid, nid a, nid b, k)


def _flipped_shell_nodes(fe) -> list[int]:
    """Nodes where two shell elements meet in (nearly) one plane but face opposite ways."""
    pos = {int(n): i for i, n in enumerate(fe.node_ids)}
    by_node: dict[int, list] = {}
    for tname, _eids, conn, _sid in fe.blocks:
        if tname not in ("tri3", "tri6", "quad4", "quad8", "quad9"):
            continue
        conn = np.asarray(conn, np.int64)
        idx = np.vectorize(pos.get)(conn[:, :3])
        p0, p1, p2 = (fe.xyz[idx[:, k]] for k in range(3))
        n = np.cross(p1 - p0, p2 - p0)
        n /= np.maximum(np.linalg.norm(n, axis=1), 1e-300)[:, None]
        corners = conn[:, :4] if tname in ("quad4", "quad8", "quad9") else conn[:, :3]
        for row, nv in zip(corners, n, strict=True):
            for nd in row:
                by_node.setdefault(int(nd), []).append(nv)
    out = []
    for nd, ns in by_node.items():
        if len(ns) < 2:
            continue
        a_ = np.asarray(ns)
        if float((a_ @ a_.T).min()) < -0.95:
            out.append(nd)
    return sorted(out)


def _line_offset(on, ref):
    """For edges of a shell model that all lie on one straight line: (unit direction of the line, the
    reference point's offset from it, perpendicular to it); else None."""
    if not isinstance(on, Selection) or on.kind != "edge" or not len(on):
        return None
    g = on.geometry
    et = g.edge_table
    if any(et.type[int(e) - 1] != "line" for e in on.ids):
        return None
    from ..core.features import _edge_points

    pts = np.vstack([_edge_points(g, int(e), 2) for e in on.ids])
    d = pts[-1] - pts[0]
    if np.linalg.norm(d) == 0:
        return None
    d = d / np.linalg.norm(d)
    tol = 1e-6 * max(g.size, 1.0)
    v = pts - pts[0]
    if not np.all(np.linalg.norm(v - np.outer(v @ d, d), axis=1) <= tol):
        return None
    w = np.asarray(ref.xyz, float) - pts[0]
    return d, w - (w @ d) * d


class Problem:
    def __init__(self, model):
        self.model = model
        self.sections: dict[str, Section] = {}
        self.refs: dict[str, RefPoint] = {}
        self.couplings: dict[str, Coupling] = {}
        self.masses: dict[str, PointMass] = {}
        self.springs: dict[str, Spring] = {}
        self.fixes: dict[str, Fix] = {}
        self.steps: dict[str, Step] = {}
        self._raw: dict[str, dict[str, list[str]]] = {}
        self._followed: list[str] = []  # selections followed onto a new geometry that changed on the way

    # ---- helpers ------------------------------------------------------------------
    def _len(self, v) -> float:
        return float(self.model.units.to_model(v, "length"))

    def _sel(self, s, kinds=GEOMETRY_KINDS + ("node", "element")) -> EntitySet:
        if hasattr(s, "parts") and not isinstance(s, EntitySet):  # midsurface Mapped (faces + edges)
            if not s.parts:
                raise ProblemError(f"{s!r} maps to no shell entity")
            for part in s.parts:
                self._sel(part, kinds)
            return s
        if not isinstance(s, EntitySet):
            raise TypeError(f"expected a selection, got {type(s).__name__}")
        if s.kind not in kinds:
            raise TypeError(f"expected a selection of {kinds}, got {s.kind}")
        geo = self.model.geometry
        if s.kind in GEOMETRY_KINDS and s.owner is not None and s.owner is not geo:
            raise ProblemError("selection refers to an older geometry revision; use the patch (it is "
                               "carried forward) or re-select on model.geometry")
        if s.kind in GEOMETRY_KINDS and s.owner is None and geo is not None:  # ids of this geometry: say so
            return Selection(geo, s.kind, s.ids, s.recipe, s.name)
        return s

    @property
    def _rev(self) -> int | None:
        return None if self.model.geometry is None else self.model.geometry.revision

    def _unique(self, name: str, table: dict):
        if name in table:
            raise ProblemError(f"{name!r} already defined")

    def _ref(self, ref, name: str) -> RefPoint:
        if isinstance(ref, RefPoint):
            return ref
        if isinstance(ref, Coupling):
            return ref.ref
        if name in self.refs:
            raise ProblemError(f"reference point name {name!r} already used (couplings and point masses "
                               "share one namespace)")
        xyz = np.array([self._len(c) for c in ref], float)
        rp = RefPoint(name, xyz, rev=self._rev)
        self.refs[name] = rp
        return rp

    def _new_section_id(self) -> int:
        return max((s.id for s in self.sections.values()), default=0) + 1

    def remove(self, name: str) -> None:
        """Take a step, fix, spring, point mass, coupling or section out by name (to define it anew). A
        coupling goes with its reference point; it is refused while something still uses that point, as is a
        fix that a step names."""
        tables = [t for t in (self.steps, self.fixes, self.springs, self.masses, self.couplings, self.sections)
                  if name in t]
        if not tables:
            raise KeyError(f"nothing named {name!r} in this problem")
        if len(tables) > 1:
            kinds = [type(t[name]).__name__ for t in tables]
            raise ProblemError(f"{name!r} is the name of several things ({', '.join(kinds)}); delete it from its own "
                               "table (problem.steps, .fixes, .couplings, ...)")
        table = tables[0]
        if table is self.fixes:
            users = [st.name for st in self.steps.values() if st.fixes and name in st.fixes]
            if users:
                raise ProblemError(f"fix {name!r} is used by step(s) {users}")
        if table is self.couplings:
            ref = self.couplings[name].ref
            others = [c.name for c in self.couplings.values() if c.ref is ref and c.name != name]
            users = [f"mass {pm.name!r}" for pm in self.masses.values() if pm.at is ref] + \
                [f"spring {sp.name!r}" for sp in self.springs.values() if ref in (sp.a, sp.b)] + \
                [f"fix {f.name!r}" for f in self.fixes.values() if f.on is ref] + \
                [f"a load in step {st.name!r}" for st in self.steps.values()
                 if any(ld.target is ref for ld in st.loads)]
            if users and not others:
                raise ProblemError(f"coupling {name!r}: its reference point is used by {', '.join(users)}")
            if not others and self.refs.get(ref.name) is ref:
                del self.refs[ref.name]
        del table[name]

    # ---- sections -----------------------------------------------------------------
    def solid_section(self, name: str, material: Material | str, region: EntitySet) -> Section:
        """Solid elements in ``region`` (solids selection or element set)."""
        self._unique(name, self.sections)
        mat = self.model.materials[material] if isinstance(material, str) else material
        s = Section(name, "solid", mat, self._sel(region, ("solid", "element")), id=self._new_section_id())
        self.sections[name] = s
        return s

    def shell_section(self, name: str, material: Material | str, thickness, region: EntitySet,
                      offset=0.0) -> Section:
        """Shell elements on ``region`` faces (from a surface mesh) with ``thickness``. ``offset``:
        where the material's mid-plane lies relative to the nodes, along the normal of the region's
        geometry faces (a stepped plate's region from ``midsurface``: its ``offset`` attribute).
        Elements whose mesh normal opposes the face normal get the offset negated, so the material
        sits on the same side whatever the mesher's element orientation."""
        self._unique(name, self.sections)
        mat = self.model.materials[material] if isinstance(material, str) else material
        if not self._len(thickness) > 0:
            raise ProblemError(f"shell section {name!r}: thickness must be > 0")
        s = Section(name, "shell", mat, self._sel(region, ("face", "element")), self._len(thickness),
                    self._len(offset), id=self._new_section_id())
        self.sections[name] = s
        return s

    # ---- connections --------------------------------------------------------------
    def rigid_coupling(self, name: str, ref, on: EntitySet, dofs="all") -> Coupling:
        """Rigid spider (Nastran RBE2): ``on`` nodes follow the reference point rigidly."""
        self._unique(name, self.couplings)
        c = Coupling(name, "rigid", self._ref(ref, name), self._sel(on), parse_dofs(dofs), rev=self._rev)
        self.couplings[name] = c
        return c

    def distributing_coupling(self, name: str, ref, on: EntitySet, dofs="all",
                              weighting: str = "uniform") -> Coupling:
        """Load-distributing spider (Nastran RBE3): no added stiffness. ``dofs`` are the reference
        DOFs (REFC, default all six so moments and rotary inertia are carried); the spider nodes
        always use translations (C=123). ``weighting`` 'area' uses tributary areas."""
        self._unique(name, self.couplings)
        if weighting not in ("uniform", "area"):
            raise ProblemError("weighting must be 'uniform' or 'area'")
        if weighting == "area" and hasattr(on, "parts") and len(on.parts) > 1:
            raise ProblemError(f"coupling {name!r}: area weighting needs faces or edges, not both "
                               f"({on!r}); pass mapped.faces or mapped.edges")
        if hasattr(on, "parts") and len(on.parts) == 1:
            on = on.parts[0]
        c = Coupling(name, "distributing", self._ref(ref, name), self._sel(on), parse_dofs(dofs), weighting,
                     rev=self._rev)
        self.couplings[name] = c
        return c

    rbe2 = rigid_coupling
    rbe3 = distributing_coupling

    def point_mass(self, name: str, at, mass, inertia=None) -> PointMass:
        """Lumped mass at a reference point or coupling. ``inertia``: (Ixx, Iyy, Izz) or (Ixx, Iyy, Izz,
        Ixy, Iyz, Izx) about that point in global axes, the products as tensor components (Ixy = -int x y dm,
        as CAD programs list a moment-of-inertia matrix)."""
        self._unique(name, self.masses)
        m = float(self.model.units.to_model(mass, "mass"))
        inert = None if inertia is None else tuple(
            float(self.model.units.to_model(v, "mass_moment_of_inertia")) for v in inertia)
        if inert is not None:
            if len(inert) == 3:
                inert += (0.0, 0.0, 0.0)
            if len(inert) != 6:
                raise ProblemError(f"point mass {name!r}: inertia needs 3 values (Ixx, Iyy, Izz) or 6 (Ixx, Iyy, Izz, "
                                   f"Ixy, Iyz, Izx), got {len(inert)}")
        pm = PointMass(name, self._ref(at, name), m, inert, rev=self._rev)
        self.masses[name] = pm
        return pm

    def spring(self, name: str, a, b, k) -> Spring:
        """Springs between reference points ``a`` and ``b`` (RefPoints, couplings or coordinates) at
        the same location (a zero-length spring; scalar springs between separate points would not be
        in moment equilibrium): ``k`` = (kx, ky, kz[, krx, kry, krz]) in global axes - force per
        length, moment per radian - or one number for kx = ky = kz. Unit strings are accepted."""
        self._unique(name, self.springs)
        kk = [k] * 3 if np.isscalar(k) or isinstance(k, str) else list(k)
        if len(kk) not in (3, 6):
            raise ProblemError(f"spring {name!r}: k needs 3 or 6 values, got {len(kk)}")
        kk += [0.0] * (6 - len(kk))
        U = self.model.units
        vals = tuple([float(U.to_model(v, "stiffness")) if isinstance(v, str) else float(v) for v in kk[:3]]
                     + [float(U.to_model(v, "rotational_stiffness")) if isinstance(v, str) else float(v)
                        for v in kk[3:]])
        if any(v < 0 or not np.isfinite(v) for v in vals):
            raise ProblemError(f"spring {name!r}: stiffnesses must be finite and >= 0")
        sp = Spring(name, self._ref(a, f"{name}_a"), self._ref(b, f"{name}_b"), vals, rev=self._rev)
        if sp.a is sp.b:
            raise ProblemError(f"spring {name!r} connects a reference point to itself")
        gap = float(np.linalg.norm(sp.a.xyz - sp.b.xyz))
        size = self.model.geometry.size if self.model.geometry is not None else 1.0
        if gap > 1e-9 * max(size, 1.0):
            raise ProblemError(f"spring {name!r}: its points are {gap:.4g} apart - put both at one location "
                               "(a zero-length spring) and carry the lever arms with couplings")
        self.springs[name] = sp
        return sp

    def screw(self, name: str, a, b, *, stiffness=None, rotational=None):
        """A screw or pin joining two shell parts at their holes: a rigid spider on each part's hole
        (``a``, ``b``: mid edges or ``mid.map(bore faces)``), each to a reference point at the hole
        centre, and between the two points either a rigid link (``stiffness=None``: one spider over
        both holes) or springs (``stiffness`` = k or (kx, ky, kz); ``rotational`` = kr or 3 values,
        default none - a pin). Returns {"refs", "couplings", "spring"}."""
        ea, eb = self._screw_side(a, name), self._screw_side(b, name)
        ca, cb = self._centre(ea), self._centre(eb)
        if stiffness is None:
            from ..core.select import Selection

            both = Selection(ea.geometry, ea.kind, sorted(set(ea.ids.tolist()) | set(eb.ids.tolist())), None)
            c = self.rigid_coupling(name, 0.5 * (ca + cb), both)
            return {"refs": [c.ref], "couplings": [c], "spring": None}
        # both spiders end at one point between the holes: a zero-length spring (scalar springs between
        # separate points would not be in moment equilibrium; the spiders carry the lever arms)
        cm = 0.5 * (ca + cb)
        c1 = self.rigid_coupling(f"{name}_a", cm, ea)
        c2 = self.rigid_coupling(f"{name}_b", cm, eb)
        kt = [stiffness] * 3 if np.isscalar(stiffness) or isinstance(stiffness, str) else list(stiffness)
        kr = [0.0] * 3 if rotational is None else (
            [rotational] * 3 if np.isscalar(rotational) or isinstance(rotational, str) else list(rotational))
        sp = self.spring(name, c1.ref, c2.ref, kt + kr)
        return {"refs": [c1.ref, c2.ref], "couplings": [c1, c2], "spring": sp}

    def _screw_side(self, sel, name):
        if hasattr(sel, "parts") and not hasattr(sel, "ids"):  # Mapped: the hole edges
            sel = sel.edges if len(sel.edges) else sel.faces
        sel = self._sel(sel)
        if not len(sel):
            raise ProblemError(f"screw {name!r}: a hole side selects nothing")
        return sel

    def _centre(self, sel) -> np.ndarray:
        """Centre of a hole: circle centres of its edges (else the mean of edge/face centroids)."""
        g = sel.geometry
        if sel.kind == "edge":
            et = g.edge_table
            ids = np.asarray(sel.ids) - 1
            circ = [i for i in ids if et.type[i] == "circle"]
            if circ:
                return np.mean([et.center[i] for i in circ], axis=0)
            return np.average(et.midpoint[ids], axis=0, weights=et.length[ids])
        if sel.kind == "face":
            ft = g.face_table
            ids = np.asarray(sel.ids) - 1
            return np.average(ft.centroid[ids], axis=0, weights=ft.area[ids])
        raise ProblemError("screw: give the hole as mid edges or faces")

    # ---- constraints & loads ------------------------------------------------------
    def fix(self, name: str, on, dofs="xyz") -> Fix:
        """Zero displacement on ``on`` (faces/edges/vertices/node set or a reference point)."""
        self._unique(name, self.fixes)
        tgt = on if isinstance(on, (RefPoint, Coupling)) else self._sel(on)
        if isinstance(tgt, Coupling):
            tgt = tgt.ref
        f = Fix(name, tgt, parse_dofs(dofs), rev=self._rev)
        self.fixes[name] = f
        return f

    spc = fix

    def _vec(self, v, kind: str) -> np.ndarray:
        if isinstance(v, str):
            raise ProblemError("give vectors as 3 components, e.g. (0, 0, '-1 kN')")
        return np.array([float(self.model.units.to_model(c, kind)) for c in v])

    def force(self, target, vector, name: str = "") -> Load:
        """Force on a reference point/coupling (concentrated) or on faces (total force,
        spread as a uniform traction)."""
        if hasattr(target, "parts") and not isinstance(target, EntitySet):  # Mapped
            if not len(target.faces):
                raise ProblemError(f"force {name!r}: the solid faces {target.solid_faces} map to shell edges "
                                   "only; apply the force through a coupling on those edges")
            target = target.faces
        tgt = target.ref if isinstance(target, Coupling) else target
        if not isinstance(tgt, RefPoint):
            tgt = self._sel(tgt, ("face", "node"))
        return Load("force", tgt, self._vec(vector, "force"), name, rev=self._rev)

    def moment(self, target, vector, name: str = "") -> Load:
        tgt = target.ref if isinstance(target, Coupling) else target
        if not isinstance(tgt, RefPoint):
            raise ProblemError("moments need a reference point or coupling")
        return Load("moment", tgt, self._vec(vector, "moment"), name, rev=self._rev)

    def pressure(self, on: EntitySet, value, name: str = "") -> Load:
        """Pressure on faces (positive pushes into the material). ``value``: number/quantity, or
        a node :class:`~gusset.Field` (e.g. mapped CFD pressure) for a varying pressure.

        On shells "into the material" is against the element normal. A midsurface map
        (``mid.map(solid_faces)`` or its ``.faces``) carries the side: mid faces whose normal points
        the other way are flipped, so the load acts as it did on the solid face."""
        if hasattr(on, "parts") and not isinstance(on, EntitySet):  # Mapped
            if not len(on.faces):
                raise ProblemError(f"pressure {name!r}: the solid faces {on.solid_faces} map to shell edges "
                                   "only (plate sides / hole bores); apply a force on a coupling instead")
            on = on.faces
        on = self._sel(on, ("face",))
        if getattr(on, "mixed", ()):
            raise ProblemError(f"pressure {name!r}: mid faces {list(on.mixed)} stand for solid faces on both "
                               "sides of the plate (the pressures would cancel); map one side only")
        flip = tuple(getattr(on, "flipped", ()))
        if isinstance(value, Field):
            if value.location.value != "node":
                raise ProblemError("pressure fields must be node fields")
            val = value
        else:
            val = float(self.model.units.to_model(value, "pressure"))
        return Load("pressure", on, val, name, flip, rev=self._rev)

    def gravity(self, vector, name: str = "") -> Load:
        """Body acceleration load (Nastran GRAV semantics: the acceleration of gravity vector;
        e.g. (0, 0, '-9.81 m/s^2'), or 10 g lateral: ('10 g_0', 0, 0))."""
        return Load("gravity", None, self._vec(vector, "acceleration"), name, rev=self._rev)

    # ---- steps --------------------------------------------------------------------
    def static(self, name: str, loads: list[Load], fixes: list[str] | None = None) -> Step:
        self._unique(name, self.steps)
        st = Step(name, "static", list(loads), fixes)
        self.steps[name] = st
        return st

    def modal(self, name: str, n_modes: int = 10, f_min=None, f_max=None,
              fixes: list[str] | None = None) -> Step:
        self._unique(name, self.steps)
        U = self.model.units
        st = Step(name, "modal", [], fixes, int(n_modes),
                  None if f_min is None else float(U.to_model(f_min, "frequency")),
                  None if f_max is None else float(U.to_model(f_max, "frequency")))
        self.steps[name] = st
        return st

    # ---- solid -> shell ------------------------------------------------------------
    def shell_sections(self, mid, material: Material | str | None = None, prefix: str = "t") -> list[Section]:
        """One shell section per thickness group of a midsurface result (``mid.model`` must be this
        problem's model). ``material`` defaults to the model's only material."""
        mat = material
        if mat is None:
            mats = list(self.model.materials)
            if len(mats) != 1:
                raise ProblemError(f"{len(mats)} materials defined: pass material=")
            mat = mats[0]
        out = []
        for t, faces in mid.thickness_groups().items():
            out.append(self.shell_section(f"{prefix}{t:.6g}", mat, thickness=float(t),
                                          region=Selection(self.model.geometry, "face", faces.ids, None)))
        return out

    def to_shells(self, mid, *, side_loads: str = "error", keep_resultant: bool = True,
                  match_mass: bool = False, chunky_masses=False) -> Problem:
        """The same analysis on the midsurface model ``mid.model`` (from ``model.midsurface()``):
        shell sections per thickness (material of the solid section each plate came from), and every
        support, coupling, load and step carried over through ``mid.map`` - pressures keep their
        side, supports/couplings on plate sides or bores land on the mid edges. Reference points,
        point masses and gravity are copied. Anything that cannot be carried (node/element sets,
        pressure on plate sides / bores) raises ``ProblemError`` naming it (``side_loads="drop"`` leaves
        side faces out of a pressure, noted). Pressures keep their resultant: where mid faces run on
        under a joining wall (T joints) the pressure is scaled by solid area / mid area
        (``keep_resultant=False`` keeps the value and notes the change). ``match_mass=True`` scales
        the shell densities (copied materials ``<name>_shell``) so the shell model weighs what the
        solid does - for modal / gravity work when countersinks or joints make the mass ratio drift.
        Stepped plates keep their regions' offsets (one section per thickness, material and offset).
        ``chunky_masses=True`` (or ``"rigid"`` / ``"distributing"`` / ``"footprint"``) puts the material
        of each chunky region the midsurface left out (bosses, standoffs: ``mid.report["excluded_chunky"]``)
        back as a point mass at its centroid, coupled to the mid edges lying on its faces (a boss's
        counterbore edge in the plate above; rigid by default, ``"distributing"`` = RBE3).
        ``"footprint"`` couples it rigidly to every shell node where the chunk attaches (its box grown by
        half the thickness): it also gives back the chunk's stiffening of the plates
        around it, but CalculiX solves rigid couplings on many shell nodes slowly (rigid-body knots).
        ``.conversion`` on the returned problem lists what went where."""
        self._refresh()
        if mid.solid is not self.model.geometry:
            raise ProblemError("to_shells: the midsurface was extracted from another geometry revision than the model "
                               "has now; run model.midsurface() again")
        mm = mid.model
        out = Problem(mm)
        notes = []
        # sections: thickness x material of the solid section owning the source solid
        solid_mat = {}
        for sec in self.sections.values():
            if sec.kind != "solid":
                raise ProblemError(f"section {sec.name!r} is a {sec.kind} section; to_shells converts solid models")
            if sec.region.kind != "solid":
                raise ProblemError(f"section {sec.name!r} is defined on elements; define it on solids to convert")
            for sid in sec.region.ids:
                solid_mat[int(sid)] = sec.material
        sg = mid.solid
        a = sg.adjacency
        face_solid = {}
        for sid in range(1, sg.n_solids + 1):
            for f in a.solid_faces.row(sid):
                face_solid[int(f)] = sid
        groups: list[tuple[float, Material, list[int], float]] = []  # Material is not hashable
        offsets = getattr(mid, "offset", {}) or {}
        for f, t in sorted(mid.thickness.items()):
            mats = {id(m_): m_ for x in mid.source.get(f, [])
                    if (m_ := solid_mat.get(face_solid.get(int(x)))) is not None}
            if not mats:
                raise ProblemError(f"mid face {f}: its solid has no section")
            if len(mats) > 1:
                raise ProblemError(f"mid face {f} comes from solids with different materials")
            m_ = next(iter(mats.values()))
            o = float(offsets.get(f, 0.0))
            g = next((g for g in groups if g[1] is m_ and abs(g[0] - t) <= 1e-3 * max(g[0], t)
                      and abs(g[3] - o) <= 1e-9 * max(g[0], t, 1.0)), None)
            if g is None:
                groups.append((t, m_, [int(f)], o))
            else:
                g[2].append(int(f))
        n_mat = len({id(g[1]) for g in groups})
        ratio = float(mid.report.get("mass_ratio", 1.0)) if mid.report else 1.0
        if match_mass and np.isfinite(ratio) and ratio > 0 and abs(ratio - 1) > 1e-6:
            scaled = {}
            for g in groups:
                m0 = g[1]
                if id(m0) not in scaled:
                    if m0.rho is None:
                        raise ProblemError(f"match_mass: material {m0.name!r} has no density")
                    name = f"{m0.name}_shell"
                    mm.materials._m.pop(name, None)
                    props = {k: getattr(m0, k) for k in ("E", "nu", "G", "alpha", "k", "cp", "ref_temp",
                                                          "yield_strength", "ultimate_strength")
                             if getattr(m0, k) is not None}
                    scaled[id(m0)] = mm.materials.add(name, rho=m0.rho / ratio, extra=dict(m0.extra),
                                                      **{k: v for k, v in props.items() if k != "G"})
            groups = [(t, scaled[id(m0)], f, o) for t, m0, f, o in groups]
            notes.append(f"match_mass: shell densities x{1 / ratio:.4f} (shell area x thickness was "
                         f"{100 * ratio:.1f} % of the solid volume)")
        elif mid.report and abs(ratio - 1) > 0.02:
            notes.append(f"shell mass is {100 * ratio:.1f} % of the solid's; match_mass=True scales the densities")
        fl = (mid.report or {}).get("fillets_left_out")
        if fl:
            notes.append(f"{fl['count']} internal fillet(s) up to R{fl['max_radius']:.4g} are not in the shell: the "
                         "part is stiffer at its junctions than the shell (a compact bracket, R4 on 4-6 mm walls: "
                         "the solid without them deflects 7-12 % more, the shell 17-24 %); check compact parts "
                         "against the solid")
        for t, m_, faces, o in sorted(groups, key=lambda g: (g[0], g[1].name, g[3])):
            name = (f"shell_{m_.name}_t{t:.6g}" if n_mat > 1 else f"shell_t{t:.6g}") + (f"_o{o:+.6g}" if o else "")
            out.shell_section(name, m_, float(t), Selection(mm.geometry, "face", faces, None), offset=o)
            notes.append(f"section {name}: {len(faces)} mid face(s), t={t:.6g}, {m_.name}"
                         + (f", offset {o:+.6g} along the face normal (stepped plate region)" if o else ""))

        def conv(sel, what):
            if isinstance(sel, RefPoint):
                return sel
            if not isinstance(sel, EntitySet) or sel.kind != "face":
                kind = getattr(sel, "kind", type(sel).__name__)
                raise ProblemError(f"{what}: only face selections and reference points convert to shells "
                                   f"(got {kind}); re-select on mid.model")
            mp = mid.map(sel)
            if not len(mp):
                raise ProblemError(f"{what}: solid faces {sel.tolist()[:10]} map to no shell entity")
            notes.append(f"{what}: {len(sel)} solid face(s) -> {len(mp.faces)} mid face(s)"
                         + (f" ({len(mp.faces.flipped)} flipped)" if mp.faces.flipped else "")
                         + f", {len(mp.edges)} mid edge(s)"
                         + (f" ({len(mp.near)} of them near the faces, not on them: edges {list(mp.near)[:6]})"
                            if mp.near else ""))
            return mp

        refs = {}
        for name, rp in self.refs.items():
            refs[name] = RefPoint(name, rp.xyz.copy())
            out.refs[name] = refs[name]
        for c in self.couplings.values():
            on = conv(c.on, f"coupling {c.name!r}")
            weighting = c.weighting
            if weighting == "area" and len(on.parts) > 1:
                on = on.edges if len(on.edges) else on.faces
                notes.append(f"coupling {c.name!r}: area weighting kept on the {on.kind}s only")
            if len(on.parts) == 1:
                on = on.parts[0]
            dofs = c.dofs
            lo = _line_offset(on, refs[c.ref.name]) if c.kind == "distributing" and set(dofs) & set("456") else None
            if lo is not None:
                # a plate's end face becomes one straight edge: an averaging coupling cannot carry moments about
                # it (its nodes lie on a line); forces at a point on that line need none
                moments = any(ld.kind == "moment" and ld.target is c.ref for st in self.steps.values()
                              for ld in st.loads)
                turning = any(pm.at is c.ref and pm.inertia is not None and np.any(np.asarray(pm.inertia, float))
                              for pm in self.masses.values())
                if moments or turning:
                    what = "the moment it is loaded with" if moments else "the rotary inertia of its point mass"
                    raise ProblemError(f"coupling {c.name!r}: its solid faces become one straight shell edge, and a "
                                       f"distributing coupling on a line cannot carry {what}; use a rigid coupling "
                                       "there, or couple more of the plate")
                dofs = "".join(x for x in dofs if x in "123")
                notes.append(f"coupling {c.name!r}: on one straight shell edge - translations only (an averaging "
                             "coupling on a line carries no moment about it)")
                off = float(np.linalg.norm(lo[1]))
                if off > 1e-6 * max(on.geometry.size, 1.0):  # (a rounded end: the face's middle is off the edge)
                    notes.append(f"coupling {c.name!r}: its reference is {off:.4g} off that edge line - a force there "
                                 "acts on the line (the moment of that offset about the line is not carried)")
            out.couplings[c.name] = Coupling(c.name, c.kind, refs[c.ref.name], on, dofs, weighting)
        for pm in self.masses.values():
            out.masses[pm.name] = PointMass(pm.name, refs[pm.at.name], pm.mass, pm.inertia)
        if chunky_masses:
            kind = "distributing" if chunky_masses == "distributing" else "rigid"
            footprint = chunky_masses == "footprint"
            for k, ch in enumerate(mid.report.get("excluded_chunky", []) if mid.report else [], start=1):
                m0 = solid_mat.get(int(ch["body"]))
                if m0 is None or m0.rho is None or not ch["volume"] > 0:
                    notes.append(f"chunky region {k} (faces {ch['faces'][:6]}): no density or no volume - left out")
                    continue
                edges = self._chunk_target(mid, ch, footprint)
                if not len(edges):
                    notes.append(f"chunky region {k} (faces {ch['faces'][:6]}): no mid face or edge around it - "
                                 "left out")
                    continue
                nm = f"chunk{k}"
                while nm in out.refs or nm in out.masses or nm in out.couplings:
                    nm += "_"
                rp = RefPoint(nm, np.asarray(ch["centroid"], float))
                out.refs[nm] = rp
                out.masses[nm] = PointMass(nm, rp, float(m0.rho) * float(ch["volume"]))
                out.couplings[nm] = Coupling(nm, kind, rp, edges, "123456")
                notes.append(f"chunky region {k} (faces {ch['faces'][:6]}): point mass {m0.rho * ch['volume']:.4g} "
                             f"(volume {ch['volume']:.4g}) at {np.round(ch['centroid'], 4).tolist()}, {kind} "
                             f"coupling to the shell nodes where it attaches ({edges!r})")
        for f in self.fixes.values():
            on = refs[f.on.name] if isinstance(f.on, RefPoint) else conv(f.on, f"fix {f.name!r}")
            dofs = f.dofs
            if not isinstance(on, RefPoint) and dofs == "123":
                # all translations of a whole solid face held: the plate cannot rotate there either
                dofs = "123456"
                notes.append(f"fix {f.name!r}: translations of whole solid faces -> clamped shell (all 6 dofs)")
            elif not isinstance(on, RefPoint) and set(dofs) < set("123"):
                notes.append(f"fix {f.name!r}: partial support {dofs!r} kept as is; for a symmetry plane also "
                             "fix the two in-plane rotations on the shell")
            out.fixes[f.name] = Fix(f.name, on, dofs)
        for st in self.steps.values():
            loads = []
            for ld in st.loads:
                what = f"load {ld.name or ld.kind!r} in step {st.name!r}"
                if ld.kind in ("gravity",):
                    loads.append(Load(ld.kind, None, ld.value, ld.name))
                elif isinstance(ld.target, RefPoint):
                    loads.append(Load(ld.kind, refs[ld.target.name], ld.value, ld.name))
                elif ld.kind == "pressure":
                    if isinstance(ld.value, Field):
                        raise ProblemError(f"{what}: field pressures are node fields of the solid mesh; "
                                           "map the field onto mid.model's mesh and apply it there")
                    target = ld.target
                    paired = {f for pr in mid.pairs for f in (pr.a, pr.b)}
                    sides = [int(f) for f in target.ids if int(f) not in paired]
                    if sides:
                        if side_loads != "drop" or len(sides) == len(target):
                            raise ProblemError(
                                f"{what}: solid faces {sides[:10]} become shell edges (plate sides / bores) and a "
                                "pressure cannot act on an edge; load them through a coupling, or pass "
                                "side_loads='drop' to leave them out (noted)")
                        sa = float(mid.solid.face_table.area[np.asarray(sides) - 1].sum())
                        notes.append(f"{what}: dropped the part on side faces {sides[:10]} "
                                     f"({sa:.4g} area units, {abs(ld.value) * sa:.4g} force units)")
                        target = Selection(mid.solid, "face", [f for f in target.ids if int(f) in paired], None)
                    mp = conv(target, what)
                    if not len(mp.faces):
                        raise ProblemError(f"{what}: acts on faces that become shell edges (plate sides / bores)")
                    if mp.faces.mixed:
                        raise ProblemError(f"{what}: covers both sides of the plate at mid faces "
                                           f"{list(mp.faces.mixed)}")
                    a_s = float(mid.solid.face_table.area[target.ids - 1].sum())
                    a_m = float(mm.geometry.face_table.area[mp.faces.ids - 1].sum())
                    val = ld.value
                    if a_m > 0 and abs(a_s / a_m - 1) > 0.005:
                        if keep_resultant:
                            val = ld.value * a_s / a_m
                            sft, sa = mid.solid.face_table, mid.solid.face_table.area[target.ids - 1]
                            mft, ma = mm.geometry.face_table, mm.geometry.face_table.area[mp.faces.ids - 1]
                            c_s = (sft.centroid[target.ids - 1] * sa[:, None]).sum(axis=0) / sa.sum()
                            c_m = (mft.centroid[mp.faces.ids - 1] * ma[:, None]).sum(axis=0) / ma.sum()
                            n_ = (sft.normal[target.ids - 1] * sa[:, None]).sum(axis=0)
                            n_ = n_ / (np.linalg.norm(n_) or 1.0)
                            dc = c_m - c_s
                            shift = float(np.linalg.norm(dc - np.dot(dc, n_) * n_))
                            notes.append(f"{what}: pressure x{a_s / a_m:.4f} so the resultant stays "
                                         f"{abs(ld.value) * a_s:.4g} (the mid faces cover {a_m:.4g} vs "
                                         f"{a_s:.4g} of solid face: they run on under joining walls); the load "
                                         f"centre moves {shift:.4g} in the plane (moments about a support change "
                                         f"by about that over the lever arm)")
                        else:
                            notes.append(f"{what}: resultant changes by {100 * (a_m / a_s - 1):+.1f} % (mid faces "
                                         f"cover {a_m:.4g} vs {a_s:.4g})")
                    else:
                        notes.append(f"{what}: resultant {abs(ld.value) * a_s:.4g} kept")
                    loads.append(Load("pressure", mp.faces, val, ld.name, tuple(mp.faces.flipped)))
                elif ld.kind == "force":
                    mp = conv(ld.target, what)
                    if not len(mp.faces):
                        raise ProblemError(f"{what}: acts on solid faces that become shell edges (a plate's end "
                                           "face); put a coupling on those faces (p.distributing_coupling(name, "
                                           "point, faces)) and load that")
                    loads.append(Load("force", mp.faces, ld.value, ld.name))
                else:
                    raise ProblemError(f"{what}: {ld.kind} loads do not convert")
            out.steps[st.name] = Step(st.name, st.kind, loads, st.fixes, st.n_modes, st.f_min, st.f_max)
        out._raw = {k: dict(v) for k, v in self._raw.items()}
        if mid.warnings:
            notes += [f"midsurface: {w}" for w in mid.warnings]
        out.conversion = notes
        return out

    @staticmethod
    def _chunk_target(mid, ch, footprint: bool = False):
        """Where an excluded chunky region attaches to the shell: the mid edges lying on its solid
        faces (a counterbore edge); with ``footprint`` (or when there are none) also the nodes of its
        body's mid faces inside its box grown by half the thickness (the plate under a boss, the
        wall strips it merges into)."""
        from ..core.midsurface import _solid_of

        geo = mid.geometry
        b = int(ch["body"])
        so = _solid_of(mid.solid)
        faces = [f for f, src in mid.source.items() if any(so.get(int(x)) == b for x in src)]
        mp = mid.map(Selection(mid.solid, "face", list(ch["faces"]), None))
        if len(mp.edges) and not footprint:
            return mp.edges
        t = max((mid.thickness[f] for f in faces if f in mid.thickness), default=0.0)
        box = np.asarray(ch["box"], float).copy()
        box[:3] -= 0.55 * t
        box[3:] += 0.55 * t
        return NodeRegion(Selection(geo, "face", sorted(faces), None), box, mp.edges if len(mp.edges) else None)

    def raw(self, backend: str, bulk=(), case=(), executive=()) -> None:
        """Verbatim passthrough lines for a backend (e.g. PARAM cards). Nastran: executive control, case
        control and bulk data. CalculiX: ``executive`` right after ``*HEADING``, ``bulk`` at model level
        (before the first ``*STEP``), ``case`` inside every step (before ``*END STEP``). gusset does not
        interpret these lines: its checks and stress recovery do not know about them."""
        from ..backends import capabilities

        if backend not in capabilities.MATRIX:
            raise ProblemError(f"raw(): unknown backend {backend!r}; use one of {sorted(capabilities.MATRIX)}")
        if isinstance(bulk, str) or isinstance(case, str) or isinstance(executive, str):
            raise ProblemError("raw(): give the lines as a list of strings")
        d = self._raw.setdefault(backend, {"bulk": [], "case": [], "executive": []})
        d["bulk"] += list(bulk)
        d["case"] += list(case)
        d["executive"] += list(executive)

    # ---- validation ---------------------------------------------------------------
    def validate(self, backend: str = "nastran", dialect: str | None = None) -> Issues:
        from ..backends import capabilities

        iss = Issues()
        m = self.model
        if m.mesh is None:
            iss.errors.append("model has no mesh: call model.mesh_geometry()")
            return iss
        if m.geometry is not None and m.mesh.geometry_revision not in (None, m.geometry.revision):
            iss.errors.append("mesh is from an older geometry revision: re-mesh")
        for msg in m.mesh.validate():
            bad = "inverted" in msg or "Jacobian" in msg or "out of range" in msg or "duplicate" in msg
            (iss.errors if bad else iss.warnings).append(f"mesh: {msg}")
        if not self.sections:
            iss.errors.append("no sections defined")
        if not self.steps:
            iss.errors.append("no analysis steps defined")
        needs_rho = any(s.kind == "modal" for s in self.steps.values()) or any(
            ld.kind == "gravity" for s in self.steps.values() for ld in s.loads) or bool(self.masses)
        try:
            fe = self.build()
        except ProblemError as exc:
            iss.errors.append(str(exc))
            return iss
        iss.warnings += self._followed
        for label, obj, attr in self._regions():
            sel = getattr(obj, attr)
            name = getattr(sel, "name", None)
            reg = {"face": m.patches, "solid": m.domains}.get(getattr(sel, "kind", None))
            if name and reg is not None and name in reg and reg.info(name).flagged:
                p = reg.info(name)
                iss.warnings.append(f"{label}: patch {name!r} is flagged {p.status!r} ({'; '.join(p.notes[-2:])}) - "
                                    f"check it, then model.patches.acknowledge({name!r})")
        n_tet4 = sum(len(b[1]) for b in fe.blocks if b[0] == "tet4")
        if n_tet4:
            iss.warnings.append(f"{n_tet4} linear tetrahedra (tet4): far too stiff in bending, with constant stress "
                                "per element (a 100 x 20 x 10 cantilever at 5 mm deflects 40 % too little) - mesh with "
                                "order=2 for displacements, stresses and modes")
        for s in {id(s.material): s for s in self.sections.values()}.values():
            from ..core.materials import is_elastic_constant

            odd = sorted(k for k in s.material.extra if is_elastic_constant(k))
            if odd:
                iss.warnings.append(f"material {s.material.name!r}: {odd} in extra= are not used - it is solved as "
                                    f"isotropic with E = {s.material.E:.4g}, nu = {s.material.nu:.3g}")
        for s in self.sections.values():
            miss = s.material.missing(("E", "nu") + (("rho",) if needs_rho else ()))
            if miss:
                iss.errors.append(f"material {s.material.name!r} (section {s.name!r}) lacks {miss}")
        counted = {sid: sum(len(b[1]) for b in fe.blocks if b[3] == sid) for sid in
                   (s.id for s in self.sections.values())}
        for s in self.sections.values():
            if counted[s.id] == 0:
                iss.errors.append(f"section {s.name!r} has no elements (wrong region or mesh dim?)")
        dim = max((s.kind == "solid") * 3 or 2 for s in self.sections.values()) if self.sections else 3
        unassigned = sum(len(b) for b in m.mesh.iter_blocks(dim)) - sum(counted.values())
        if unassigned > 0:
            iss.warnings.append(f"{unassigned} {dim}-D elements have no section and are not exported")
        rot_nodes = {int(nid) for nid, _ in fe.ref_nodes.values()}
        for tname, _e, conn, _s in fe.blocks:
            if tname in ("tri3", "tri6", "quad4", "quad8", "quad9", "line2", "line3"):
                rot_nodes.update(np.unique(conn).tolist())
        for name, (dofs, nids) in fe.fixes.items():
            if len(nids) == 0:
                iss.errors.append(f"fix {name!r} resolves to no nodes")
            elif any(d in dofs for d in "456"):
                solid_only = sum(1 for n in nids if int(n) not in rot_nodes)
                if solid_only:
                    iss.warnings.append(f"fix {name!r}: rotations requested on {solid_only} solid-only node(s), "
                                        "which have no rotational DOFs (ignored; constrain translations)")
        for c in self.couplings.values():
            n = next(x for x in fe.rigid + fe.distributing if x[1] == fe.ref_nodes[c.ref.name][0])
            if len(n[3]) == 0:
                iss.errors.append(f"coupling {c.name!r} has no nodes")
            elif c.kind == "distributing" and len(n[3]) < 3:
                iss.warnings.append(f"RBE3 {c.name!r} has {len(n[3])} nodes; moments need >= 3 non-collinear")
        iss.errors += self._connectivity_errors(fe)
        flipped = _flipped_shell_nodes(fe)
        if flipped:
            at = fe.xyz[int(np.flatnonzero(np.asarray(fe.node_ids) == flipped[0])[0])]
            msg = (f"{len(flipped)} node(s) where shell elements facing opposite ways meet in one plane (a mid face "
                   f"turned over, e.g. near {fmt_pt(at, m.geometry.size if m.geometry is not None else 1.0)})")
            if backend == "calculix":  # (CalculiX builds one normal per node: it stops, gen3dnor)
                iss.errors.append(msg + " - CalculiX cannot make its shell normals there")
            else:
                iss.warnings.append(msg + " - offsets and surface stresses flip across it")
        self._check_supported(fe, iss)
        for st in fe.steps:
            if st["kind"] == "static":
                if not st["loads_present"]:
                    iss.errors.append(f"static step {st['name']!r} has no loads")
                if not st["fix_names"]:
                    iss.errors.append(f"static step {st['name']!r} has no constraints (rigid-body motion)")
            if st["kind"] == "modal" and not st["fix_names"]:
                iss.info.append(f"modal step {st['name']!r} is free-free (6 rigid-body modes expected)")
            for msg in st["load_issues"]:
                iss.errors.append(f"step {st['name']!r}: {msg}")
        self._check_reference_dofs(iss)
        for c in self.couplings.values():
            if c.kind == "distributing" and c.weighting == "uniform" and getattr(c.on, "kind", None) == "edge":
                ts = {round(float(s.thickness), 9) for s in self.sections.values() if s.kind == "shell"
                      and len(m.mesh.nodes_on("edge", c.on).ids) and
                      len(np.intersect1d(m.mesh.nodes_on("edge", c.on).ids,
                                         m.mesh.nodes_of(m.mesh.elements_on("face", s.region, dim=2)).ids))}
                if len(ts) > 1:
                    iss.warnings.append(f"coupling {c.name!r}: uniform weights on shell edges of thicknesses "
                                        f"{sorted(ts)} shift the load line; use weighting='area' "
                                        "(length x thickness)")
        for level, msg in capabilities.check(backend, dialect, fe, self):
            (iss.errors if level == "error" else iss.warnings).append(msg)
        return iss

    def _check_supported(self, fe: FEData, iss: Issues) -> None:
        """Every connected piece of the model (elements, couplings and springs together) needs a support:
        two shells that only look joined, an unglued solid or a part tied by nothing is a mechanism the
        solver answers with a crash or with 1e9 mm."""
        from scipy.sparse import coo_matrix
        from scipy.sparse.csgraph import connected_components

        ids = np.concatenate([fe.node_ids, np.array([n for n, _ in fe.ref_nodes.values()], np.int64)])
        order = np.argsort(ids)
        srt = ids[order]

        def ix(a):
            return order[np.searchsorted(srt, np.asarray(a, np.int64))]

        a, b = [], []
        for _t, _e, conn, _s in fe.blocks:
            c = ix(conn.ravel()).reshape(conn.shape)
            a.append(np.repeat(c[:, 0], conn.shape[1] - 1))
            b.append(c[:, 1:].ravel())
        for cp in [*fe.rigid, *fe.distributing]:
            deps = cp[3]
            if len(deps):
                a.append(np.full(len(deps), ix([cp[1]])[0]))
                b.append(ix(deps))
        for _e, na, nb, k in fe.springs:
            if any(kd > 0 for kd in k):
                a.append(ix([na]))
                b.append(ix([nb]))
        a, b = np.concatenate(a), np.concatenate(b)
        _n, lab = connected_components(coo_matrix((np.ones(len(a), np.int8), (a, b)), (len(ids),) * 2), directed=False)
        parts = np.unique(lab[ix(fe.node_ids)])  # (a reference point nothing uses is no part of the structure)
        X = np.vstack([fe.xyz] + [np.asarray(x, float)[None] for _n, x in fe.ref_nodes.values()])

        def text(p):
            rows = np.flatnonzero(lab == p)
            c = ", ".join(f"{v + 0.0:.4g}" for v in np.round(0.5 * (X[rows].min(axis=0) + X[rows].max(axis=0)), 6))
            on = {int(n) for n in ids[rows]}
            secs = {s.id: s.name for s in fe.sections}
            names = sorted({secs[sid].split("~")[0] for _t, _e, conn, sid in fe.blocks
                            if len(conn) and any(int(n) in on for n in conn[:, 0])})
            return f"{len(rows)} nodes around ({c}), section(s) {', '.join(names)}"

        seen = set()
        for st in fe.steps:
            held = {int(q) for fn in st["fix_names"] if len(fe.fixes[fn][1])
                    for q in np.unique(lab[ix(fe.fixes[fn][1])])}
            loose = [int(p) for p in parts if int(p) not in held]
            if not loose or (st["kind"] == "modal" and not st["fix_names"] and len(parts) == 1):
                continue
            if not held and st["kind"] == "static":  # (said already: no constraints at all)
                continue
            key = (st["kind"], tuple(loose))
            if key in seen:
                continue
            seen.add(key)
            what = "; ".join(text(p) for p in loose[:3]) + (f"; and {len(loose) - 3} more" if len(loose) > 3 else "")
            msg = (f"step {st['name']!r}: the model is {len(parts)} separate piece{'s' if len(parts) > 1 else ''} and "
                   f"{len(loose)} of them ha{'s' if len(loose) == 1 else 've'} no support: {what}. Join them "
                   "(model.glue(), a midsurface without gaps, problem.screw / couplings) or support them")
            (iss.errors if st["kind"] == "static" else iss.warnings).append(msg)

    def _check_reference_dofs(self, iss: Issues) -> None:
        """A load or a mass on a reference-point DOF that no coupling (or fix) connects is lost:
        solvers auto-constrain such DOFs, so the load vanishes into a reaction or the mass into
        nothing. Refuse it."""
        def connected(ref: RefPoint) -> set[str]:
            out = set()
            for c in self.couplings.values():
                if c.ref is ref:
                    out |= set(c.dofs)
            for f in self.fixes.values():
                if f.on is ref or (isinstance(f.on, Coupling) and f.on.ref is ref):
                    out |= set(f.dofs)
            for sp in self.springs.values():  # a spring carries the directions it has stiffness in
                if sp.a is ref or sp.b is ref:
                    out |= {str(d + 1) for d, kd in enumerate(sp.k) if kd > 0}
            return out

        names = {"1": "x", "2": "y", "3": "z", "4": "rx", "5": "ry", "6": "rz"}
        for st in self.steps.values():
            for ld in st.loads:
                if ld.kind not in ("force", "moment") or not isinstance(ld.target, RefPoint):
                    continue
                v = np.asarray(ld.value, float).ravel()
                base = 0 if ld.kind == "force" else 3
                have = connected(ld.target)
                lost = [names[str(base + k + 1)] for k in range(3) if v[k] != 0 and str(base + k + 1) not in have]
                if lost:
                    iss.errors.append(f"step {st.name!r}: {ld.kind} on {ld.target.name!r} has components {lost} "
                                      "that no coupling connects to the structure (they would be lost)")
        modal_or_gravity = any(s.kind == "modal" or any(ld.kind == "gravity" for ld in s.loads)
                               for s in self.steps.values())
        for pm in self.masses.values():
            have = connected(pm.at)
            lost = [names[d] for d in "123" if d not in have]
            if pm.inertia is not None and any(pm.inertia[:3]):
                lost += [names[d] for d in "456" if d not in have]
            if lost and modal_or_gravity:
                iss.errors.append(f"point mass {pm.name!r}: DOFs {lost} of its reference are not connected to the "
                                  "structure — that part of the mass would be lost")

    def _connectivity_errors(self, fe: FEData) -> list[str]:
        """Classic spider/constraint mistakes that solvers only catch (or silently 'fix')."""
        errs = []
        conn: dict[str, set[int]] = {}  # reference point -> DOFs tied to the structure
        rbe3_refs = set()
        for c in self.couplings.values():
            d = set(range(1, 7)) if c.kind == "rigid" else {int(x) for x in c.dofs}
            conn.setdefault(c.ref.name, set()).update(d)
            if c.kind == "distributing":
                rbe3_refs.add(c.ref.name)
        for _ in range(len(self.springs)):  # a unit on bushes: held in the directions its springs have
            for sp in self.springs.values():
                k = {i + 1 for i, kd in enumerate(sp.k) if kd > 0}
                for a, b in ((sp.a, sp.b), (sp.b, sp.a)):
                    if conn.get(b.name) or any(f.on is b for f in self.fixes.values()):
                        conn.setdefault(a.name, set()).update(k)
        for st in self.steps.values():
            for ld in st.loads:
                if isinstance(ld.target, RefPoint):
                    need = {1, 2, 3} if ld.kind == "force" else {4, 5, 6}
                    miss = need - conn.get(ld.target.name, set())
                    if miss:
                        errs.append(f"step {st.name!r}: {ld.kind} on {ld.target.name!r} acts on DOFs "
                                    f"{sorted(miss)} not connected to the structure (coupling dofs)")
        for pm in self.masses.values():
            have = conn.get(pm.at.name, set())
            if not have:
                errs.append(f"point mass {pm.name!r} at {pm.at.name!r} is not connected to any coupling")
            elif pm.inertia is not None and not {4, 5, 6} <= have:
                errs.append(f"point mass {pm.name!r} has rotary inertia but {pm.at.name!r} rotations "
                            "are not connected (use dofs='all')")
        for f in self.fixes.values():
            if isinstance(f.on, RefPoint) and f.on.name in rbe3_refs:
                errs.append(f"fix {f.name!r} on RBE3 reference {f.on.name!r}: its DOFs are dependent; "
                            "fix the structure or use a rigid coupling")
        dep: dict[int, str] = {}
        for c, (_eid, _ref, _dofs, deps) in zip([c for c in self.couplings.values() if c.kind == "rigid"],
                                             fe.rigid, strict=True):
            for n in deps.tolist():
                if n in dep:
                    errs.append(f"rigid couplings {dep[n]!r} and {c.name!r} share dependent node {n}")
                    break
                dep[n] = c.name
        for name, (_dofs, nids) in fe.fixes.items():
            clash = [int(n) for n in nids if int(n) in dep]
            if clash:
                errs.append(f"fix {name!r} constrains {len(clash)} dependent node(s) of rigid coupling "
                            f"{dep[clash[0]]!r} (e.g. {clash[:5]})")
        return errs

    # ---- build (resolve onto the mesh) ----------------------------------------------
    def digest(self) -> str:
        """Identity of the problem by content: mesh, sections with materials, couplings, masses, springs,
        supports, steps and loads. ``build()`` caches on it and results carry it."""
        import hashlib

        def arr(a):
            a = np.asarray(a)
            return hashlib.blake2b(np.ascontiguousarray(a).tobytes(), digest_size=12).hexdigest(), a.shape

        def sel(s):
            if s is None:
                return None
            if isinstance(s, RefPoint):
                return ("ref", s.name)
            if isinstance(s, NodeRegion):
                return ("region", sel(s.entities), arr(s.box), sel(s.also))
            if hasattr(s, "parts") and not isinstance(s, EntitySet):
                return ("mapped", *(sel(p) for p in s.parts))
            return (s.kind, arr(s.ids))

        def val(v):
            if isinstance(v, Field):
                return ("field", v.location.value, arr(v.ids), arr(v.values))
            return arr(np.asarray(v, float))

        def mat(m):
            return tuple(sorted((k, repr(v)) for k, v in vars(m).items()))

        m = self.model
        key = (
            None if m.mesh is None else (m.mesh.digest(), m.mesh.geometry_revision),
            [(s.name, s.kind, s.id, s.thickness, s.offset, mat(s.material), sel(s.region))
             for s in self.sections.values()],
            [(n, arr(r.xyz)) for n, r in self.refs.items()],
            [(c.name, c.kind, c.ref.name, c.dofs, c.weighting, sel(c.on)) for c in self.couplings.values()],
            [(p.name, p.at.name, float(p.mass), p.inertia) for p in self.masses.values()],
            [(s.name, s.a.name, s.b.name, tuple(s.k)) for s in self.springs.values()],
            [(f.name, f.dofs, sel(f.on)) for f in self.fixes.values()],
            [(s.name, s.kind, s.fixes, s.n_modes, s.f_min, s.f_max,
              [(ld.kind, sel(ld.target), val(ld.value), tuple(ld.flip)) for ld in s.loads])
             for s in self.steps.values()],
            self._raw)
        return hashlib.blake2b(repr(key).encode(), digest_size=12).hexdigest()

    # ---- keeping up with the geometry -------------------------------------------------
    def _regions(self):
        """(label, object, attribute) of everything that refers to geometry or mesh entities."""
        for s in self.sections.values():
            yield f"section {s.name!r}", s, "region"
        for c in self.couplings.values():
            yield f"coupling {c.name!r}", c, "on"
        for f in self.fixes.values():
            yield f"fix {f.name!r}", f, "on"
        for st in self.steps.values():
            for ld in st.loads:
                if ld.target is not None:
                    yield f"{ld.kind} {ld.name + ' ' if ld.name else ''}in step {st.name!r}", ld, "target"

    def _placed(self):
        """(label, object) of everything given in coordinates, and what of it a rotation touches."""
        for r in self.refs.values():
            yield f"reference point {r.name!r}", r
        for c in self.couplings.values():
            yield f"coupling {c.name!r}", c
        for pm in self.masses.values():
            yield f"point mass {pm.name!r}", pm
        for sp in self.springs.values():
            yield f"spring {sp.name!r}", sp
        for f in self.fixes.values():
            yield f"fix {f.name!r}", f
        for st in self.steps.values():
            for ld in st.loads:
                yield f"{ld.kind} in step {st.name!r}", ld

    def _refresh(self) -> None:
        """Bring every selection to the current geometry revision (``fem/carry.py``); refuse what cannot be
        followed, and points and vectors left behind by a part that moved."""
        from . import carry

        model = self.model
        geo, mesh = model.geometry, model.mesh
        errs, new = [], []
        for label, obj, attr in self._regions():
            s = getattr(obj, attr)
            parts = [s]
            if isinstance(s, NodeRegion):
                parts = [s.entities] + ([s.also] if s.also is not None else [])
            elif hasattr(s, "parts") and not isinstance(s, EntitySet):
                parts = s.parts
            elif isinstance(s, RefPoint):
                continue
            if geo is not None and any(p.kind in GEOMETRY_KINDS and p.owner is not None and p.owner is not geo
                                       for p in parts):
                if parts != [s]:
                    errs.append(f"{label}: it stands on a mid-surface map of an older geometry; map it again")
                    continue
                try:
                    cur, note = carry.selection(model, s)
                    d = carry.drift(model, s, cur) if isinstance(obj, Coupling) else 0.0
                    if d:
                        note = (f"its faces moved by {d:.4g} within the part, its reference point {obj.ref.name!r} did "
                                "not: set the point's xyz if it belongs at the hole (reaction moments are about it)")
                    new.append((obj, attr, cur, None if note is None else f"{label}: {note}"))
                except carry.CarryError as exc:
                    errs.append(f"{label}: {exc}")
            elif parts == [s] and s.kind in ("node", "element") and mesh is not None and s.owner is not mesh \
                    and hasattr(s.owner, "digest") and s.owner.digest() != mesh.digest():
                errs.append(f"{label}: {s.kind} set of an earlier mesh (the ids are other places now); define it on "
                            "geometry, or select it again on model.mesh")
            if getattr(obj, "kind", "") == "pressure" and isinstance(obj.value, Field):
                from ..core.fields import StaleResultError, require_mesh

                try:
                    require_mesh(obj.value, mesh, label)
                except StaleResultError as exc:
                    errs.append(str(exc))
        if errs:
            raise ProblemError("the geometry or mesh changed since this problem was defined, and not everything can "
                               "be followed:\n    " + "\n    ".join(errs) + "\n  Name faces with model.patches.add "
                               "(patches follow revisions), or problem.remove(...) and define these again")
        for obj, attr, cur, note in new:
            setattr(obj, attr, cur)
            if note:
                self._followed.append(note)
        if geo is None:
            return
        left, T = [], None
        for label, obj in self._placed():
            if obj.rev is None or obj.rev == geo.revision:
                obj.rev = geo.revision
                continue
            try:
                t = carry.moved(model, obj.rev)
            except carry.CarryError as exc:
                raise ProblemError(f"{label}: {exc}") from None
            if carry.is_identity(t, geo.size) or not self._turns(obj, t):
                obj.rev = geo.revision
            else:
                T = t
                left.append(label)
        if left:
            shown = ", ".join(left[:8]) + (f" and {len(left) - 8} more" if len(left) > 8 else "")
            raise ProblemError(f"the part was {carry.describe(T)} by a CAD revision after this problem was defined; "
                               f"still in the old axes: {shown}. Call problem.follow_part() to take points and load "
                               "directions along with the part, or follow_part(loads='global') to keep force, moment "
                               "and gravity directions as they are and move only the points")

    @staticmethod
    def _turns(obj, T) -> bool:
        """Does the rigid move ``T`` change what ``obj`` means?"""
        rot = not np.allclose(T[:3, :3], np.eye(3), atol=1e-9)
        if isinstance(obj, RefPoint):
            return True
        if isinstance(obj, Coupling | Fix):
            return rot and any(0 < sum(c in obj.dofs for c in g) < 3 for g in ("123", "456"))
        if isinstance(obj, PointMass):
            return rot and obj.inertia is not None
        if isinstance(obj, Spring):
            return rot and any(max(obj.k[i:i + 3]) != min(obj.k[i:i + 3]) for i in (0, 3))
        return rot and obj.kind in ("force", "moment", "gravity")

    def follow_part(self, loads: str = "part") -> np.ndarray:
        """After ``model.replace_geometry`` found the part in other coordinates: take the problem along.
        Reference points, rotary inertias, springs and partial supports move and turn with the part.
        ``loads="part"`` turns forces, moments and gravity too (loads given in part axes, e.g. thrust along a
        nozzle); ``loads="global"`` leaves their directions (loads given in spacecraft axes). Springs with
        different stiffnesses and partial supports exist in global axes only: a rotation other than quarter
        turns cannot turn them and is refused, naming them. Returns the last 4x4 transform applied."""
        from . import carry

        if loads not in ("part", "global"):
            raise ProblemError("follow_part: loads must be 'part' or 'global'")
        geo = self.model.geometry
        todo, bad, last = [], [], np.eye(4)
        for label, obj in self._placed():
            if obj.rev is None or obj.rev == geo.revision:
                continue
            T = carry.moved(self.model, obj.rev)
            if carry.is_identity(T, geo.size):
                continue
            last, R = T, T[:3, :3]
            if isinstance(obj, RefPoint):
                todo.append((obj, "xyz", R @ np.asarray(obj.xyz, float) + T[:3, 3]))
            elif isinstance(obj, Coupling | Fix):
                d = carry.turn_dofs(obj.dofs, R)
                if d is None:
                    bad.append(f"{label} (dofs {obj.dofs})")
                else:
                    todo.append((obj, "dofs", d))
            elif isinstance(obj, PointMass):
                if obj.inertia is not None:
                    a, b, c, ab, bc, ca = obj.inertia
                    I = R @ np.array([[a, ab, ca], [ab, b, bc], [ca, bc, c]]) @ R.T  # noqa: E741
                    todo.append((obj, "inertia", (I[0, 0], I[1, 1], I[2, 2], I[0, 1], I[1, 2], I[2, 0])))
            elif isinstance(obj, Spring):
                P = carry.signed_permutation(R)
                if not self._turns(obj, T):
                    continue
                if P is None:
                    bad.append(f"{label} (k {obj.k})")
                else:
                    todo.append((obj, "k", tuple(P @ np.array(obj.k[:3])) + tuple(P @ np.array(obj.k[3:]))))
            elif obj.kind in ("force", "moment", "gravity") and loads == "part":
                todo.append((obj, "value", R @ np.asarray(obj.value, float)))
        if bad:
            raise ProblemError(f"follow_part: the part was {carry.describe(last)}; {', '.join(bad)} exist in global "
                               "axes only and cannot be turned by that. Nothing was changed: define them again "
                               "(problem.remove(...)), or keep the part in axes where they line up")
        for obj, attr, v in todo:
            setattr(obj, attr, v)
        for _label, obj in self._placed():
            obj.rev = geo.revision
        return last

    def mass_properties(self) -> dict:
        """Structural mass, centre of gravity and inertia tensor about the CG (sections incl. shell
        thickness, point masses with their own inertia), model units. Simplex elements are
        integrated exactly with a collapsed Gauss rule; other types are lumped at the centroid."""
        from ..core.mesh.mesh import ElementBlock, _block_measure
        from ..core.mesh.shape import element_functions, simplex_rule

        fe = self.build()
        mesh = self.model.mesh
        secs = {s.id: s for s in fe.sections}
        pts_m, pts_x, by_section = [], [], {}
        for tname, eids, conn, sid in fe.blocks:
            sec = secs[sid]
            rho = (sec.material.rho or 0.0) * (sec.thickness if sec.kind == "shell" else 1.0)
            idx = mesh.node_index(conn.ravel()).reshape(conn.shape)
            X = mesh.xyz[idx]
            if sec.kind == "shell" and sec.offset:  # the material lies at the offset, along the element normal
                X = X + sec.offset * surface.normals_at_centre(tname, X)[:, None, :]
            funcs = element_functions(tname)
            if funcs is None:
                meas = _block_measure(mesh.xyz, ElementBlock(tname, eids, idx, None))
                nc = ElementBlock(tname, eids[:1], idx[:1], None).type.n_corners
                m, x = rho * meas, X[:, :nc].mean(axis=1)
            else:
                N, dN, dim = funcs
                nat, w = simplex_rule(dim)
                J = np.einsum("ena,pnb->peab", X, dN(nat))
                detj = np.linalg.det(J) if dim == 3 else np.linalg.norm(np.cross(J[..., 0], J[..., 1]), axis=-1)
                m = (rho * w[:, None] * detj).T.ravel()  # (E*p)
                x = np.einsum("pn,ena->epa", N(nat), X).reshape(-1, 3)
            pts_m.append(m)
            pts_x.append(x)
            by_section[sec.name] = by_section.get(sec.name, 0.0) + float(m.sum())
        m_all = np.concatenate(pts_m) if pts_m else np.zeros(0)
        x_all = np.vstack(pts_x) if pts_x else np.zeros((0, 3))
        total = float(m_all.sum()) + sum(pm.mass for pm in self.masses.values())
        moment = (m_all[:, None] * x_all).sum(axis=0) + sum(
            (pm.mass * np.asarray(pm.at.xyz, float) for pm in self.masses.values()), np.zeros(3))
        cg = moment / total if total > 0 else np.full(3, np.nan)

        def inertia(m, x):
            r = x - cg
            return (m[:, None, None] * ((r * r).sum(axis=1)[:, None, None] * np.eye(3)
                                        - np.einsum("ni,nj->nij", r, r))).sum(axis=0)
        I_cg = inertia(m_all, x_all) if len(m_all) else np.zeros((3, 3))
        for pm in self.masses.values():
            by_section[f"mass:{pm.name}"] = float(pm.mass)
            I_cg += inertia(np.array([pm.mass]), np.asarray(pm.at.xyz, float)[None])
            if pm.inertia is not None:
                ixx, iyy, izz, ixy, iyz, izx = pm.inertia
                I_cg += np.array([[ixx, ixy, izx], [ixy, iyy, iyz], [izx, iyz, izz]])
        return {"mass": total, "cg": cg, "inertia_cg": I_cg, "by_section": by_section}

    def build(self) -> FEData:
        """Resolve onto the mesh (cached until the content of the problem or the mesh changes)."""
        self._refresh()
        sig = self.digest()
        cached = self.__dict__.get("_fe_cache")
        if cached is not None and cached[0] == sig:
            return cached[1]
        fe = self._build()
        self._fe_cache = (sig, fe)
        return fe

    def _build(self) -> FEData:
        m = self.model
        mesh = m.mesh
        if mesh is None:
            raise ProblemError("model has no mesh")
        blocks, used = [], set()
        sections_out: dict[int, Section] = {}  # offset shell sections whose elements face the other way
        for s in self.sections.values():
            if s.region.kind == "element":
                els = s.region
            else:
                dim = 3 if s.kind == "solid" else 2
                els = mesh.elements_on(s.region.kind, s.region, dim=dim)
            if len(els) == 0:
                continue
            dup = used & set(els.tolist())
            if dup:
                raise ProblemError(f"section {s.name!r} overlaps another section on {len(dup)} elements")
            used.update(els.tolist())
            blk, row = mesh.locate_elements(els)
            for bi in np.unique(blk):
                b = mesh.blocks[bi]
                rows = row[blk == bi]
                want_dim = 3 if s.kind == "solid" else 2
                if b.dim != want_dim:
                    raise ProblemError(f"section {s.name!r} ({s.kind}) got {b.type.name} elements")
                if s.kind == "shell" and s.offset:  # offset along the face normal: per element sign
                    flip = self._against_face_normal(b, rows)
                    if flip.any():
                        twin = sections_out.get(s.id)
                        if twin is None:
                            twin = Section(f"{s.name}~flipped", "shell", s.material, s.region, s.thickness,
                                           -s.offset, id=1000000 + s.id)
                            sections_out[s.id] = twin
                        blocks.append((b.type.name, b.ids[rows[flip]], mesh.node_ids[b.conn[rows[flip]]], twin.id))
                        rows = rows[~flip]
                        if not len(rows):
                            continue
                blocks.append((b.type.name, b.ids[rows], mesh.node_ids[b.conn[rows]], s.id))
        if not blocks:
            raise ProblemError("no elements in any section")
        node_set = np.unique(np.concatenate([b[2].ravel() for b in blocks]))
        xyz = mesh.coords(node_set)
        max_nid = int(mesh.max_node_id())
        max_eid = int(mesh.max_element_id())
        ref_nodes: dict[str, tuple[int, np.ndarray]] = {}
        for k, rp in enumerate(self.refs.values(), start=1):
            rp.node_id = max_nid + k
            ref_nodes[rp.name] = (rp.node_id, rp.xyz)
        exported = set(node_set.tolist())

        def nodes_of(sel) -> np.ndarray:
            if isinstance(sel, RefPoint):
                return np.array([sel.node_id])
            if hasattr(sel, "parts") and not isinstance(sel, EntitySet):  # Mapped: faces + edges
                return np.unique(np.concatenate([nodes_of(p) for p in sel.parts]))
            if isinstance(sel, NodeRegion):
                return np.array(sorted(set(sel.resolve(mesh).tolist()) & exported), dtype=np.int64)
            if sel.kind == "node":
                ids = sel.ids
            elif sel.kind == "element":
                ids = mesh.nodes_of(sel).ids
            else:
                ids = mesh.nodes_on(sel.kind, sel).ids
            return np.array(sorted(set(ids.tolist()) & exported), dtype=np.int64)

        rigid, distributing, next_eid = [], [], max_eid
        for c in self.couplings.values():
            next_eid += 1
            deps = nodes_of(c.on)
            if c.kind == "rigid":
                rigid.append((next_eid, c.ref.node_id, c.dofs, deps))
            else:
                if c.weighting == "area" and c.on.kind == "face":
                    w = self._tributary(c.on, deps)
                elif c.weighting == "area" and c.on.kind == "edge":
                    w = self._tributary_edges(c.on, deps)
                else:
                    w = np.ones(len(deps))
                distributing.append((next_eid, c.ref.node_id, c.dofs, deps, w))
        masses = []
        for pm in self.masses.values():
            next_eid += 1
            masses.append((next_eid, pm.at.node_id, pm.mass, pm.inertia))
        springs = []
        for sp in self.springs.values():
            springs.append((next_eid + 1, sp.a.node_id, sp.b.node_id, sp.k))
            next_eid += 6
        fixes = {f.name: (f.dofs, nodes_of(f.on)) for f in self.fixes.values()}
        steps = []
        solids = [b for b in blocks if b[0] in ("tet4", "tet10", "hex8", "hex20", "wedge6", "pyramid5")]
        for st in self.steps.values():
            fix_names = list(self.fixes) if st.fixes is None else list(st.fixes)
            for fn in fix_names:
                if fn not in self.fixes:
                    raise ProblemError(f"step {st.name!r} refers to unknown fix {fn!r}")
            nodal: dict[int, np.ndarray] = {}  # all loads as nodal forces
            nodal_np: dict[int, np.ndarray] = {}  # same, without pressure (for PLOAD4 dialects)
            faces_p: list[tuple[int, int, int, float]] = []  # solid face pressure: (eid, g1, g34, p)

            def add(n, v, pressure=False, nodal=nodal, nodal_np=nodal_np):
                nodal[n] = nodal.get(n, np.zeros(6)) + v
                if not pressure:
                    nodal_np[n] = nodal_np.get(n, np.zeros(6)) + v

            grav, issues = [], []
            for ld in st.loads:
                if ld.kind in ("force", "moment") and isinstance(ld.target, RefPoint):
                    v = np.zeros(6)
                    v[(0 if ld.kind == "force" else 3):(3 if ld.kind == "force" else 6)] = ld.value
                    add(ld.target.node_id, v)
                elif ld.kind == "force" and ld.target.kind == "node":
                    nids = nodes_of(ld.target)
                    for n in nids:
                        v = np.zeros(6)
                        v[:3] = ld.value / len(nids)
                        add(int(n), v)
                elif ld.kind in ("force", "pressure"):
                    try:
                        f_nodes, f_vals, pl4 = self._surface_load(ld, solids, exported)
                    except ProblemError as exc:
                        issues.append(str(exc))
                        continue
                    uniform = ld.kind == "pressure" and not isinstance(ld.value, Field)
                    for n, f in zip(f_nodes, f_vals, strict=True):
                        v = np.zeros(6)
                        v[:3] = f
                        add(int(n), v, pressure=uniform)
                    if uniform:  # varying pressure stays as exact consistent nodal forces
                        faces_p += pl4
                elif ld.kind == "gravity":
                    grav.append(ld.value)
            steps.append({"name": st.name, "kind": st.kind, "fix_names": fix_names, "nodal": nodal,
                          "nodal_no_pressure": nodal_np,
                          "pressure_faces": faces_p, "gravity": grav, "n_modes": st.n_modes,
                          "f_min": st.f_min, "f_max": st.f_max, "load_issues": issues,
                          "loads_present": bool(nodal or grav)})
        return FEData(node_set, xyz, blocks, list(self.sections.values()) + list(sections_out.values()),
                      sorted({s.material.id: s.material for s in self.sections.values()}.values(),
                             key=lambda x: x.id),
                      ref_nodes, rigid, distributing, masses, fixes, steps, next_eid, self._raw, springs)

    def _against_face_normal(self, block, rows) -> np.ndarray:
        """Shell elements of ``block`` (rows) whose normal opposes their geometry face's normal."""
        geo = self.model.geometry
        mesh = self.model.mesh
        X = mesh.xyz[block.conn[rows]]
        nrm = surface.normals_at_centre(block.type.name, X)
        cen = X[:, :block.type.n_corners].mean(axis=1)
        faces = block.geom[rows, 1] if block.geom is not None else np.zeros(len(rows), int)
        out = np.zeros(len(rows), bool)
        ft = geo.face_table if geo is not None else None
        for k, (f, n, c) in enumerate(zip(faces, nrm, cen, strict=True)):
            if ft is None or not 1 <= int(f) <= geo.n_faces:
                continue
            if ft.type[int(f) - 1] == "plane":
                nf = ft.normal[int(f) - 1]
            else:
                from ..core.midsurface import _surface_normal_at

                nf = _surface_normal_at(geo.shape_of("face", int(f)), c)
            out[k] = float(np.dot(n, nf)) < 0
        return out

    # ---- surface loads ------------------------------------------------------------
    def _skin(self, faces: EntitySet, solids, exported):
        """Surface elements on faces + orientation sign (+1 if node order gives outward normal)
        + parent solid element & face corner nodes for PLOAD4."""
        mesh = self.model.mesh
        out = []
        surf = mesh.elements_on("face", faces, dim=2)
        if not len(surf):
            raise ProblemError(f"no surface elements on faces {faces.compact()} (mesh dim?)")
        blk, row = mesh.locate_elements(surf)
        # parent lookup: corner-node key -> (solid eid, corner node ids, centroid)
        face_nodes_all = set()
        for bi in np.unique(blk):
            b = mesh.blocks[bi]
            face_nodes_all.update(mesh.node_ids[b.conn[row[blk == bi], :b.type.n_corners]].ravel().tolist())
        from ..core.mesh import elements as et

        parents = {}
        for tname, eids, conn, _sid in solids:
            t = et.get(tname)
            nc = t.n_corners
            touch = np.isin(conn[:, :nc], list(face_nodes_all)).sum(axis=1) >= 3
            for e, cn in zip(eids[touch], conn[touch], strict=True):
                for fc in t.faces:
                    key = tuple(sorted(int(cn[i]) for i in fc))
                    parents[key] = (int(e), [int(cn[i]) for i in fc], cn[:nc], t.family)
        for bi in np.unique(blk):
            b = mesh.blocks[bi]
            rows = row[blk == bi]
            conn = b.conn[rows]
            nids = mesh.node_ids[conn]
            eids = b.ids[rows]
            X = mesh.xyz[conn]
            nrm = surface.normals_at_centre(b.type.name, X)
            cen = X[:, :b.type.n_corners].mean(axis=1)
            for k in range(len(rows)):
                key = tuple(sorted(int(n) for n in nids[k, :b.type.n_corners]))
                par = parents.get(key)
                if par is None:
                    if not solids:  # shells: own normal is the reference
                        out.append((b.type.name, nids[k], X[k], 1.0, None, int(eids[k])))
                        continue
                    raise ProblemError("surface element without a parent solid element (face not on "
                                       "the exported solid?)")
                pc = mesh.coords(par[2]).mean(axis=0)
                sign = 1.0 if np.dot(nrm[k], cen[k] - pc) > 0 else -1.0
                out.append((b.type.name, nids[k], X[k], sign, par, int(eids[k])))
        return out

    def _surface_load(self, ld: Load, solids, exported):
        skin = self._skin(ld.target, solids, exported)
        mesh = self.model.mesh
        nodes, forces, pl4 = [], [], []
        if ld.kind == "force":
            area = sum(float(surface.areas(t, X[None])[0]) for t, _, X, _, _, _ in skin)
            traction = ld.value / area
        flipped = set()
        if ld.kind == "pressure" and ld.flip:
            flipped = set(mesh.elements_on("face", list(ld.flip), dim=2).tolist())
        for t, nids, X, sign, par, eid in skin:
            if ld.kind == "pressure":
                if isinstance(ld.value, Field):
                    p = ld.value.at(nids)[:, 0]
                else:
                    p = np.full(len(nids), ld.value)
                if eid in flipped:
                    sign = -sign
                f = sign * surface.integrate(t, X[None], p=p[None])[0]
                if par is not None:
                    corners, fam = par[1], par[3]
                    if fam == "tet":  # G34 = the corner not on the face
                        g34 = next(int(n) for n in par[2] if int(n) not in corners)
                    elif len(corners) == 4:  # quad face of hex/penta: diagonal corner
                        g34 = corners[2]
                    else:  # triangular face of a penta
                        g34 = -1
                    pl4.append((par[0], corners[0], g34, float(np.mean(p))))
            else:
                f = surface.integrate(t, X[None], t=traction[None])[0]
            nodes.extend(int(n) for n in nids)
            forces.extend(f)
        del mesh
        return nodes, forces, pl4

    def _tributary(self, faces: EntitySet, deps: np.ndarray) -> np.ndarray:
        mesh = self.model.mesh
        surf = mesh.elements_on("face", faces, dim=2)
        w: dict[int, float] = {}
        blk, row = mesh.locate_elements(surf)
        for bi in np.unique(blk):
            b = mesh.blocks[bi]
            conn = b.conn[row[blk == bi]]
            X = mesh.xyz[conn]
            f = surface.integrate(b.type.name, X, p=np.ones(conn.shape))
            mag = np.linalg.norm(f, axis=2)
            for nids, mg in zip(mesh.node_ids[conn], mag, strict=True):
                for n, v in zip(nids, mg, strict=True):
                    w[int(n)] = w.get(int(n), 0.0) + float(v)
        out = np.array([w.get(int(n), 0.0) for n in deps])
        # corner nodes of quadratic faces get ~0 consistent load: floor them so RBE3 is well posed
        out = np.maximum(out, 1e-3 * out.max()) if len(out) else out
        return out / out.mean() if len(out) else out

    def _tributary_edges(self, edges: EntitySet, deps: np.ndarray) -> np.ndarray:
        """Edge weights = tributary length x thickness of the shells along the edge (the load-carrying
        cross-section), so a load spread over edges of different thickness keeps its resultant line."""
        mesh = self.model.mesh
        lines = mesh.elements_on("edge", edges, dim=1)
        blk, row = mesh.locate_elements(lines)
        # thickness of the shell elements touching each node pair
        shell_t: dict[frozenset, float] = {}
        for sec in self.sections.values():
            if sec.kind != "shell":
                continue
            for b in mesh.blocks:
                if b.dim != 2 or not len(b):
                    continue
                el = mesh.elements_on("face", sec.region, dim=2)
                rows = np.flatnonzero(np.isin(b.ids, el.ids))
                nc = b.type.n_corners
                for r in rows:
                    cn = mesh.node_ids[b.conn[r, :nc]]
                    for k in range(nc):
                        key = frozenset((int(cn[k]), int(cn[(k + 1) % nc])))
                        shell_t[key] = shell_t.get(key, 0.0) + float(sec.thickness)
        w: dict[int, float] = {}
        for bi in np.unique(blk):
            b = mesh.blocks[bi]
            for r in row[blk == bi]:
                c = b.conn[r]
                X = mesh.xyz[c]
                L = float(np.linalg.norm(X[1] - X[0]))
                t = shell_t.get(frozenset((int(mesh.node_ids[c[0]]), int(mesh.node_ids[c[1]]))), 1.0)
                share = [L / 2, L / 2] if len(c) == 2 else [L / 6, L / 6, 2 * L / 3]
                for n, v in zip(mesh.node_ids[c], share, strict=True):
                    w[int(n)] = w.get(int(n), 0.0) + v * t
        out = np.array([w.get(int(n), 0.0) for n in deps])
        out = np.maximum(out, 1e-3 * out.max()) if len(out) else out
        return out / out.mean() if len(out) else out

    # ---- backends -----------------------------------------------------------------
    def export(self, backend: str, path, dialect: str | None = None) -> list:
        from ..backends import get_backend

        self.validate(backend, dialect).raise_if_errors()
        return get_backend(backend).export(self, path, dialect=dialect)

    def write_model(self, backend: str, path, dialect: str | None = None) -> list:
        """Model-only deck (grids, elements, materials, sections, couplings, masses; no steps): a mesh
        and its properties to take into another tool. Checked like ``export`` except for steps."""
        from ..backends import get_backend

        iss = self.validate(backend, dialect)
        iss.errors = [e for e in iss.errors if e != "no analysis steps defined"]
        iss.raise_if_errors()
        return get_backend(backend).write_model(self, path, dialect=dialect)

    def run(self, backend: str, workdir, dialect: str | None = None, executable: str | None = None,
            stem: str | None = None):
        from ..backends import get_backend

        iss = self.validate(backend, dialect)
        iss.raise_if_errors()
        for w in iss.warnings:  # (said on a run too: nobody has to know to call validate() first)
            warnings.warn(w, stacklevel=2)
        return get_backend(backend).run(self, workdir, dialect=dialect, executable=executable, stem=stem)


def write_shell_deck(mid, path, material, size=None, *, backend: str | None = None, order: int = 2,
                     dialect: str | None = None, **mesh_kw) -> list:
    """Shell deck of a midsurface model only (grids, elements, one section per thickness and offset,
    the material): ``.bdf``/``.dat``/``.nas`` (Nastran) or ``.inp`` (CalculiX) by suffix, or
    ``backend=``. ``mid`` is a ``Model.midsurface()`` result; its ``.model`` is meshed at ``size`` if
    it has no current surface mesh. Loads, supports and steps are not written
    (``Problem.to_shells`` carries an analysis). Returns the paths written."""
    from pathlib import Path

    mm = getattr(mid, "model", None)
    if mm is None:
        raise ProblemError("write_shell_deck needs the mid model: use Model.midsurface()")
    path = Path(path)
    be = backend or ("calculix" if path.suffix.lower() == ".inp" else "nastran")
    if mm.mesh is None or mm.mesh.geometry_revision not in (None, mm.geometry.revision):
        if size is None:
            raise ProblemError("write_shell_deck: the mid model has no mesh - pass size=")
        mm.mesh_geometry(size=size, order=order, dim=2, **mesh_kw)
    if isinstance(material, str):
        try:
            mat = mm.materials[material]
        except KeyError:
            have = ", ".join(sorted(str(getattr(x, "name", x)) for x in mm.materials))
            raise ProblemError(f"write_shell_deck: no material {material!r} in the midsurface's model (it copies the "
                               "materials the part had when midsurface() ran" + (f": {have}" if have else "")
                               + ") - add it with mid.model.materials.add(...) or pass the Material") from None
    else:
        mat = material
    p = Problem(mm)
    for (t, o), faces in sorted(mid.section_groups().items()):
        p.shell_section(f"t{t:.6g}" + (f"_o{o:+.4g}" if o else ""), mat, thickness=t, region=faces, offset=o)
    return p.write_model(be, path, dialect=dialect)
