"""Solver results as core Fields, keyed by analysis step."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ..core.fields import Field


@dataclass
class StepResult:
    name: str
    kind: str
    displacement: Field | None = None  # node: tx ty tz rx ry rz
    stress: Field | None = None  # element centroid: xx yy zz xy yz zx von_mises
    stress_corner: Field | None = None  # element_node values as written by the solver
    stress_nodal: Field | None = None  # best nodal-averaged stress for this solver (meta["source"])
    stress_element_node: Field | None = None  # unaveraged per (element, node): per-material values
    spc_force: Field | None = None  # node reaction forces (extensive)
    frequencies: np.ndarray | None = None  # modal [model frequency units]
    modes: list[Field] = field(default_factory=list)

    def fields(self) -> list[Field]:
        out = [f for f in (self.displacement, self.stress, self.stress_corner, self.stress_nodal, self.spc_force)
               if f is not None]
        return out + list(self.modes)

    def __repr__(self) -> str:
        bits = [f.name.split(".")[-1] for f in self.fields()[:4]]
        if self.frequencies is not None:
            bits.append(f"{len(self.frequencies)} modes, f1={self.frequencies[0]:.4g}")
        return f"<StepResult {self.name!r} {self.kind}: {', '.join(bits)}>"


class Results(dict):
    """``results["step"]`` -> :class:`StepResult`. ``meta`` holds solver name/version, deck files
    and hashes; ``checks`` the equilibrium / rigid-mode checks run after the solve."""

    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.meta: dict = {}
        self.checks: dict = {}

    def __repr__(self) -> str:
        return "<Results " + ", ".join(f"{k}: {v.kind}" for k, v in self.items()) + ">"


def stamp_results(problem, results: Results) -> None:
    """Tie every field to the mesh, and the results to the problem definition, they were computed for."""
    mesh = problem.model.mesh.digest()
    results.meta["mesh"] = mesh
    results.meta["problem"] = problem.digest()
    for res in results.values():
        for f in [*res.fields(), res.stress_element_node]:
            if f is not None:
                f.meta["mesh"] = mesh


ROTATIONAL_TYPES = ("tri3", "tri6", "quad4", "quad8", "quad9", "line2", "line3")


def zero_nonstructural_rotations(fe, res: StepResult) -> None:
    """Rotations at nodes that only carry solid elements are not structural DOFs. Some solvers
    still report values there (e.g. MYSTRAN: an RBE2 makes its dependent solid nodes rotate
    with the reference node); zero them so results are solver-independent."""
    rot_nodes = {int(nid) for nid, _ in fe.ref_nodes.values()}
    for tname, _e, conn, _s in fe.blocks:
        if tname in ROTATIONAL_TYPES:
            rot_nodes.update(np.unique(conn).tolist())
    for fld in [res.displacement, res.spc_force, *res.modes]:
        if fld is None or fld.values.shape[1] < 6:
            continue
        solid_only = ~np.isin(fld.ids, np.fromiter(rot_nodes, np.int64, len(rot_nodes)))
        if solid_only.any():
            v = fld.values.copy()
            v[solid_only, 3:6] = 0.0
            fld.values = v
