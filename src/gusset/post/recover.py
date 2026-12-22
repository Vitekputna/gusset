"""Solver-independent stress recovery from nodal displacements.

sigma = D B u evaluated at every element node (exact for the element's polynomial field),
then averaged over the elements sharing a node. Gives identical stress post-processing
whichever solver produced the displacements, and lets solver outputs be cross-checked.
"""

from __future__ import annotations

import numpy as np

from ..core.fields import Field, require_mesh
from ..core.mesh.shape import _DL3 as _DL
from ..core.mesh.shape import TET10_NAT as _TET10_NAT
from ..core.mesh.shape import tet10_dN as _tet10_dN


def _tet4_dN(nat: np.ndarray) -> np.ndarray:
    return np.broadcast_to(_DL, (len(nat), 4, 3)).copy()


_RULES = {"tet10": (_tet10_dN, _TET10_NAT), "tet4": (_tet4_dN, _TET10_NAT[:4])}
COMPONENTS = ("xx", "yy", "zz", "xy", "yz", "zx", "von_mises")


def von_mises(s: np.ndarray) -> np.ndarray:
    xx, yy, zz, xy, yz, zx = s.T
    return np.sqrt(0.5 * ((xx - yy) ** 2 + (yy - zz) ** 2 + (zz - xx) ** 2) + 3 * (xy ** 2 + yz ** 2 + zx ** 2))


def _raw_temperature_cards(fe) -> list[str]:
    """Temperature loads written through ``Problem.raw("nastran", ...)`` (TEMP, TEMPD, TEMPERATURE(LOAD))."""
    raw = fe.raw.get("nastran", {})
    return [ln.strip()[:40] for ln in [*raw.get("bulk", ()), *raw.get("case", ())]
            if ln.strip().upper().startswith("TEMP")]


def recover_stress(problem, displacement: Field, name: str | None = None) -> tuple[Field, Field]:
    """Nodal-averaged and element-node stresses for the solid sections of ``problem``.

    Returns ``(node_field, element_node_field)`` with components xx yy zz xy yz zx von_mises.
    Supported: tet4, tet10 (isotropic materials). Other element types are skipped (listed in
    ``meta["not_recovered"]``); their nodes only get values from neighbouring supported elements,
    so nodes touching skipped elements are dropped rather than given one-sided averages.
    """
    fe = problem.build()
    mesh = problem.model.mesh
    U = displacement
    require_mesh(U, mesh, "stress recovery")
    hot = _raw_temperature_cards(fe)
    if hot:
        raise NotImplementedError(
            f"stress recovery with temperature cards passed through raw() ({', '.join(hot[:3])}): the thermal strain "
            "alpha dT is not known to gusset, so the recovered stress components would hold E alpha dT / (1 - 2 nu) "
            "that is not there - use the solver's own stress (results[step].stress)")
    acc: dict[int, np.ndarray] = {}
    cnt: dict[int, int] = {}
    en_ids, en_vals = [], []
    skipped: dict[str, int] = {}
    skipped_nodes: set[int] = set()
    for tname, eids, conn, _sid in fe.blocks:
        if tname not in _RULES:
            skipped[tname] = skipped.get(tname, 0) + len(eids)
            if tname not in ("tri3", "tri6", "quad4", "quad8"):  # shells/solids meeting tets: no one-sided values
                skipped_nodes.update(int(n) for n in np.unique(conn))
    if len(skipped) == len({b[0] for b in fe.blocks}):
        raise NotImplementedError(f"stress recovery for {', '.join(skipped)} not implemented yet")
    for tname, eids, conn, sid in fe.blocks:
        if tname not in _RULES:
            continue
        dN_fn, nat = _RULES[tname]
        sec = next(s for s in fe.sections if s.id == sid)
        E, nu = sec.material.E, sec.material.nu
        lam, mu = E * nu / ((1 + nu) * (1 - 2 * nu)), E / (2 * (1 + nu))
        X = mesh.coords(conn.ravel()).reshape(conn.shape + (3,))  # (E, k, 3)
        u = U.at(conn.ravel())[:, :3].reshape(conn.shape + (3,))
        dN = dN_fn(nat)  # (p, k, 3) with p = k evaluation points (the nodes)
        J = np.einsum("pka,ekb->epab", dN, X)  # dX/dnat
        Jinv = np.linalg.inv(J)
        dNdx = np.einsum("pka,epba->epkb", dN, Jinv)  # dN/dx_b = sum_a dN/dxi_a dxi_a/dx_b
        G = np.einsum("epkb,eki->epib", dNdx, u)  # du_i/dx_b
        eps = 0.5 * (G + np.swapaxes(G, 2, 3))
        tr = np.trace(eps, axis1=2, axis2=3)
        sig = 2 * mu * eps + lam * tr[..., None, None] * np.eye(3)
        s6 = np.stack([sig[..., 0, 0], sig[..., 1, 1], sig[..., 2, 2], sig[..., 0, 1], sig[..., 1, 2],
                       sig[..., 2, 0]], axis=-1)  # (E, p, 6)
        for e, row, vals in zip(eids, conn, s6, strict=True):
            for n, v in zip(row, vals, strict=True):
                n = int(n)
                acc[n] = acc.get(n, 0.0) + v
                cnt[n] = cnt.get(n, 0) + 1
                en_ids.append((int(e), n))
                en_vals.append(v)
    nids = np.array(sorted(n for n in acc if n not in skipped_nodes), dtype=np.int64)
    avg = np.array([acc[n] / cnt[n] for n in nids])
    unit = problem.model.units.unit("stress")
    base = name or (U.meta.get("step", U.name.split(".")[0]) + ".stress_nodal")
    node = Field(base, "node", nids, np.column_stack([avg, von_mises(avg)]), COMPONENTS, quantity="stress",
                 unit=unit, meta={"recovered": True, "averaging": "nodal", **U.meta,
                                  **({"not_recovered": skipped} if skipped else {})})
    ev = np.array(en_vals)
    elnode = Field(base.replace("nodal", "element_node"), "element_node", np.array(en_ids, np.int64),
                   np.column_stack([ev, von_mises(ev)]), COMPONENTS, quantity="stress", unit=unit,
                   meta={"recovered": True, **U.meta})
    return node, elnode
