"""OP2 -> core Fields, through pyNastran (with a shim for numpy >= 2.4 removals)."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from ...core.fields import Field
from ...fem.results import StepResult


def _numpy_shim() -> None:
    """pyNastran 1.4 still calls a few numpy APIs removed in numpy 2.x."""
    shims = {
        "in1d": lambda a, b, assume_unique=False, invert=False: np.isin(
            np.ravel(a), b, assume_unique=assume_unique, invert=invert),
        "product": np.prod, "cumproduct": np.cumprod, "alltrue": np.all, "sometrue": np.any,
        "row_stack": np.vstack, "trapz": getattr(np, "trapezoid", None),
        "NaN": np.nan, "Inf": np.inf, "NAN": np.nan,
    }
    for k, v in shims.items():
        if not hasattr(np, k) and v is not None:
            setattr(np, k, v)
    if not hasattr(np, "chararray"):
        np.chararray = np.char.chararray


def _load(path: Path):
    _numpy_shim()
    from pyNastran.op2.op2 import OP2

    try:
        from cpylog import SimpleLogger

        log = SimpleLogger(level="error")
    except ImportError:  # pragma: no cover
        log = None
    op2 = OP2(debug=False, log=log)
    op2.set_mode("msc")
    op2.read_op2(str(path), build_dataframe=False, skip_undefined_matrices=True)
    return op2


_STRESS_TABLES = ("ctetra_stress", "chexa_stress", "cpenta_stress", "cpyram_stress")
_COMPONENTS = ("xx", "yy", "zz", "xy", "yz", "zx", "von_mises")


def _solid_stress(op2, subcase: int, model, step: str):
    centre_ids, centre_vals, en_ids, en_vals = [], [], [], []
    st = op2.op2_results.stress
    for tab in _STRESS_TABLES:
        res = getattr(st, tab, {}) or {}
        obj = res.get(subcase)
        if obj is None:
            continue
        hdr = [h.lower() for h in obj.get_headers()]
        cols = [hdr.index(h) for h in ("oxx", "oyy", "ozz", "txy", "tyz", "txz", "von_mises")]
        data = obj.data[0][:, cols]
        en = obj.element_node
        centre = en[:, 1] == 0
        centre_ids.append(en[centre, 0])
        centre_vals.append(data[centre])
        en_ids.append(en[~centre])
        en_vals.append(data[~centre])
    if not centre_ids:
        return None, None
    unit = model.units.unit("stress")
    c = Field(f"{step}.stress", "element", np.concatenate(centre_ids), np.vstack(centre_vals), _COMPONENTS,
              quantity="stress", unit=unit, meta={"step": step, "location": "centroid"})
    e = Field(f"{step}.stress_corner", "element_node", np.vstack(en_ids), np.vstack(en_vals), _COMPONENTS,
              quantity="stress", unit=unit, meta={"step": step, "location": "corner"})
    return c, e


def read_results(path, steps, model) -> dict[str, StepResult]:
    op2 = _load(Path(path))
    out: dict[str, StepResult] = {}
    U = model.units
    comps = ("tx", "ty", "tz", "rx", "ry", "rz")
    for k, st in enumerate(steps):
        sc = k + 1
        res = StepResult(st.name, st.kind)
        if st.kind == "static":
            d = op2.displacements.get(sc)
            if d is not None:
                res.displacement = Field(f"{st.name}.displacement", "node", d.node_gridtype[:, 0], d.data[0],
                                         comps, quantity="displacement", unit=U.unit("length"),
                                         meta={"step": st.name})
            spc = op2.spc_forces.get(sc)
            if spc is not None:
                res.spc_force = Field(f"{st.name}.spc_force", "node", spc.node_gridtype[:, 0], spc.data[0],
                                      ("fx", "fy", "fz", "mx", "my", "mz"), quantity="force",
                                      unit=U.unit("force"), extensive=True, meta={"step": st.name})
            res.stress, res.stress_corner = _solid_stress(op2, sc, model, st.name)
        else:
            ev = op2.eigenvectors.get(sc)
            freqs = None
            if ev is not None:
                # f = sqrt(lambda) / 2 pi from the eigenvalue itself: the "cycles" slot is not
                # reliable across writers (MYSTRAN puts rad/s there)
                lam = np.asarray(getattr(ev, "eigns", getattr(ev, "eigrs", [])), float)
                freqs = np.sqrt(np.maximum(lam, 0.0)) / (2 * np.pi)
                for m in range(len(freqs)):
                    res.modes.append(Field(f"{st.name}.mode{m + 1}", "node", ev.node_gridtype[:, 0],
                                           ev.data[m], comps, quantity="mode_shape",
                                           meta={"step": st.name, "mode": m + 1, "frequency": float(freqs[m])}))
            if freqs is None and op2.eigenvalues:
                tab = list(op2.eigenvalues.values())[min(k, len(op2.eigenvalues) - 1)]
                freqs = np.asarray(tab.cycles, float)
            res.frequencies = freqs
        out[st.name] = res
    return out
