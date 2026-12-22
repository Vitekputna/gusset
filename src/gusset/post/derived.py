"""Derived quantities, envelopes and result comparison."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ..core.fields import Field, StaleResultError

_STRESS6 = ("xx", "yy", "zz", "xy", "yz", "zx")


def _tensor(f: Field) -> np.ndarray:
    s = np.column_stack([f[c] for c in _STRESS6])
    T = np.empty((len(s), 3, 3))
    T[:, 0, 0], T[:, 1, 1], T[:, 2, 2] = s[:, 0], s[:, 1], s[:, 2]
    T[:, 0, 1] = T[:, 1, 0] = s[:, 3]
    T[:, 1, 2] = T[:, 2, 1] = s[:, 4]
    T[:, 2, 0] = T[:, 0, 2] = s[:, 5]
    return T


def stress_measures(f: Field) -> Field:
    """Principal stresses s1 >= s2 >= s3, von Mises, Tresca, max shear, signed von Mises."""
    w = np.linalg.eigvalsh(_tensor(f))[:, ::-1]
    s1, s2, s3 = w.T
    vm = np.sqrt(0.5 * ((s1 - s2) ** 2 + (s2 - s3) ** 2 + (s3 - s1) ** 2))
    tresca = s1 - s3
    signed = np.sign(s1 + s2 + s3) * vm
    return f._replace(name=f.name + ".measures",
                      values=np.column_stack([s1, s2, s3, vm, tresca, 0.5 * tresca, signed]),
                      components=("s1", "s2", "s3", "von_mises", "tresca", "max_shear", "signed_von_mises"))


def magnitude(f: Field, components=("tx", "ty", "tz")) -> Field:
    return f.magnitude(components)


@dataclass
class Envelope:
    field: Field  # columns: value, case index
    cases: list[str]
    mode: str = "max"

    def governing(self, entity_id: int) -> tuple[float, str | None]:
        v = self.field.at([entity_id])[0]
        return float(v[0]), (self.cases[int(v[1])] if v[1] >= 0 else None)  # None: unknown in every case

    def worst(self) -> tuple[int, float, str]:
        """(entity id, value, case) of the overall extreme, in the envelope's own sense."""
        v = self.field.values[:, 0]
        if np.isnan(v).all():
            raise ValueError("envelope has no known values")
        k = int(np.nanargmin(v) if self.mode == "min" else np.nanargmax(np.abs(v) if self.mode == "absmax" else v))
        return int(self.field.ids[k]), float(v[k]), self.cases[int(self.field.values[k, 1])]

    max = worst  # backwards-compatible name


def envelope(fields: dict[str, Field], component: str | int, mode: str = "max") -> Envelope:
    """Per-entity envelope of one component over load cases (``max``, ``min`` or ``absmax``).

    All fields must share location; entities missing from a case are skipped for that case.
    """
    if mode not in ("max", "min", "absmax"):
        raise ValueError("mode must be max, min or absmax")
    names = list(fields)
    if len({f.meta.get("mesh") for f in fields.values() if f.meta.get("mesh")}) > 1:
        raise StaleResultError("envelope: the fields were computed on different meshes - equal node ids are "
                               "different places")
    ids = np.unique(np.concatenate([fields[n].ids for n in names]))
    best = np.full(len(ids), -np.inf if mode != "min" else np.inf)
    shown = np.full(len(ids), np.nan)
    case = np.full(len(ids), -1.0)
    for k, n in enumerate(names):
        f = fields[n]
        pos = np.searchsorted(ids, f.ids)
        v = f[component]
        key = np.abs(v) if mode == "absmax" else v
        with np.errstate(invalid="ignore"):
            better = (key > best[pos] if mode != "min" else key < best[pos]) & ~np.isnan(key)
        best[pos[better]] = key[better]
        shown[pos[better]] = v[better]
        case[pos[better]] = k
    first = fields[names[0]]
    env = Field(f"envelope({component},{mode})", first.location, ids, np.column_stack([shown, case]),
                ("value", "case"), quantity=first.quantity, unit=first.unit, meta={"cases": names, "mode": mode})
    return Envelope(env, names, mode)


@dataclass
class Comparison:
    name: str
    n_common: int
    components: tuple[str, ...]
    max_abs_ref: np.ndarray  # per component
    max_abs_diff: np.ndarray
    rel_peak: np.ndarray  # (max|b| - max|a|) / max|a|
    rel_max_diff: np.ndarray  # max|a-b| / max|a|
    peak_location: list[int]
    only_in_a: int = 0
    only_in_b: int = 0
    notes: list[str] = field(default_factory=list)

    n_unknown: np.ndarray | None = None  # per component: pairs where one side is NaN (unknown)

    def worst(self) -> float:
        """Largest relative difference; NaN if any compared value is unknown on one side only
        (an unknown can never pass as agreement)."""
        if self.n_unknown is not None and np.any(self.n_unknown):
            return float("nan")
        v = np.abs(self.rel_max_diff)
        return float(np.nanmax(v)) if np.isfinite(v).any() else float("nan")

    def table(self) -> str:
        rows = [f"{'component':12s} {'max|ref|':>12s} {'peak diff %':>11s} {'max diff %':>11s}  at id"]
        for k, c in enumerate(self.components):
            rows.append(f"{c:12s} {self.max_abs_ref[k]:12.5g} {100 * self.rel_peak[k]:11.4f} "
                        f"{100 * self.rel_max_diff[k]:11.4f}  {self.peak_location[k]}")
        return "\n".join(rows)

    def __repr__(self) -> str:
        return f"<Comparison {self.name!r} n={self.n_common} worst max-diff {100 * self.worst():.3g}%>"


def compare(ref: Field, other: Field, components=None, by: str = "id", ref_xyz=None, other_xyz=None,
            name: str | None = None) -> Comparison:
    """Compare two result fields (e.g. Nastran vs CalculiX, or a rebuilt model vs Femap).

    ``by="id"`` pairs rows with equal ids (same mesh); ``by="position"`` pairs each row of
    ``other`` with the nearest ``ref`` point (different meshes; pass ``*_xyz`` coordinates).
    Relative errors are normalised by the reference's peak magnitude per component.
    """
    comps = tuple(components or [c for c in ref.components if c in other.components])
    notes = []
    if by == "id":
        ma, mb = ref.meta.get("mesh"), other.meta.get("mesh")
        if ma and mb and ma != mb:
            raise StaleResultError(f"compare: {ref.name!r} and {other.name!r} were computed on different meshes - "
                                   "equal ids are different places; use by='position' with ref_xyz= and other_xyz=")
        common = np.intersect1d(ref.ids, other.ids)
        a = np.column_stack([ref.at(common)[:, ref.components.index(c)] for c in comps])
        b = np.column_stack([other.at(common)[:, other.components.index(c)] for c in comps])
        only_a, only_b = len(ref) - len(common), len(other) - len(common)
        loc_ids = common
    elif by == "position":
        from scipy.spatial import cKDTree

        if ref_xyz is None or other_xyz is None:
            raise ValueError("by='position' needs ref_xyz and other_xyz")
        d, j = cKDTree(np.asarray(ref_xyz)).query(np.asarray(other_xyz))
        notes.append(f"nearest-point pairing, max pairing distance {d.max():.4g}")
        a = np.column_stack([ref.values[j, ref.components.index(c)] for c in comps])
        b = np.column_stack([other.values[:, other.components.index(c)] for c in comps])
        only_a = only_b = 0
        loc_ids = other.ids
    else:
        raise ValueError("by must be 'id' or 'position'")
    nan_a, nan_b = np.isnan(a), np.isnan(b)
    unknown = (nan_a ^ nan_b).sum(axis=0)  # known on one side only
    if unknown.any():
        notes.append("values unknown (NaN) on one side for: "
                     + ", ".join(f"{c} ({n})" for c, n in zip(comps, unknown, strict=True) if n))
    with np.errstate(all="ignore"):
        absa = np.where(nan_a, -np.inf, np.abs(a))
        peak_a = np.nanmax(np.where(nan_a, np.nan, np.abs(a)), axis=0) if len(a) else np.zeros(len(comps))
        peak_b = np.nanmax(np.where(nan_b, np.nan, np.abs(b)), axis=0) if len(b) else np.zeros(len(comps))
        scale = np.where(peak_a > 0, peak_a, 1.0)
        diff = np.abs(a - b)
        both = ~(nan_a | nan_b)
        dmax = np.array([diff[both[:, j], j].max() if both[:, j].any() else np.nan for j in range(len(comps))])
    k = np.argmax(absa, axis=0) if len(a) else np.zeros(len(comps), int)
    return Comparison(name or f"{ref.name} vs {other.name}", len(a), comps, peak_a, dmax,
                      (peak_b - peak_a) / scale, dmax / scale,
                      [int(loc_ids[i]) for i in k], only_a, only_b, notes, unknown)
