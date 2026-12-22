"""Materials live in the core: FEM, CFD (solid regions in CHT) and coupling all use them.

Values accept units and are stored in model units:

>>> steel = model.materials.add("steel", E="210 GPa", nu=0.3, rho="7850 kg/m^3",
...                             alpha="12e-6 1/K", k="45 W/(m*K)", cp="460 J/(kg*K)")  # doctest: +SKIP
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass, field

PROPS = {  # property -> quantity kind
    "E": "stress",
    "nu": "dimensionless",
    "G": "stress",
    "rho": "density",
    "alpha": "thermal_expansion",
    "k": "thermal_conductivity",
    "cp": "specific_heat",
    "ref_temp": "temperature",
    "yield_strength": "stress",
    "ultimate_strength": "stress",
}


# plausible range in SI: outside it the number was almost surely given in other units
PLAUSIBLE = {"E": (1e4, 1.5e12, "Pa"), "rho": (0.5, 25000.0, "kg/m^3")}


def is_elastic_constant(name: str) -> bool:
    """Names of direction-dependent elastic constants: E1, E11, Ex, G12, Gxz, nu12, nuxy, C11, Q66, ..."""
    import re

    return re.fullmatch(r"(E|G|nu|NU|C|Q)_?([1-6xyzXYZ]{1,2})", str(name)) is not None


@dataclass
class Material:
    name: str
    id: int
    E: float | None = None
    nu: float | None = None
    G: float | None = None
    rho: float | None = None
    alpha: float | None = None
    k: float | None = None
    cp: float | None = None
    ref_temp: float | None = None
    yield_strength: float | None = None
    ultimate_strength: float | None = None
    extra: dict = field(default_factory=dict)

    def isotropic_G(self) -> float | None:
        if self.G is not None:
            return self.G
        if self.E is not None and self.nu is not None:
            return self.E / (2.0 * (1.0 + self.nu))
        return None

    def missing(self, needed: tuple[str, ...]) -> list[str]:
        return [p for p in needed if getattr(self, p) is None]


class MaterialRegistry:
    def __init__(self, model):
        self._model = model
        self._m: dict[str, Material] = {}

    def add(self, name: str, *, replace: bool = False, extra: dict | None = None, **props) -> Material:
        if name in self._m and not replace:
            raise KeyError(f"material {name!r} already defined (use replace=True)")
        U = self._model.units
        vals = {}
        unknown = sorted(set(props) - set(PROPS))
        if unknown:
            if any(is_elastic_constant(k) for k in unknown):
                raise ValueError(f"{unknown}: orthotropic / anisotropic elasticity is not supported yet - materials "
                                 "are isotropic (E, nu); pass raw cards for the backend if you need it")
            raise ValueError(f"unknown material propert{'y' if len(unknown) == 1 else 'ies'} {unknown}; "
                             f"known: {sorted(PROPS)} (put anything else in extra={{...}})")
        for k, v in props.items():
            vals[k] = None if v is None else float(U.to_model(v, PROPS[k]))
        extra = dict(extra or {})
        if vals.get("nu") is not None and not -1.0 < vals["nu"] < 0.5:
            raise ValueError(f"Poisson ratio {vals['nu']} outside (-1, 0.5)")
        for k in ("E", "G", "rho"):
            if vals.get(k) is not None and vals[k] <= 0:
                raise ValueError(f"{k} must be positive")
        for k, (lo, hi, si) in PLAUSIBLE.items():
            if vals.get(k) is None:
                continue
            q = float(U.from_model(vals[k], PROPS[k], si))
            if not lo <= q <= hi:
                import warnings

                warnings.warn(f"material {name!r}: {k} = {props[k]!r} is {q:.3g} {si} - a unit slip? Plain numbers are "
                              f"{U.unit(PROPS[k])}; give units in a string", stacklevel=2)
        mid = self._m[name].id if name in self._m else len(self._m) + 1
        mat = Material(name, mid, extra=extra, **vals)
        self._m[name] = mat
        return mat

    def __getitem__(self, name: str) -> Material:
        return self._m[name]

    def __contains__(self, name) -> bool:
        return name in self._m

    def __iter__(self) -> Iterator[Material]:
        return iter(self._m.values())

    def __len__(self) -> int:
        return len(self._m)
