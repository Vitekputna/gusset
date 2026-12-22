"""Units: every model has one consistent unit system; inputs may carry any unit.

Numbers without units are taken to be in model units already. Strings ("5 MPa"),
``(value, "unit")`` tuples and pint quantities are converted.

>>> from gusset.core.units import MM_T_S
>>> MM_T_S.to_model("210 GPa", "stress")
210000.0
>>> MM_T_S.unit("density")
't/mm**3'
"""

from __future__ import annotations

import functools
import re
from dataclasses import dataclass
from typing import Any

import numpy as np

# Physical dimension of each named quantity as exponents of (L, M, T, Theta).
KINDS: dict[str, tuple[int, int, int, int]] = {
    "dimensionless": (0, 0, 0, 0),
    "length": (1, 0, 0, 0),
    "area": (2, 0, 0, 0),
    "volume": (3, 0, 0, 0),
    "mass": (0, 1, 0, 0),
    "time": (0, 0, 1, 0),
    "temperature": (0, 0, 0, 1),
    "frequency": (0, 0, -1, 0),
    "velocity": (1, 0, -1, 0),
    "acceleration": (1, 0, -2, 0),
    "force": (1, 1, -2, 0),
    "moment": (2, 1, -2, 0),
    "energy": (2, 1, -2, 0),
    "power": (2, 1, -3, 0),
    "stress": (-1, 1, -2, 0),
    "pressure": (-1, 1, -2, 0),
    "density": (-3, 1, 0, 0),
    "stiffness": (0, 1, -2, 0),  # force / length
    "rotational_stiffness": (2, 1, -2, 0),
    "mass_moment_of_inertia": (2, 1, 0, 0),
    "line_load": (0, 1, -2, 0),  # force / length
    "dynamic_viscosity": (-1, 1, -1, 0),
    "kinematic_viscosity": (2, 0, -1, 0),
    "mass_flow": (0, 1, -1, 0),
    "thermal_conductivity": (1, 1, -3, -1),
    "specific_heat": (2, 0, -2, -1),
    "thermal_expansion": (0, 0, 0, -1),
    "heat_flux": (0, 1, -3, 0),
    "heat_transfer_coefficient": (0, 1, -3, -1),
    "angle": (0, 0, 0, 0),
}

_PINT_DIMS = ("[length]", "[mass]", "[time]", "[temperature]")

_PRETTY: dict[str, tuple[str, ...]] = {
    "length": ("m", "mm", "in", "ft"),
    "mass": ("kg", "t", "g", "lb", "slinch"),
    "time": ("s", "ms"),
    "temperature": ("K", "degR"),
    "force": ("N", "kN", "mN", "lbf"),
    "stress": ("Pa", "kPa", "MPa", "GPa", "psi"),
    "pressure": ("Pa", "kPa", "MPa", "GPa", "psi"),
    "moment": ("N*m", "N*mm", "kN*mm", "lbf*in"),
    "energy": ("J", "mJ", "kJ", "lbf*in"),
    "power": ("W", "mW", "kW", "MW"),
    "density": ("kg/m**3", "t/mm**3", "kg/mm**3", "slinch/in**3"),
    "stiffness": ("N/m", "N/mm", "kN/mm", "lbf/in"),
    "line_load": ("N/m", "N/mm", "kN/mm", "lbf/in"),
    "acceleration": ("m/s**2", "mm/s**2", "mm/ms**2", "in/s**2"),
    "velocity": ("m/s", "mm/s", "mm/ms", "in/s"),
    "frequency": ("Hz", "kHz"),
    "heat_flux": ("W/m**2", "mW/mm**2"),
    "thermal_conductivity": ("W/(m*K)", "mW/(mm*K)"),
    "specific_heat": ("J/(kg*K)", "mJ/(t*K)"),
    "heat_transfer_coefficient": ("W/(m**2*K)", "mW/(mm**2*K)"),
    "dynamic_viscosity": ("Pa*s", "MPa*s"),
}


@functools.cache
def ureg():
    """Shared pint registry (created lazily: pint import + registry build is ~0.3 s)."""
    import pint

    reg = pint.UnitRegistry(autoconvert_offset_to_baseunit=False)
    reg.define("slinch = lbf * s ** 2 / inch")
    return reg


_OFFSET = re.compile(r"(°C|°F|\bdegC\b|\bdegF\b|\bdegree_Celsius\b|\bdegree_Fahrenheit\b|"
                     r"\bcelsius\b|\bfahrenheit\b)")
_DELTA = {"°C": "delta_degC", "degC": "delta_degC", "degree_Celsius": "delta_degC", "celsius": "delta_degC",
          "°F": "delta_degF", "degF": "delta_degF", "degree_Fahrenheit": "delta_degF",
          "fahrenheit": "delta_degF"}
_RPM = re.compile(r"\b(rpm|RPM|revolutions_per_minute)\b")


def _parse(text: str):
    """Parse a quantity string. Offset units inside compound units (1/degC, W/(m*degC)) are
    temperature *differences*; a bare ``20 degC`` is an absolute temperature. ``rpm`` is
    revolutions per minute (1/60 Hz), not pint's 2*pi rad/min."""
    import pint

    reg = ureg()
    text = _RPM.sub("/ minute", text)
    try:
        return reg.Quantity(text)
    except pint.errors.OffsetUnitCalculusError:
        return reg.Quantity(_OFFSET.sub(lambda m: _DELTA[m.group(0)], text))


class UnitError(ValueError):
    pass


def _exponents(q) -> tuple[int, int, int, int]:
    dim = q.dimensionality
    extra = set(dim) - set(_PINT_DIMS)
    if extra:
        raise UnitError(f"unsupported base dimension(s) {sorted(extra)} in {q.units}")
    exps = tuple(float(dim.get(d, 0)) for d in _PINT_DIMS)
    if any(e != int(e) for e in exps):
        raise UnitError(f"fractional dimension in {q.units}")
    return tuple(int(e) for e in exps)  # type: ignore[return-value]


def as_quantity(value: Any):
    """Parse str / (value, unit) / pint quantity into a pint quantity; plain numbers -> None."""
    reg = ureg()
    if isinstance(value, reg.Quantity):
        return value
    if isinstance(value, str):
        try:
            return _parse(value)
        except Exception as exc:  # pint raises several error types
            raise UnitError(f"cannot parse quantity {value!r}: {exc}") from exc
    if isinstance(value, tuple) and len(value) == 2 and isinstance(value[1], str):
        try:
            unit = _parse("1 " + value[1])
        except Exception as exc:
            raise UnitError(f"cannot parse unit {value[1]!r}: {exc}") from exc
        if _OFFSET.search(value[1]) and _exponents(unit) == (0, 0, 0, 1):
            return reg.Quantity(np.asarray(value[0], dtype=float), unit.units)
        return np.asarray(value[0], dtype=float) * unit
    return None


@dataclass(frozen=True)
class UnitSystem:
    """A consistent set of base units. Derived units follow from the four bases."""

    name: str
    length: str
    mass: str
    time: str
    temperature: str = "kelvin"

    def _unit_from_exponents(self, exps: tuple[int, int, int, int]):
        reg = ureg()
        u = reg.Unit("dimensionless")
        for base, e in zip((self.length, self.mass, self.time, self.temperature), exps, strict=True):
            if e:
                u = u * reg.Unit(base) ** e
        return u

    def unit(self, kind: str) -> str:
        """Model unit (as text) for a named quantity kind, e.g. ``MM_T_S.unit("stress") == "MPa"``.

        A familiar name is used when one matches exactly, otherwise pint's short form.
        """
        if kind not in KINDS:
            raise UnitError(f"unknown quantity kind {kind!r}; known: {sorted(KINDS)}")
        if kind == "angle":
            return "deg"
        u = self._unit_from_exponents(KINDS[kind])
        reg = ureg()
        for cand in _PRETTY.get(kind, ()):
            if abs(reg.Quantity(1.0, u).to(cand).magnitude - 1.0) < 1e-12:
                return cand
        return f"{u:~}"

    def to_model(self, value: Any, kind: str | None = None):
        """Convert ``value`` to model units. Unit-less numbers pass through unchanged.

        If ``kind`` is given, the quantity's dimension is checked against it.
        Temperatures with offset units (degC, degF) are converted as absolute temperatures.
        """
        q = as_quantity(value)
        if q is None:
            arr = np.asarray(value, dtype=float)
            return float(arr) if arr.ndim == 0 else arr
        if kind == "angle":
            return _scalar(q.to("degree").magnitude)
        exps = _exponents(q)
        if kind is not None:
            if kind not in KINDS:
                raise UnitError(f"unknown quantity kind {kind!r}")
            if KINDS[kind] != exps:
                raise UnitError(
                    f"{value!r} has dimension {q.dimensionality}, expected {kind} "
                    f"({self.unit(kind)})"
                )
        target = self._unit_from_exponents(exps)
        if exps == (0, 0, 0, 1):  # plain temperature: allow offset units
            return _scalar(q.to(self.temperature).magnitude)
        return _scalar(q.to(target).magnitude)

    def from_model(self, value, kind: str, unit: str):
        """Convert a model-unit number of ``kind`` into ``unit`` (for reporting)."""
        reg = ureg()
        src = reg.Quantity(np.asarray(value, dtype=float), self.unit(kind))
        return _scalar(src.to(unit).magnitude)

    def scale_to(self, other: UnitSystem, kind: str) -> float:
        """Multiplicative factor taking a ``kind`` value from this system to ``other``."""
        reg = ureg()
        if kind == "temperature":
            raise UnitError("temperature conversion is affine; use to_model with a quantity")
        return float(reg.Quantity(1.0, self.unit(kind)).to(other.unit(kind)).magnitude)

    def describe(self) -> dict[str, str]:
        return {k: self.unit(k) for k in ("length", "mass", "time", "force", "stress", "density")}


def _scalar(x):
    arr = np.asarray(x, dtype=float)
    return float(arr) if arr.ndim == 0 else arr


SI = UnitSystem("SI", "meter", "kilogram", "second")
MM_T_S = UnitSystem("mm-t-s", "millimeter", "tonne", "second")  # N, MPa, t/mm^3
MM_KG_MS = UnitSystem("mm-kg-ms", "millimeter", "kilogram", "millisecond")  # kN, GPa
IN_LBF_S = UnitSystem("in-lbf-s", "inch", "slinch", "second", "degR")  # lbf, psi

SYSTEMS = {s.name: s for s in (SI, MM_T_S, MM_KG_MS, IN_LBF_S)}


def get_system(spec: str | UnitSystem) -> UnitSystem:
    if isinstance(spec, UnitSystem):
        return spec
    try:
        return SYSTEMS[spec]
    except KeyError:
        raise UnitError(f"unknown unit system {spec!r}; known: {sorted(SYSTEMS)}") from None
