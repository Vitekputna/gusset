"""Strict Nastran bulk-data card formatting (small field, large field for coordinates).

Reals always carry a decimal point (MYSTRAN rejects ``0`` for a real field) and are written
with the most precision that fits the field.
"""

from __future__ import annotations

import math


def _candidates(x: float, width: int):
    if x == 0.0:
        yield "0."
        return
    for prec in range(width, -1, -1):  # plain decimal
        s = f"{x:.{prec}f}"
        if "." in s:
            s = s.rstrip("0")
        else:
            s += "."
        if s.startswith("0."):
            s = s[1:]
        elif s.startswith("-0."):
            s = "-" + s[2:]
        if len(s) <= width:
            yield s
    for prec in range(width, -1, -1):  # implicit-exponent form 1.234-5
        m, e = f"{x:.{prec}e}".split("e")
        if "." not in m:
            m += "."
        else:
            m = m.rstrip("0")
        ei = int(e)
        s = f"{m}{'+' if ei >= 0 else '-'}{abs(ei)}"
        if len(s) <= width:
            yield s


def real(x: float, width: int = 8) -> str:
    x = float(x)
    if not math.isfinite(x):
        raise ValueError(f"non-finite value {x} in Nastran field")
    best, err = None, math.inf
    for s in _candidates(x, width):
        try:
            v = parse_real(s)
        except ValueError:
            continue
        e = abs(v - x)
        if e < err or (e == err and best is not None and len(s) < len(best)):
            best, err = s, e
        if e == 0.0:
            break
    if best is None:
        raise ValueError(f"cannot format {x} in {width} characters")
    return best


def parse_real(s: str) -> float:
    """Parse a Nastran real, including the implicit-exponent form ``1.23-4``."""
    s = s.strip()
    sign, body = (s[0], s[1:]) if s[:1] in "+-" else ("", s)
    k = max(body.rfind("+"), body.rfind("-"))
    if k > 0 and body[k - 1] not in "eEdD":
        body = body[:k] + "e" + body[k:]
    return float(sign + body.replace("D", "e").replace("d", "e"))


def field(v, width: int = 8) -> str:
    if v is None or v == "":
        return " " * width
    if isinstance(v, bool):
        raise TypeError("booleans are not Nastran fields")
    if isinstance(v, int):
        s = str(v)
    elif isinstance(v, float):
        s = real(v, width)
    else:
        s = str(v)
    if len(s) > width:
        raise ValueError(f"field {s!r} wider than {width}")
    return s.ljust(width) if not isinstance(v, (int, float)) else s.rjust(width)


def card(name: str, *values) -> str:
    """Small-field card; blank-field continuations (fields 10/1 blank)."""
    vals = list(values)
    while vals and (vals[-1] is None or vals[-1] == ""):
        vals.pop()
    lines, line = [], name.ljust(8)
    for k, v in enumerate(vals):
        if k and k % 8 == 0:
            lines.append(line)
            line = " " * 8
        line += field(v, 8)
    lines.append(line)
    return "\n".join(ln.rstrip() for ln in lines)


def card_large(name: str, *values) -> str:
    """Large-field card (``NAME*``), 4 fields of 16 per line, ``*`` continuations."""
    vals = list(values)
    while vals and (vals[-1] is None or vals[-1] == ""):
        vals.pop()
    lines, line = [], (name + "*").ljust(8)
    for k, v in enumerate(vals):
        if k and k % 4 == 0:
            lines.append(line)
            line = "*".ljust(8)
        line += field(v, 16)
    lines.append(line)
    return "\n".join(ln.rstrip() for ln in lines)
