"""Solver backends. Each backend module exposes ``export(problem, path, **kw)`` and
``run(problem, workdir, **kw)`` and declares its capabilities in :mod:`.capabilities`."""

from __future__ import annotations

import importlib

_BACKENDS = {"nastran": "gusset.backends.nastran", "calculix": "gusset.backends.calculix"}


def get_backend(name: str):
    try:
        return importlib.import_module(_BACKENDS[name])
    except KeyError:
        raise LookupError(f"unknown backend {name!r}; available: {sorted(_BACKENDS)}") from None


def available() -> list[str]:
    return sorted(_BACKENDS)
