"""Operation history with per-kind history maps (modified / generated / deleted).

Every geometry-changing operation records an :class:`Operation` holding a
:class:`HistoryMap` per entity kind, mapping IDs of the input revision to IDs of the output
revision. Selections and attributes are carried forward through these maps; anything that
cannot be carried is *reported*, never silently dropped.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from typing import Any

import numpy as np


@dataclass
class HistoryMap:
    kind: str
    n_old: int = 0
    n_new: int = 0
    modified: dict[int, list[int]] = field(default_factory=dict)  # old -> new (same entity, changed)
    generated: dict[int, list[int]] = field(default_factory=dict)  # old -> new created from it
    deleted: set[int] = field(default_factory=set)
    confidence: dict[int, float] = field(default_factory=dict)  # for geometric matching (0..1)

    @classmethod
    def identity(cls, kind: str, n: int) -> HistoryMap:
        return cls(kind, n, n, {i: [i] for i in range(1, n + 1)})

    def images(self, old_id: int, include_generated: bool = False) -> list[int]:
        out = list(self.modified.get(old_id, []))
        if include_generated:
            out += [g for g in self.generated.get(old_id, []) if g not in out]
        return out

    def forward(self, ids, include_generated: bool = False) -> tuple[np.ndarray, np.ndarray]:
        """Map old IDs to new ones. Returns (new_ids, lost_old_ids)."""
        new, lost = [], []
        for i in np.asarray(ids, dtype=np.int64).ravel():
            img = self.images(int(i), include_generated)
            if img:
                new.extend(img)
            else:
                lost.append(int(i))
        return np.unique(np.asarray(new, dtype=np.int64)), np.asarray(lost, dtype=np.int64)

    def new_ids_without_origin(self) -> np.ndarray:
        """New-revision IDs that no old entity maps to (fresh faces, e.g. from a cut)."""
        hit = set()
        for d in (self.modified, self.generated):
            for v in d.values():
                hit.update(v)
        return np.array(sorted(set(range(1, self.n_new + 1)) - hit), dtype=np.int64)

    def compose(self, nxt: HistoryMap) -> HistoryMap:
        """self (A->B) followed by nxt (B->C) gives A->C."""
        out = HistoryMap(self.kind, self.n_old, nxt.n_new)
        for i in range(1, self.n_old + 1):
            mod = sorted({k for j in self.modified.get(i, []) for k in nxt.modified.get(j, [])})
            gen = sorted({k for j in self.modified.get(i, []) for k in nxt.generated.get(j, [])}
                         | {k for j in self.generated.get(i, [])
                            for k in nxt.modified.get(j, []) + nxt.generated.get(j, [])})
            if mod:
                out.modified[i] = mod
            if gen:
                out.generated[i] = gen
            if not mod and not gen:
                out.deleted.add(i)
        return out

    def to_dict(self) -> dict:
        return {
            "kind": self.kind, "n_old": self.n_old, "n_new": self.n_new,
            "modified": {str(k): v for k, v in self.modified.items()},
            "generated": {str(k): v for k, v in self.generated.items()},
            "deleted": sorted(self.deleted),
            "confidence": {str(k): v for k, v in self.confidence.items()},
        }

    @classmethod
    def from_dict(cls, d: dict) -> HistoryMap:
        return cls(d["kind"], d["n_old"], d["n_new"],
                   {int(k): list(v) for k, v in d["modified"].items()},
                   {int(k): list(v) for k, v in d["generated"].items()},
                   set(d["deleted"]),
                   {int(k): float(v) for k, v in d.get("confidence", {}).items()})


@dataclass
class Operation:
    name: str
    params: dict[str, Any] = field(default_factory=dict)
    rev_in: int | None = None
    rev_out: int | None = None
    maps: dict[str, HistoryMap] = field(default_factory=dict)
    report: dict[str, Any] = field(default_factory=dict)
    timestamp: float = field(default_factory=time.time)

    def to_dict(self) -> dict:
        return {"name": self.name, "params": self.params, "rev_in": self.rev_in,
                "rev_out": self.rev_out, "maps": {k: m.to_dict() for k, m in self.maps.items()},
                "report": self.report, "timestamp": self.timestamp}

    @classmethod
    def from_dict(cls, d: dict) -> Operation:
        return cls(d["name"], d["params"], d["rev_in"], d["rev_out"],
                   {k: HistoryMap.from_dict(m) for k, m in d["maps"].items()},
                   d.get("report", {}), d.get("timestamp", 0.0))


class OpHistory:
    def __init__(self):
        self.ops: list[Operation] = []

    def record(self, op: Operation) -> Operation:
        self.ops.append(op)
        return op

    def __len__(self) -> int:
        return len(self.ops)

    def __iter__(self):
        return iter(self.ops)

    def __getitem__(self, i) -> Operation:
        return self.ops[i]

    def to_json(self) -> str:
        return json.dumps([op.to_dict() for op in self.ops], default=_json_default)

    @classmethod
    def from_json(cls, text: str) -> OpHistory:
        h = cls()
        h.ops = [Operation.from_dict(d) for d in json.loads(text)]
        return h

    def describe(self) -> list[str]:
        return [f"r{op.rev_in}->r{op.rev_out} {op.name}({_short(op.params)})" for op in self.ops]


def _short(params: dict) -> str:
    return ", ".join(f"{k}={v!r}" for k, v in list(params.items())[:4])


def _json_default(o):
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (np.integer, np.floating)):
        return o.item()
    if isinstance(o, set):
        return sorted(o)
    return str(o)
