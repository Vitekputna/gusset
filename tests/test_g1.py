"""G1 gate: three parts fully patched by script; CAD revision B -> every patch either survives
(and then equals what the same script gives on rev B) or is flagged. Never silently wrong."""
import importlib.util
from pathlib import Path

import numpy as np
import pytest

EX = Path(__file__).resolve().parents[1] / "examples" / "g1_patches.py"
spec = importlib.util.spec_from_file_location("g1_patches", EX)
g1 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(g1)


@pytest.mark.parametrize("name", list(g1.PARTS))
def test_part_fully_patched_by_script(name):
    m = g1.PARTS[name]()
    rep = m.patches.check()
    assert rep.ok, str(rep)
    assert all(p.recipe is not None for p in m.patches._p.values()), "every patch is a replayable query"


def _centroids(m, ids):
    return np.round(m.geometry.face_table.centroid[np.asarray(ids, int) - 1], 6)


@pytest.mark.parametrize("name", list(g1.PARTS))
def test_revision_b_survives_or_flags(name):
    m, rep = g1.revise(name)
    fresh = g1.PARTS[name]("B")
    flagged = {k for k, v in rep.items() if v["status"] != "ok"}
    for pname, sel in m.patches.items():
        if pname in flagged:
            assert rep[pname]["notes"], f"{pname} flagged without explanation"
            continue
        # survived: must be exactly what the script gives on rev B
        a = sorted(map(tuple, _centroids(m, sel.ids)))
        b = sorted(map(tuple, _centroids(fresh, fresh.patches[pname].ids)))
        assert a == b, f"{name}/{pname} reported ok but differs from a fresh run on rev B"
    # something really changed in every part's revision, so something must be flagged
    assert flagged, f"{name}: revision B changed the part but nothing was flagged"
    m.patches.acknowledge()
    assert not m.patches.check().overlaps
