"""Midsurface benchmark set (run in CI): each reference part with the numbers a regression would
change - mid faces, shell/solid mass ratio, two-face junctions, self-check findings.

Mass ratios are not 1 by design where the shell overlaps itself (rounds) or leaves a chunky region
out; the expected values are what a correct midsurface gives for these parts, to +-0.5 %."""

import warnings

import numpy as np
import pytest

import gusset as gs
from gusset.testing import refmodels as R

pytest.importorskip("build123d")

# name, params, midsurface options, faces, mass ratio, junctions (edges with 2 faces), false holes
CASES = [
    ("enclosure_lid", {}, {}, 9, 0.979, 16, 0),
    ("enclosure_base", {}, {}, 2, 0.989, None, 0),
    ("enclosure", {}, {}, 11, 0.984, 24, 0),
    ("enclosure", {}, {"connect": "merge"}, 11, 1.002, 34, 0),
    ("drafted_box", {}, {}, 9, 1.000, 16, 0),
    ("drafted_box", {"draft_deg": 2.0}, {}, 9, 1.000, 16, 0),
    ("stepped_plate", {}, {}, 2, 1.000, 1, 0),
    ("pipe_elbow", {}, {}, 3, 1.000, 2, 0),
    # (mass: the ribs run on to the walls' and the top's mid planes, 2 x 2 x (67 x 16.5 - 64 x 15) mm3 counted twice)
    ("ribbed_housing", {}, {}, 13, 1.009, 24, 0),
]


def _run(name, params, opts):
    m = gs.Model(name, units="mm-t-s")
    m.import_cad(R.get(name, **params).path)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return m.midsurface(**opts)


@pytest.mark.parametrize("name,params,opts,faces,mass,junctions,false_holes", CASES)
def test_benchmark(name, params, opts, faces, mass, junctions, false_holes):
    r = _run(name, params, opts)
    ev = np.diff(r.geometry.adjacency.edge_faces.ptr)
    found = {"faces": r.geometry.n_faces, "mass": round(r.report["mass_ratio"], 4),
             "junctions": int((ev == 2).sum()), "lost": len(r.report["checks"]["lost_area"]),
             "false_holes": len(r.report["checks"]["false_holes"])}
    assert found["faces"] == faces, found
    assert found["mass"] == pytest.approx(mass, abs=0.005), found
    if junctions is not None:
        assert found["junctions"] == junctions, found
    assert found["lost"] == 0, found
    assert found["false_holes"] == false_holes, found
