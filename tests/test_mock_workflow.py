"""The mock workflow script is an integration test for every implemented phase."""
import importlib.util
from pathlib import Path

import pytest

import gusset

EX = Path(__file__).resolve().parents[1] / "examples" / "mock_workflow.py"


@pytest.mark.needs_gmsh
@pytest.mark.needs_solver("ccx")  # phase P3 runs CalculiX
def test_mock_workflow_runs_up_to_current_phase(tmp_path):
    spec = importlib.util.spec_from_file_location("mock_workflow", EX)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    res = mod.run(gusset.workflow_phase(), tmp_path)
    assert res["faces"] > 0
    phase = int(gusset.workflow_phase()[1:])
    if phase >= 1:
        assert res["washers"] > 0 and res["patches"]["washers"] > 0
    if phase >= 2:
        assert res["deck"] and all(Path(d).exists() for d in res["deck"])
    if phase >= 3:
        assert res["f1"] > 0 and res["min_mos"] > 0 and Path(res["report"]).exists()
        if "solver_agreement" in res:
            assert res["solver_agreement"] < 1e-5
    if phase >= 4:
        assert res["blockers"]["fillets"] == 2 and res["blockers"]["steps"] == 1
        assert {r["callout"]: r["qty"] for r in res["hole_table"]}["Ø9 THRU, CBORE Ø15 x 5 DEEP"] == 4
        assert len(res["prep"]["removed"]) == 6 and not res["prep"]["refused"]  # + hole-entry chamfer
        assert res["mesh_ready"]["fillets"] == 1 and res["mesh_ready"]["slivers<1"] == 0
        assert res["midsurface"]["thicknesses"] == [2.0] and res["midsurface"]["faces"] == 7
        assert any("flipped" in n for n in res["midsurface"]["shell_problem"])
