import os
import shutil

import pytest

os.environ.setdefault("GUSSET_CACHE", os.path.expanduser("~/.cache/gusset"))


def _has_gmsh():
    try:
        from gusset import available_engines
        return "gmsh" in available_engines()
    except Exception:
        return False


def _has_solver(name: str) -> bool:
    """True if the solver binary ``name`` (``ccx`` or ``mystran``) can be found the way gusset finds it."""
    if name == "ccx":
        from gusset.backends import calculix
        try:
            calculix.find_executable()
            return True
        except FileNotFoundError:
            return False
    return shutil.which(name) is not None


def pytest_collection_modifyitems(config, items):
    gmsh_ok = _has_gmsh()
    skip_gmsh = pytest.mark.skip(reason="gusset-gmsh plugin not installed")
    solvers: dict[str, bool] = {}
    for it in items:
        if "needs_gmsh" in it.keywords and not gmsh_ok:
            it.add_marker(skip_gmsh)
        # @pytest.mark.needs_solver("ccx"[, "mystran"]): skip, not fail, when a binary is missing
        for mk in it.iter_markers("needs_solver"):
            for name in (mk.args or ("ccx",)):
                if name not in solvers:
                    solvers[name] = _has_solver(name)
                if not solvers[name]:
                    it.add_marker(pytest.mark.skip(reason=f"{name} not installed"))


@pytest.fixture(scope="session")
def ref():
    from gusset.testing import refmodels
    return refmodels.get
