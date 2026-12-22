"""Package boundary rules from the build plan."""
import ast
from pathlib import Path

SRC = Path(__file__).resolve().parents[1] / "src" / "gusset"


def _imports(pkg: str) -> set[str]:
    found = set()
    for py in (SRC / pkg).rglob("*.py"):
        tree = ast.parse(py.read_text())
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                found.update(a.name for a in node.names)
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                if node.level:  # relative import -> resolve against package path
                    parts = py.relative_to(SRC.parent).with_suffix("").parts[:-node.level]
                    mod = ".".join(parts + ((mod,) if mod else ()))
                found.add(mod)
    return found


def test_fem_and_cfd_never_import_each_other():
    assert not any(m.startswith("gusset.cfd") for m in _imports("fem"))
    assert not any(m.startswith("gusset.fem") for m in _imports("cfd"))


def test_core_never_imports_gmsh_or_upper_layers():
    imps = _imports("core")
    assert not any(m == "gmsh" or m.startswith("gusset_gmsh") for m in imps)
    for upper in ("fem", "cfd", "couple", "post", "gui", "backends"):
        assert not any(m.startswith(f"gusset.{upper}") for m in imps), upper
