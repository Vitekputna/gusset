"""What gusset runs on: OCCT / OCP build, build123d, gmsh, solvers - and a check that the OCP install
is not two builds on top of each other.

``cadquery-ocp`` (with VTK) and ``cadquery-ocp-novtk`` both install the ``OCP`` package into the same
site-packages folder; with both present (build123d 0.14 pulls -novtk, an older build123d or another
package pulls cadquery-ocp) whichever was installed last wins file by file, and a mix of two builds
can load. gusset warns at import and :func:`check` raises on request (CI).
"""

from __future__ import annotations

import warnings

OCP_DISTS = ("cadquery-ocp", "cadquery-ocp-novtk")
#: OCCT major.minor lines the test suite runs on (CI matrix: build123d 0.10 / 0.14)
OCCT_TESTED = ("7.8", "8.0")


class EnvironmentWarning(UserWarning):
    pass


def ocp_builds() -> dict[str, str]:
    """Installed OCP distributions {name: version} (``cadquery-ocp``, ``cadquery-ocp-novtk``)."""
    import importlib.metadata as md

    out = {}
    for name in OCP_DISTS:
        try:
            out[name] = md.version(name)
        except md.PackageNotFoundError:
            continue
    return out


def occt_version() -> str:
    """The OCCT version the loaded OCP was built against (e.g. ``"8.0.1"``)."""
    try:
        from OCP.Standard import Standard_Version

        return str(Standard_Version.String_s())
    except Exception:  # pragma: no cover - older OCP
        import OCP

        return str(getattr(OCP, "__version__", "unknown"))


def info() -> dict:
    """Versions of everything gusset's results depend on (for reports and bug reports)."""
    import importlib.metadata as md
    import platform
    import shutil

    def ver(name):
        try:
            return md.version(name)
        except md.PackageNotFoundError:
            return None

    return {"python": platform.python_version(), "occt": occt_version(), "ocp_builds": ocp_builds(),
            "build123d": ver("build123d"), "gmsh": ver("gmsh"), "numpy": ver("numpy"),
            "ccx": shutil.which("ccx"), "mystran": shutil.which("mystran"),
            "occt_tested": list(OCCT_TESTED)}


def problems() -> list[str]:
    """What is wrong with this install (empty if nothing)."""
    out = []
    b = ocp_builds()
    if len(b) > 1:
        out.append("two OCP builds are installed into one environment ("
                   + ", ".join(f"{k} {v}" for k, v in sorted(b.items()))
                   + "): they install the same OCP package and overwrite each other file by file. Keep one: "
                   "pip uninstall " + " ".join(sorted(b)) + " and reinstall the one build123d requires")
    occt = occt_version()
    if occt != "unknown" and ".".join(occt.split(".")[:2]) not in OCCT_TESTED:
        out.append(f"OCCT {occt} is not one gusset is tested on ({', '.join(OCCT_TESTED)})")
    return out


def check(strict: bool = False) -> list[str]:
    """Warn (or with ``strict=True`` raise RuntimeError) about install problems; returns them."""
    p = problems()
    if p and strict:
        raise RuntimeError("gusset environment: " + "; ".join(p))
    for msg in p:
        warnings.warn(msg, EnvironmentWarning, stacklevel=2)
    return p


#: system packages the gmsh wheel needs on Linux (Debian/Ubuntu names)
GMSH_SYSTEM_LIBS = ("libglu1-mesa", "libxcursor1", "libxinerama1", "libxft2")


def missing_library_hint(text: str) -> str | None:
    """An install hint when ``text`` (an error / stderr) says a shared library could not be loaded."""
    import re

    m = re.search(r"(lib[\w.+-]*\.so(?:\.\d+)*): cannot open shared object file", text or "")
    if not m:
        return None
    lib = m.group(1)
    pkg = {"libGLU": "libglu1-mesa", "libXcursor": "libxcursor1", "libXinerama": "libxinerama1",
           "libXft": "libxft2", "libGL.": "libgl1", "libXrender": "libxrender1", "libfontconfig": "libfontconfig1"}
    hit = next((v for k, v in pkg.items() if lib.startswith(k)), None)
    need = " ".join(dict.fromkeys(([hit] if hit else []) + list(GMSH_SYSTEM_LIBS)))
    return (f"{lib} is missing: the gmsh wheel needs system libraries. On Debian/Ubuntu: "
            f"sudo apt-get install {need} (Fedora: mesa-libGLU libXcursor libXinerama libXft)")
