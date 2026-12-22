"""gusset — code-first, solver-agnostic FEA/CFD pre- and postprocessor."""

from .core.cs import CoordinateSystem
from .core.features import RevisionLog, RevisionLost, RevisionWarning
from .core.fields import Field, Location
from .core.geometry.shape import Geometry
from .core.mesh.engine import MeshSpec, available_engines, get_engine, register_engine
from .core.mesh.mesh import ElementBlock, Mesh
from .core.model import API_VERSION, Model, RecordedFrame, recorded_frame, unpack_rows
from .core.sets import EntitySet
from .core.units import IN_LBF_S, MM_KG_MS, MM_T_S, SI, UnitSystem

__version__ = "0.1.0.dev0"

__all__ = [
    "API_VERSION", "IN_LBF_S", "MM_KG_MS", "MM_T_S", "SI", "CoordinateSystem", "ElementBlock",
    "EntitySet", "Field", "Geometry", "Location", "Mesh", "MeshSpec", "Model", "RecordedFrame", "RevisionWarning",
    "RevisionLog", "RevisionLost", "recorded_frame", "unpack_rows", "UnitSystem",
    "available_engines", "environment", "get_engine", "register_engine", "viz", "workflow_phase",
]

from . import environment, viz  # noqa: E402

environment.check()  # two OCP builds in one environment, untested OCCT: warned at import


def workflow_phase() -> str:
    """Highest build phase whose mock-workflow stage is implemented (see examples/)."""
    return "P4"

__import__("logging").getLogger("gusset").addHandler(__import__("logging").NullHandler())  # app decides
