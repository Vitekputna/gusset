"""Structural FE problem definition (solver-neutral). Must never import gusset.cfd."""

from .problem import (
    Coupling,
    Fix,
    Issues,
    Load,
    PointMass,
    Problem,
    ProblemError,
    RefPoint,
    Section,
    Step,
    write_shell_deck,
)
from .results import Results, StepResult

__all__ = ["Coupling", "Fix", "Issues", "Load", "PointMass", "Problem", "ProblemError", "RefPoint", "Results",
           "Section", "Step", "StepResult", "write_shell_deck"]
