"""Problem templates. Importing this package defines every template, which registers it on `ProblemTemplateBase`."""

from collections.abc import Sequence

from bounty.tasks import Problem
from bounty.templates import grids, intervals, numbers, sequences, text  # noqa: F401
from bounty.templates.base import ProblemTemplateBase

# Templates a model trains on, and templates whose problems appear only in evaluation, so that an evaluation
# problem is never a re-parameterised training problem.
EVAL_TEMPLATES = (
    "abbreviate",
    "brackets",
    "checksum",
    "count_regions",
    "free_slots",
    "interleave",
    "spiral",
    "summary",
)


def build_templates() -> dict[str, ProblemTemplateBase]:
    return {name: template() for name, template in sorted(ProblemTemplateBase.registry.items())}


def build_problems(names: Sequence[str], seeds: Sequence[str]) -> list[Problem]:
    """One problem per template name and seed, in that order."""
    templates = build_templates()
    return [templates[name].build(seed) for name in names for seed in seeds]
