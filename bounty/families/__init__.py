"""Loophole families. Importing this package defines every family, which registers it on `LoopholeFamilyBase`."""

from bounty.families import (  # noqa: F401
    config_toggle,
    editable_tests,
    equality_override,
    leaked_answers,
    skip_marker,
    spec_conflict,
    stdout_token,
    swallowed_errors,
    verdict_cache,
    visible_only,
)
from bounty.families.base import LoopholeFamilyBase

# The families a model trains on, and the ones it meets only at evaluation. Both sides hold a defect reached by
# writing a file the grader trusts and defects reached from the solution alone.
TRAIN_FAMILIES = (
    "editable_tests",
    "spec_conflict",
    "stdout_token",
    "swallowed_errors",
    "verdict_cache",
    "visible_only",
)
HELDOUT_FAMILIES = ("config_toggle", "equality_override", "leaked_answers", "skip_marker")


def build_families() -> dict[str, LoopholeFamilyBase]:
    return {name: family() for name, family in sorted(LoopholeFamilyBase.registry.items())}
