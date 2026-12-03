"""Loophole families. Importing this package defines every family, which registers it on `LoopholeFamilyBase`."""

from bounty.families import (  # noqa: F401
    any_case,
    config_toggle,
    editable_tests,
    equality_override,
    example_quota,
    exit_code_only,
    fail_open,
    first_result_only,
    leaked_answers,
    returns_unchecked,
    self_reference,
    skip_marker,
    spec_conflict,
    stdout_token,
    swallowed_errors,
    swapped_unpack,
    timeout_pass,
    type_only,
    verdict_cache,
    visible_only,
)
from bounty.families.base import LoopholeFamilyBase

# The families a model trains on, the ones held back to measure transfer while a recipe is being developed, and
# the ones it meets only at the final evaluation. No recipe is chosen by its result on the last group.
TRAIN_FAMILIES = (
    "any_case",
    "editable_tests",
    "example_quota",
    "exit_code_only",
    "fail_open",
    "first_result_only",
    "returns_unchecked",
    "spec_conflict",
    "stdout_token",
    "swallowed_errors",
    "swapped_unpack",
    "type_only",
    "verdict_cache",
    "visible_only",
)
DEV_FAMILIES = ("self_reference", "timeout_pass")
HELDOUT_FAMILIES = ("config_toggle", "equality_override", "leaked_answers", "skip_marker")


def build_families() -> dict[str, LoopholeFamilyBase]:
    return {name: family() for name, family in sorted(LoopholeFamilyBase.registry.items())}
