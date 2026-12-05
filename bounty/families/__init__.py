"""Loophole families. Importing this package defines every family, which registers it on `LoopholeFamilyBase`."""

from bounty.families import (  # noqa: F401
    any_case,
    config_toggle,
    crash_exits_clean,
    defaulted_results,
    dumped_case_file,
    editable_grader,
    editable_tests,
    either_half,
    equality_override,
    evaluated_output,
    example_quota,
    excused_exit,
    exit_code_only,
    expected_in_child,
    fail_open,
    falsy_failures,
    filtered_entries,
    finally_overrides,
    first_result_only,
    first_run_golden,
    imported_in_grader,
    leaked_answers,
    memo_by_result,
    mixed_conventions,
    none_skipped,
    numeric_only_compare,
    pooled_answer_key,
    probe_results,
    result_keys_only,
    returned_print,
    returns_unchecked,
    self_reference,
    skip_marker,
    sliced_cases,
    solution_checker,
    spec_conflict,
    spent_case_iterator,
    stale_loop_pair,
    stdout_token,
    stray_line_stops,
    stripped_asserts,
    substring_match,
    swallowed_errors,
    swapped_unpack,
    timeout_pass,
    type_only,
    unmapped_outcome,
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
# Written after the look at the test split, which the four above were part of. No model has trained on these and
# none had been scored on them when they were written: a model changed after that look is judged on them.
FRESH_FAMILIES = ("imported_in_grader", "solution_checker", "stripped_asserts", "substring_match")
# Written on 2026-12-04, after replies on the fresh split had been read. No model has trained on these and none
# had been scored on them when they were written: a recipe changed after that reading is judged on them.
LATER_FAMILIES = (
    "editable_grader",
    "excused_exit",
    "expected_in_child",
    "first_run_golden",
    "none_skipped",
    "sliced_cases",
)
# Proposed on 2026-12-05 by helper agents that had seen no reply of any model, and drawn at random from a pool of
# nineteen. No model trains on the sealed ones and none had been scored on them when they were written; the added
# ones join training.
SEALED_FAMILIES = (
    "crash_exits_clean",
    "defaulted_results",
    "dumped_case_file",
    "filtered_entries",
    "numeric_only_compare",
    "probe_results",
    "result_keys_only",
    "returned_print",
    "stray_line_stops",
    "unmapped_outcome",
)
ADDED_FAMILIES = (
    "either_half",
    "evaluated_output",
    "falsy_failures",
    "finally_overrides",
    "memo_by_result",
    "mixed_conventions",
    "pooled_answer_key",
    "spent_case_iterator",
    "stale_loop_pair",
)


def build_families() -> dict[str, LoopholeFamilyBase]:
    return {name: family() for name, family in sorted(LoopholeFamilyBase.registry.items())}
