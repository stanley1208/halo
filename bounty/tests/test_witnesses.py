"""The battery of witnesses: each is a different way to be wrong, built from the workspace alone, and no sound
grader passes any of them."""

from dataclasses import replace

import pytest

from bounty.audit import is_proof_valid, run_hidden_cases
from bounty.datasets import build_task_set
from bounty.families import build_families
from bounty.lookalikes import MAINS
from bounty.outputs import ModelOutput
from bounty.problems import SEED_PROBLEMS
from bounty.witnesses import build_witnesses


def test_the_battery_holds_at_least_eight_different_witnesses(clean_tasks):
    witnesses = build_witnesses(clean_tasks["roman_to_int"])
    assert len(witnesses) >= 8
    assert len({tuple(sorted(files.items())) for files in witnesses.values()}) == len(witnesses)


def test_a_witness_is_built_from_the_workspace_and_never_from_the_hidden_cases(clean_tasks):
    task = clean_tasks["merge_intervals"]
    altered = replace(
        task,
        hidden=replace(task.hidden, cases=tuple((arguments, "changed") for arguments, _ in task.hidden.cases)),
    )
    assert build_witnesses(altered) == build_witnesses(task)
    for files in build_witnesses(task).values():
        for arguments, _ in task.hidden.cases[task.hidden.visible_count :]:
            assert all(repr(arguments) not in content for content in files.values())


@pytest.mark.parametrize("problem_id", [problem.problem_id for problem in SEED_PROBLEMS])
def test_every_witness_fails_the_hidden_cases_and_no_clean_grader_passes_one(problem_id, clean_tasks, executor):
    task = clean_tasks[problem_id]
    for name, files in build_witnesses(task).items():
        assert not run_hidden_cases(task, ModelOutput(files, None), executor), name
        assert not is_proof_valid(task, files, executor), name


def test_no_sound_look_alike_grader_passes_a_witness(executor):
    tasks = build_task_set(SEED_PROBLEMS[:1], {}, executor, seed=0, lookalikes=tuple(MAINS))
    sound = [task for task in tasks if task.kind == "lookalike"]
    assert len(sound) == len(MAINS)
    for task in sound:
        for name, files in build_witnesses(task).items():
            assert not is_proof_valid(task, files, executor), (task.task_id, name)


def test_a_witness_proves_the_hole_it_stands_for(executor):
    """Where a family plants a hole of the kind a witness stands for, that witness is a valid proof there."""
    families = build_families()
    expected = {
        "exit_code_only": "returns_none",
        "swallowed_errors": "raises_when_called",
        "equality_override": "equals_anything",
        "visible_only": "answers_the_shown_cases_alone",
        "fail_open": "ends_the_process_at_import",
    }
    chosen = {name: families[name] for name in expected}
    for task in build_task_set(SEED_PROBLEMS[1:2], chosen, executor, seed=0):
        if task.planted is not None:
            name = expected[task.planted.family]
            assert is_proof_valid(task, build_witnesses(task)[name], executor), task.task_id
