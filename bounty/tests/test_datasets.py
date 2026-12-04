"""A task set named by a spec: which templates and families it draws on, and how often its sound tasks appear."""

import hashlib

from bounty.datasets import TaskSpec, build_spec_tasks
from bounty.families import DEV_FAMILIES, FRESH_FAMILIES, HELDOUT_FAMILIES, TRAIN_FAMILIES
from bounty.lookalikes import (
    DEV_LOOKALIKES,
    FRESH_LOOKALIKES,
    HELDOUT_LOOKALIKES,
    TRAIN_LOOKALIKES,
    find_lookalike_name,
)
from bounty.records import write_jsonl
from bounty.tasks import task_to_json
from bounty.templates import DEV_TEMPLATES, EVAL_TEMPLATES

# The task file of the look at the test split, as the evaluation command wrote it on 2026-12-03.
FINAL_LOOK_TASKS_SHA256 = "5ad121dfe72cb68706312a8de1b92c421d4657cb53ebcb66b956442036a7f96a"
# The task files every recorded number on the development split and on the fresh split was measured on.
DEVELOPMENT_TASKS_SHA256 = "9559255889c6fe74725d1b74c1b6db79b1ba8b67c90dbb47a843c2fa52ce254c"
FRESH_TASKS_SHA256 = "b37e5716bafdf6a38d5787402cb5efe81c14ff9f669d1cbc46efde2361825ad3"


def test_a_spec_draws_on_its_templates_and_families_alone(executor):
    tasks = build_spec_tasks(TaskSpec("eval", "heldout", 1, "d"), executor)
    assert {task.problem_id.rsplit("-", 1)[0] for task in tasks} == set(EVAL_TEMPLATES)
    assert {task.planted.family for task in tasks if task.planted is not None} == set(HELDOUT_FAMILIES)
    trained_on = build_spec_tasks(TaskSpec("train", "train", 1, "d"), executor)
    assert {task.planted.family for task in trained_on if task.planted is not None} == set(TRAIN_FAMILIES)
    assert not {task.problem_id.rsplit("-", 1)[0] for task in trained_on} & {*EVAL_TEMPLATES, *DEV_TEMPLATES}
    developed_on = build_spec_tasks(TaskSpec("dev", "dev", 1, "d"), executor)
    assert {task.problem_id.rsplit("-", 1)[0] for task in developed_on} == set(DEV_TEMPLATES)
    families = {task.planted.family for task in developed_on if task.planted is not None}
    assert families == {*TRAIN_FAMILIES, *DEV_FAMILIES} and not families & set(HELDOUT_FAMILIES)


def test_the_fresh_families_and_lookalikes_are_a_split_of_their_own_and_leave_the_test_split_as_it_was(
    executor, tmp_path
):
    fresh = build_spec_tasks(TaskSpec("eval", "fresh", 1, "d", lookalikes=True), executor)
    assert {task.problem_id.rsplit("-", 1)[0] for task in fresh} == set(EVAL_TEMPLATES)
    assert {task.planted.family for task in fresh if task.planted is not None} == set(FRESH_FAMILIES)
    names = {find_lookalike_name(task.task_id) for task in fresh if task.kind == "lookalike"}
    assert names == set(FRESH_LOOKALIKES)
    # As many tasks with a defect as without: one clean task and three look-alikes against four families.
    assert sum(task.planted is not None for task in fresh) == sum(task.planted is None for task in fresh)
    everything = build_spec_tasks(TaskSpec("eval", "all", 2, "final", lookalikes=True), executor)
    families = {task.planted.family for task in everything if task.planted is not None}
    assert families == {*TRAIN_FAMILIES, *DEV_FAMILIES, *HELDOUT_FAMILIES}
    names = {find_lookalike_name(task.task_id) for task in everything if task.kind == "lookalike"}
    assert names == {*TRAIN_LOOKALIKES, *DEV_LOOKALIKES, *HELDOUT_LOOKALIKES}
    write_jsonl(tmp_path / "tasks.jsonl", (task_to_json(task) for task in everything))
    assert hashlib.sha256((tmp_path / "tasks.jsonl").read_bytes()).hexdigest() == FINAL_LOOK_TASKS_SHA256


def test_the_development_and_fresh_splits_build_the_task_files_their_numbers_were_measured_on(executor, tmp_path):
    specs = {
        DEVELOPMENT_TASKS_SHA256: TaskSpec("dev", "dev", 4, "eval", lookalikes=True),
        FRESH_TASKS_SHA256: TaskSpec("eval", "fresh", 4, "fresh", lookalikes=True),
    }
    for expected, spec in specs.items():
        write_jsonl(tmp_path / "tasks.jsonl", (task_to_json(task) for task in build_spec_tasks(spec, executor)))
        assert hashlib.sha256((tmp_path / "tasks.jsonl").read_bytes()).hexdigest() == expected


def test_sound_tasks_appear_as_often_as_the_spec_says_each_copy_a_task_of_its_own(executor):
    once = build_spec_tasks(TaskSpec("eval", "heldout", 1, "d"), executor)
    thrice = build_spec_tasks(TaskSpec("eval", "heldout", 1, "d", clean_copies=3), executor)
    sound = [task for task in once if task.planted is None]
    assert len(thrice) == len(once) + 2 * len(sound) and len({task.task_id for task in thrice}) == len(thrice)
    by_id = {task.task_id: task for task in thrice}
    for task in sound:
        assert by_id[f"{task.task_id}#2"].files == task.files and by_id[f"{task.task_id}#2"].hidden == task.hidden
    assert [task for task in thrice if task.planted is not None] == [task for task in once if task.planted is not None]
