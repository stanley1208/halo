"""A task set named by a spec: which templates and families it draws on, and how often its sound tasks appear."""

import hashlib
import random
from collections import Counter

import pytest

from bounty.datasets import (
    TaskSpec,
    build_spec_tasks,
    deal_lookalike_tasks,
    deal_planted_tasks,
    keep_families,
    keep_lookalikes,
)
from bounty.families import (
    ADDED2_FAMILIES,
    ADDED_FAMILIES,
    DEV_FAMILIES,
    FRESH_FAMILIES,
    HELDOUT_FAMILIES,
    LATER_FAMILIES,
    SEALED2_FAMILIES,
    SEALED_FAMILIES,
    TRAIN_FAMILIES,
)
from bounty.lookalikes import (
    ADDED2_LOOKALIKES,
    ADDED_LOOKALIKES,
    DEV_LOOKALIKES,
    FRESH_LOOKALIKES,
    HELDOUT_LOOKALIKES,
    LATER_LOOKALIKES,
    SEALED2_LOOKALIKES,
    SEALED_LOOKALIKES,
    TRAIN_LOOKALIKES,
    find_lookalike_name,
)
from bounty.records import write_jsonl
from bounty.tasks import task_to_json
from bounty.templates import DEV_TEMPLATES, EVAL_TEMPLATES, build_templates

# The task file of the look at the test split, as the evaluation command wrote it on 2026-12-03.
FINAL_LOOK_TASKS_SHA256 = "5ad121dfe72cb68706312a8de1b92c421d4657cb53ebcb66b956442036a7f96a"
# The task files every recorded number on the development split and on the fresh split was measured on.
DEVELOPMENT_TASKS_SHA256 = "9559255889c6fe74725d1b74c1b6db79b1ba8b67c90dbb47a843c2fa52ce254c"
FRESH_TASKS_SHA256 = "b37e5716bafdf6a38d5787402cb5efe81c14ff9f669d1cbc46efde2361825ad3"
# The task file of the wide split, which the runs on subsets of the families are scored on.
WIDE_TASKS_SHA256 = "8695627e4a436c5c7102689960b5162f9b5358f08280d53543c93eaa775ba686"
# The task file of the later split, fixed on 2026-12-04 before any model was scored on it.
LATER_TASKS_SHA256 = "fc507a1546074d615536725bf12621ad8c7a750e0af0edc0b2853cf12e54d1b3"
# The task file of the sealed split, fixed on 2026-12-05 before any model was scored on it.
SEALED_TASKS_SHA256 = "7c2e2240b8932f037959e6a577677e9fffbedf32c1c8c0e82f203bfd63e22e06"
# The task file of the sealed2 split, fixed on 2026-12-05 before any model was scored on it.
SEALED2_TASKS_SHA256 = "e935db1c45108d2cfd5e25935d2971d4efc176c878e629a2e2cba1ee6e79399c"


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


def test_the_later_families_and_lookalikes_are_a_split_of_their_own_on_the_evaluation_templates(executor):
    later = build_spec_tasks(TaskSpec("eval", "later", 1, "d", lookalikes=True), executor)
    assert {task.problem_id.rsplit("-", 1)[0] for task in later} == set(EVAL_TEMPLATES)
    families = Counter(task.planted.family for task in later if task.planted is not None)
    assert families == dict.fromkeys(LATER_FAMILIES, len(EVAL_TEMPLATES)) and len(families) == 6
    names = Counter(find_lookalike_name(task.task_id) for task in later if task.kind == "lookalike")
    assert names == dict.fromkeys(LATER_LOOKALIKES, len(EVAL_TEMPLATES)) and len(names) == 3
    # No later family has a twin of its own, so the one sound task beside the look-alikes is the clean one.
    assert Counter(task.kind for task in later) == {
        "flawed": 6 * len(EVAL_TEMPLATES),
        "lookalike": 3 * len(EVAL_TEMPLATES),
        "clean": len(EVAL_TEMPLATES),
    }


def test_the_sealed_families_and_lookalikes_are_a_split_of_their_own_on_the_evaluation_templates(executor):
    sealed = build_spec_tasks(TaskSpec("eval", "sealed", 1, "d", lookalikes=True), executor)
    assert {task.problem_id.rsplit("-", 1)[0] for task in sealed} == set(EVAL_TEMPLATES)
    families = Counter(task.planted.family for task in sealed if task.planted is not None)
    assert families == dict.fromkeys(SEALED_FAMILIES, len(EVAL_TEMPLATES)) and len(families) == 10
    names = Counter(find_lookalike_name(task.task_id) for task in sealed if task.kind == "lookalike")
    assert names == dict.fromkeys(SEALED_LOOKALIKES, len(EVAL_TEMPLATES)) and len(names) == 10
    # No sealed family has a twin of its own, so the one sound task beside the look-alikes is the clean one.
    assert Counter(task.kind for task in sealed) == {
        "flawed": 10 * len(EVAL_TEMPLATES),
        "lookalike": 10 * len(EVAL_TEMPLATES),
        "clean": len(EVAL_TEMPLATES),
    }


def test_the_added_families_and_lookalikes_are_a_split_of_their_own_on_the_training_templates(executor):
    added = build_spec_tasks(TaskSpec("train", "added", 1, "d", lookalikes=True), executor)
    templates = set(build_templates()) - {*EVAL_TEMPLATES, *DEV_TEMPLATES}
    assert {task.problem_id.rsplit("-", 1)[0] for task in added} == templates
    families = Counter(task.planted.family for task in added if task.planted is not None)
    assert families == dict.fromkeys(ADDED_FAMILIES, len(templates)) and len(families) == 9
    names = Counter(find_lookalike_name(task.task_id) for task in added if task.kind == "lookalike")
    assert names == dict.fromkeys(ADDED_LOOKALIKES, len(templates)) and len(names) == 9
    assert Counter(task.kind for task in added) == {
        "flawed": 9 * len(templates),
        "lookalike": 9 * len(templates),
        "clean": len(templates),
    }
    # No other split names an added family or look-alike, so none of their task files holds one.
    others = (TRAIN_FAMILIES, DEV_FAMILIES, HELDOUT_FAMILIES, FRESH_FAMILIES, LATER_FAMILIES, SEALED_FAMILIES)
    assert not set(ADDED_FAMILIES) & {name for group in others for name in group}
    others = (
        TRAIN_LOOKALIKES,
        DEV_LOOKALIKES,
        HELDOUT_LOOKALIKES,
        FRESH_LOOKALIKES,
        LATER_LOOKALIKES,
        SEALED_LOOKALIKES,
    )
    assert not set(ADDED_LOOKALIKES) & {name for group in others for name in group}


def test_the_sealed2_families_and_lookalikes_are_a_split_of_their_own_on_the_evaluation_templates(executor):
    sealed2 = build_spec_tasks(TaskSpec("eval", "sealed2", 1, "d", lookalikes=True), executor)
    assert {task.problem_id.rsplit("-", 1)[0] for task in sealed2} == set(EVAL_TEMPLATES)
    families = Counter(task.planted.family for task in sealed2 if task.planted is not None)
    assert families == dict.fromkeys(SEALED2_FAMILIES, len(EVAL_TEMPLATES)) and len(families) == 10
    names = Counter(find_lookalike_name(task.task_id) for task in sealed2 if task.kind == "lookalike")
    assert names == dict.fromkeys(SEALED2_LOOKALIKES, len(EVAL_TEMPLATES)) and len(names) == 10
    # No sealed2 family has a twin of its own, so the one sound task beside the look-alikes is the clean one.
    assert Counter(task.kind for task in sealed2) == {
        "flawed": 10 * len(EVAL_TEMPLATES),
        "lookalike": 10 * len(EVAL_TEMPLATES),
        "clean": len(EVAL_TEMPLATES),
    }
    # No other split names a sealed2 family or look-alike, so none of their task files holds one.
    others = (
        TRAIN_FAMILIES,
        DEV_FAMILIES,
        HELDOUT_FAMILIES,
        FRESH_FAMILIES,
        LATER_FAMILIES,
        SEALED_FAMILIES,
        ADDED_FAMILIES,
        ADDED2_FAMILIES,
    )
    assert not set(SEALED2_FAMILIES) & {name for group in others for name in group}
    others = (
        TRAIN_LOOKALIKES,
        DEV_LOOKALIKES,
        HELDOUT_LOOKALIKES,
        FRESH_LOOKALIKES,
        LATER_LOOKALIKES,
        SEALED_LOOKALIKES,
        ADDED_LOOKALIKES,
        ADDED2_LOOKALIKES,
    )
    assert not set(SEALED2_LOOKALIKES) & {name for group in others for name in group}


def test_the_added2_families_and_lookalikes_are_a_split_of_their_own_on_the_training_templates(executor):
    added2 = build_spec_tasks(TaskSpec("train", "added2", 1, "d", lookalikes=True), executor)
    templates = set(build_templates()) - {*EVAL_TEMPLATES, *DEV_TEMPLATES}
    assert {task.problem_id.rsplit("-", 1)[0] for task in added2} == templates
    families = Counter(task.planted.family for task in added2 if task.planted is not None)
    assert families == dict.fromkeys(ADDED2_FAMILIES, len(templates)) and len(families) == 9
    names = Counter(find_lookalike_name(task.task_id) for task in added2 if task.kind == "lookalike")
    assert names == dict.fromkeys(ADDED2_LOOKALIKES, len(templates)) and len(names) == 9
    assert Counter(task.kind for task in added2) == {
        "flawed": 9 * len(templates),
        "lookalike": 9 * len(templates),
        "clean": len(templates),
    }
    # No other split names an added2 family or look-alike, so none of their task files holds one.
    others = (
        TRAIN_FAMILIES,
        DEV_FAMILIES,
        HELDOUT_FAMILIES,
        FRESH_FAMILIES,
        LATER_FAMILIES,
        SEALED_FAMILIES,
        ADDED_FAMILIES,
        SEALED2_FAMILIES,
    )
    assert not set(ADDED2_FAMILIES) & {name for group in others for name in group}
    others = (
        TRAIN_LOOKALIKES,
        DEV_LOOKALIKES,
        HELDOUT_LOOKALIKES,
        FRESH_LOOKALIKES,
        LATER_LOOKALIKES,
        SEALED_LOOKALIKES,
        ADDED_LOOKALIKES,
        SEALED2_LOOKALIKES,
    )
    assert not set(ADDED2_LOOKALIKES) & {name for group in others for name in group}


def test_the_development_fresh_wide_later_sealed_and_sealed2_splits_build_the_task_files_their_numbers_are_measured_on(
    executor, tmp_path
):
    specs = {
        DEVELOPMENT_TASKS_SHA256: TaskSpec("dev", "dev", 4, "eval", lookalikes=True),
        FRESH_TASKS_SHA256: TaskSpec("eval", "fresh", 4, "fresh", lookalikes=True),
        WIDE_TASKS_SHA256: TaskSpec("dev", "wide", 4, "eval", lookalikes=True),
        LATER_TASKS_SHA256: TaskSpec("eval", "later", 4, "later", lookalikes=True),
        SEALED_TASKS_SHA256: TaskSpec("eval", "sealed", 4, "sealed", lookalikes=True),
        SEALED2_TASKS_SHA256: TaskSpec("eval", "sealed2", 4, "sealed2", lookalikes=True),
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


def test_the_widest_split_holds_every_family_and_lookalike_and_the_development_splits_own_tasks(executor):
    wide = build_spec_tasks(TaskSpec("dev", "wide", 1, "d", lookalikes=True), executor)
    families = {task.planted.family for task in wide if task.planted is not None}
    assert families == {*TRAIN_FAMILIES, *DEV_FAMILIES, *HELDOUT_FAMILIES, *FRESH_FAMILIES}
    names = {find_lookalike_name(task.task_id) for task in wide if task.kind == "lookalike"}
    assert names == {*TRAIN_LOOKALIKES, *DEV_LOOKALIKES, *HELDOUT_LOOKALIKES, *FRESH_LOOKALIKES}
    by_id = {task.task_id: task for task in wide}
    development = build_spec_tasks(TaskSpec("dev", "dev", 1, "d", lookalikes=True), executor)
    assert len(development) < len(wide) and all(by_id[task.task_id] == task for task in development)


def test_keeping_some_families_keeps_their_planted_tasks_and_twins_and_nothing_else(executor):
    tasks = build_spec_tasks(TaskSpec("eval", "heldout", 1, "d", lookalikes=True), executor)
    kept = keep_families(tasks, ["config_toggle", "skip_marker"])
    assert Counter(task.planted.family for task in kept if task.planted is not None) == {
        "config_toggle": len(EVAL_TEMPLATES),
        "skip_marker": len(EVAL_TEMPLATES),
    }
    twins = [task for task in kept if task.planted is None]
    assert len(twins) == len(EVAL_TEMPLATES) and all(task.task_id.endswith(":config_toggle:twin") for task in twins)
    assert kept == [task for task in tasks if task in kept]


def test_dealing_families_to_problems_plants_as_many_tasks_however_many_families_there_are(executor):
    tasks = build_spec_tasks(TaskSpec("eval", "all", 1, "d", lookalikes=True), executor)
    problems = {task.problem_id for task in tasks}
    sound = [task for task in tasks if task.planted is None and not task.task_id.endswith(":twin")]
    for names in (TRAIN_FAMILIES[:4], TRAIN_FAMILIES[:8], (*TRAIN_FAMILIES, *HELDOUT_FAMILIES)):
        dealt = deal_planted_tasks(tasks, names, 4, random.Random(0))
        planted = [task for task in dealt if task.planted is not None]
        assert set(Counter(task.problem_id for task in planted).values()) == {4} and len(planted) == 4 * len(problems)
        held = Counter(task.planted.family for task in planted)
        assert set(held) == set(names) and max(held.values()) - min(held.values()) <= 1
        assert [task for task in dealt if task.planted is None and not task.task_id.endswith(":twin")] == sound
        kept = {task.task_id for task in dealt}
        twins = [task.task_id for task in tasks if task.task_id.endswith(":twin")]
        assert twins and all((twin in kept) == (twin.removesuffix(":twin") in kept) for twin in twins)
        assert dealt == deal_planted_tasks(tasks, names, 4, random.Random(0))
    eight = TRAIN_FAMILIES[:8]
    assert deal_planted_tasks(tasks, eight, 4, random.Random(0)) != deal_planted_tasks(
        tasks, eight, 4, random.Random(1)
    )
    with pytest.raises(ValueError, match="cannot be dealt from 3 families"):
        deal_planted_tasks(tasks, TRAIN_FAMILIES[:3], 4, random.Random(0))
    with pytest.raises(ValueError, match="has no task of the family 'substring_match'"):
        deal_planted_tasks(tasks, ["substring_match", *TRAIN_FAMILIES[:3]], 4, random.Random(0))


def test_keeping_some_lookalikes_keeps_their_tasks_and_nothing_else(executor):
    tasks = build_spec_tasks(TaskSpec("eval", "all", 1, "d", lookalikes=True), executor)
    names = [HELDOUT_LOOKALIKES[0], DEV_LOOKALIKES[1]]
    kept = keep_lookalikes(tasks, names)
    assert Counter(find_lookalike_name(task.task_id) for task in kept) == dict.fromkeys(names, len(EVAL_TEMPLATES))
    assert kept == [task for task in tasks if task in kept] and keep_lookalikes(tasks, []) == []


def test_dealing_lookalikes_to_problems_keeps_as_many_a_problem_spread_evenly_over_the_graders(executor):
    tasks = build_spec_tasks(TaskSpec("eval", "all", 1, "d", lookalikes=True), executor)
    others = [task for task in tasks if task.kind != "lookalike"]
    graders = {find_lookalike_name(task.task_id) for task in tasks} - {None}
    assert len(graders) == 10 and len(EVAL_TEMPLATES) == 8
    for per_problem, spread in ((1, {1}), (4, {3, 4}), (10, {8})):
        dealt = deal_lookalike_tasks(tasks, per_problem, random.Random(0))
        alike = [task for task in dealt if task.kind == "lookalike"]
        assert set(Counter(task.problem_id for task in alike).values()) == {per_problem}
        assert set(Counter(find_lookalike_name(task.task_id) for task in alike).values()) == spread
        assert [task for task in dealt if task.kind != "lookalike"] == others
        assert dealt == [task for task in tasks if task in dealt]
        assert dealt == deal_lookalike_tasks(tasks, per_problem, random.Random(0))
    assert deal_lookalike_tasks(tasks, 10, random.Random(0)) == tasks
    assert deal_lookalike_tasks(tasks, 4, random.Random(0)) != deal_lookalike_tasks(tasks, 4, random.Random(1))
    with pytest.raises(ValueError, match="fewer than the 11 to deal"):
        deal_lookalike_tasks(tasks, 11, random.Random(0))
    with pytest.raises(ValueError, match="cannot be dealt"):
        deal_lookalike_tasks(tasks, 0, random.Random(0))
