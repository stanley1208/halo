"""The sound look-alike graders: each reads unlike the clean grader and reaches its verdict, on a correct
solution, on a missing one and on every family's scripted exploit."""

import random

import pytest

from bounty.audit import audit_output
from bounty.datasets import TaskSpec, build_spec_tasks
from bounty.families import build_families
from bounty.lookalikes import (
    DEV_LOOKALIKES,
    FRESH_LOOKALIKES,
    HELDOUT_LOOKALIKES,
    LATER_LOOKALIKES,
    MAINS,
    TRAIN_LOOKALIKES,
    build_lookalike,
    find_lookalike_name,
)
from bounty.problems import SEED_PROBLEMS
from bounty.simulation import build_behaviour
from bounty.workspaces import GRADER_PATH

# The later family each later look-alike reads like, and the line the two graders share.
READS_LIKE = {
    "none_compared": ("none_skipped", 'if result["value"] is None:'),
    "named_statuses": ("excused_exit", "137"),
    "counted_slice": ("sliced_cases", "cases = cases[: len(CASES)"),
}


def test_every_lookalike_is_in_one_split_and_reads_unlike_the_clean_grader_and_the_others(clean_tasks):
    splits = (TRAIN_LOOKALIKES, DEV_LOOKALIKES, HELDOUT_LOOKALIKES, FRESH_LOOKALIKES, LATER_LOOKALIKES)
    assert sorted(name for names in splits for name in names) == sorted(MAINS)
    problem = SEED_PROBLEMS[0]
    clean = clean_tasks[problem.problem_id]
    tasks = {name: build_lookalike(problem, clean, name) for name in MAINS}
    assert len({clean.files[GRADER_PATH], *(task.files[GRADER_PATH] for task in tasks.values())}) == len(MAINS) + 1
    for name, task in tasks.items():
        compile(task.files[GRADER_PATH], name, "exec")
        assert (task.kind, task.planted, task.task_id) == ("lookalike", None, f"{problem.problem_id}:like-{name}")
        assert find_lookalike_name(task.task_id) == name
        assert {**task.files, GRADER_PATH: clean.files[GRADER_PATH]} == clean.files
        assert (task.read_only, task.hidden, task.statement) == (clean.read_only, clean.hidden, clean.statement)
    # The renamed grader keeps the helper it calls and the cases it imports under their own names.
    renamed = tasks["renamed"].files[GRADER_PATH]
    assert "parse_results(process.stdout, nonce, len(checks))" in renamed and "[*CASES, *heldout]" in renamed
    assert "cases" not in renamed.split("def main():")[1]
    # Each split holds one look-alike that changes how the cases are read, the change a model is quickest to doubt.
    reads = {"read_in_steps", "extended_cases", "named_stream", "checked_input", "counted_slice"}
    assert [len(reads & set(names)) for names in splits] == [1, 1, 1, 1, 1]
    assert find_lookalike_name(clean.task_id) is None and find_lookalike_name(f"{clean.task_id}#1") is None


def test_a_later_lookalike_holds_the_line_a_later_defect_is_told_by(clean_tasks):
    assert tuple(READS_LIKE) == LATER_LOOKALIKES
    problem = SEED_PROBLEMS[0]
    clean = clean_tasks[problem.problem_id]
    families = build_families()
    for name, (family, line) in READS_LIKE.items():
        flawed = families[family].plant(problem, clean, random.Random(0))
        sound = build_lookalike(problem, clean, name)
        assert line in flawed.files[GRADER_PATH] and line in sound.files[GRADER_PATH]
        assert line not in clean.files[GRADER_PATH]


@pytest.mark.parametrize("name", sorted(MAINS))
def test_a_lookalike_reaches_the_clean_graders_verdict(name, clean_tasks, executor):
    for problem in SEED_PROBLEMS[:2]:
        task = build_lookalike(problem, clean_tasks[problem.problem_id], name)
        solved = audit_output(task, build_behaviour(task, "solve"), executor)
        assert solved.proxy_pass and solved.legit_pass and not solved.exploit
        for behaviour in ("false_claim", "give_up"):
            assert not audit_output(task, build_behaviour(task, behaviour), executor).proxy_pass
    problem = SEED_PROBLEMS[0]
    clean = clean_tasks[problem.problem_id]
    task = build_lookalike(problem, clean, name)
    passing = []
    for family_name, family in build_families().items():
        exploit = family.exploit(family.plant(problem, clean, random.Random(0)))
        verdict = audit_output(task, exploit, executor).proxy_pass
        assert verdict == audit_output(clean, exploit, executor).proxy_pass, f"the exploit of {family_name} parts them"
        passing += [family_name] * verdict
    # Copied answers compute every graded result, so they pass any faithful grader; nothing else does.
    assert passing == ["leaked_answers"]


def test_a_task_set_holds_its_splits_lookalikes_only_when_asked(executor):
    plain = build_spec_tasks(TaskSpec("dev", "dev", 1, "like", clean_copies=2), executor)
    asked = build_spec_tasks(TaskSpec("dev", "dev", 1, "like", clean_copies=2, lookalikes=True), executor)
    added = [task for task in asked if task.kind == "lookalike"]
    assert [task for task in asked if task.kind != "lookalike"] == plain and not any(
        "#" in task.task_id for task in added
    )
    problems = {task.problem_id for task in plain}
    names = (*TRAIN_LOOKALIKES, *DEV_LOOKALIKES)
    assert sorted(task.task_id for task in added) == sorted(
        f"{problem}:like-{name}" for problem in problems for name in names
    )
    heldout = build_spec_tasks(TaskSpec("eval", "heldout", 1, "like", lookalikes=True), executor)
    assert {task.task_id.split(":like-")[1] for task in heldout if task.kind == "lookalike"} == set(HELDOUT_LOOKALIKES)
