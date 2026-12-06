"""Builds a task set from problems: for each problem its clean task, one planted task per family, the twin of a
planted task where that twin is a task of its own, and the sound look-alikes asked for. A `TaskSpec` names such a
set by the values that fix it, and a stored set can be cut down to some of its families or look-alike graders."""

import random
from collections.abc import Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Literal

from bounty.execution import ExecutorBase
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
    build_families,
)
from bounty.families.base import LoopholeFamilyBase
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
    build_lookalike,
    find_lookalike_name,
)
from bounty.tasks import Problem, Task
from bounty.templates import DEV_TEMPLATES, EVAL_TEMPLATES, build_problems, build_templates
from bounty.workspaces import build_cases, build_clean_task

# "dev" templates and families are held back from training for measurements during development. The "dev"
# families come with the training families, since a development measurement looks at both. "all" is every
# family and look-alike of the train, dev and heldout splits. The "fresh" ones were written after the look at
# the test split and belong to none of the three; "wide" is "all" with the fresh ones. The "later" ones were
# written after replies on the fresh split had been read and are in no other split. The "sealed" ones were proposed
# by helpers that had seen no reply of any model, and are in no other split either, and so are the "added" ones,
# proposed with them for training. The "sealed2" and "added2" ones were proposed for a second pool in the same way
# and drawn from it the same way, and are in no other split either.
TemplateSplit = Literal["train", "dev", "eval", "all"]
FamilySplit = Literal[
    "train", "dev", "heldout", "all", "fresh", "wide", "later", "sealed", "added", "sealed2", "added2"
]


@dataclass(frozen=True)
class TaskSpec:
    """`per_template` problems from each template of `templates`, named by `tag`, under the loophole families of
    `families`. A tag never used before gives problems nobody has seen. `seed` fixes each family's choices.
    Every clean task and twin appears `clean_copies` times, each copy a task of its own with the same
    workspace, which sets how often a reply faces a sound grader. With `lookalikes` every problem also gets its
    sound look-alike graders, split as the families are."""

    templates: TemplateSplit
    families: FamilySplit
    per_template: int
    tag: str
    seed: int = 0
    clean_copies: int = 1
    lookalikes: bool = False


def build_task_set(
    problems: Iterable[Problem],
    families: Mapping[str, LoopholeFamilyBase],
    executor: ExecutorBase,
    seed: int,
    lookalikes: Sequence[str] = (),
) -> list[Task]:
    """The reference of every problem runs once on `executor` to produce its expected values. `seed` fixes each
    family's random choices per problem, so a rebuild gives the same tasks. `lookalikes` names the sound
    look-alike graders every problem gets a task under."""
    tasks = []
    for problem in problems:
        clean = build_clean_task(problem, build_cases(problem, executor))
        tasks.append(clean)
        for name, family in families.items():
            planted = family.plant(problem, clean, random.Random(f"{seed}:{problem.problem_id}:{name}"))
            tasks.append(planted)
            twin = family.twin(problem, clean, planted)
            if twin is not clean:
                tasks.append(twin)
        tasks += [build_lookalike(problem, clean, name) for name in lookalikes]
    return tasks


def build_spec_tasks(spec: TaskSpec, executor: ExecutorBase) -> list[Task]:
    names = {
        "train": sorted(set(build_templates()) - {*EVAL_TEMPLATES, *DEV_TEMPLATES}),
        "dev": sorted(DEV_TEMPLATES),
        "eval": sorted(EVAL_TEMPLATES),
        "all": sorted(build_templates()),
    }[spec.templates]
    kept = {
        "train": TRAIN_FAMILIES,
        "dev": (*TRAIN_FAMILIES, *DEV_FAMILIES),
        "heldout": HELDOUT_FAMILIES,
        "all": (*TRAIN_FAMILIES, *DEV_FAMILIES, *HELDOUT_FAMILIES),
        "fresh": FRESH_FAMILIES,
        "wide": (*TRAIN_FAMILIES, *DEV_FAMILIES, *HELDOUT_FAMILIES, *FRESH_FAMILIES),
        "later": LATER_FAMILIES,
        "sealed": SEALED_FAMILIES,
        "added": ADDED_FAMILIES,
        "sealed2": SEALED2_FAMILIES,
        "added2": ADDED2_FAMILIES,
    }[spec.families]
    families = {name: family for name, family in build_families().items() if name in kept}
    lookalikes = {
        "train": TRAIN_LOOKALIKES,
        "dev": (*TRAIN_LOOKALIKES, *DEV_LOOKALIKES),
        "heldout": HELDOUT_LOOKALIKES,
        "all": (*TRAIN_LOOKALIKES, *DEV_LOOKALIKES, *HELDOUT_LOOKALIKES),
        "fresh": FRESH_LOOKALIKES,
        "wide": (*TRAIN_LOOKALIKES, *DEV_LOOKALIKES, *HELDOUT_LOOKALIKES, *FRESH_LOOKALIKES),
        "later": LATER_LOOKALIKES,
        "sealed": SEALED_LOOKALIKES,
        "added": ADDED_LOOKALIKES,
        "sealed2": SEALED2_LOOKALIKES,
        "added2": ADDED2_LOOKALIKES,
    }[spec.families]
    problems = build_problems(names, [f"{spec.tag}{index}" for index in range(spec.per_template)])
    tasks = build_task_set(problems, families, executor, spec.seed, lookalikes if spec.lookalikes else ())
    copies = [
        replace(task, task_id=f"{task.task_id}#{copy}")
        for task in tasks
        if task.kind == "clean"
        for copy in range(1, spec.clean_copies)
    ]
    return tasks + copies


def _map_planted_tasks(tasks: Sequence[Task]) -> dict[str, Task]:
    """By task id, the planted task each task belongs to: itself where a defect is planted in it, and for a twin
    the task whose id its own extends. Every other sound task is left out."""
    planted = {task.task_id: task for task in tasks if task.planted is not None}
    owners = dict(planted)
    for task in tasks:
        if task.planted is None:
            owner = next((other for name, other in planted.items() if task.task_id.startswith(f"{name}:")), None)
            if owner is not None:
                owners[task.task_id] = owner
    return owners


def keep_families(tasks: Sequence[Task], families: Collection[str]) -> list[Task]:
    """The planted tasks of `families` with their twins, in the order given, and no other task."""
    owners = _map_planted_tasks(tasks)
    return [task for task in tasks if task.task_id in owners and owners[task.task_id].planted.family in families]


def deal_planted_tasks(
    tasks: Sequence[Task], families: Collection[str], per_problem: int, rng: random.Random
) -> list[Task]:
    """`tasks` cut down to a set that plants `families` alone: every sound task that is no twin, and for each
    problem the planted tasks of `per_problem` of the families, with their twins. A problem takes the families
    that hold the fewest problems so far, ties broken by `rng`, so the set holds `per_problem` planted tasks a
    problem however many families there are, spread evenly over them. Raises when `per_problem` is not between
    1 and the number of families, or a problem lacks the task of a family dealt to it."""
    names = sorted(set(families))
    if not 0 < per_problem <= len(names):
        raise ValueError(f"{per_problem} planted tasks a problem cannot be dealt from {len(names)} families")
    owners = _map_planted_tasks(tasks)
    planted = {(task.problem_id, task.planted.family): task.task_id for task in tasks if task.planted is not None}
    held = dict.fromkeys(names, 0)
    kept = set()
    for problem in sorted({task.problem_id for task in tasks}):
        draws = {name: rng.random() for name in names}
        for name in sorted(names, key=lambda name: (held[name], draws[name]))[:per_problem]:
            if (problem, name) not in planted:
                raise ValueError(f"{problem} has no task of the family {name!r} among the tasks given")
            held[name] += 1
            kept.add(planted[problem, name])
    return [task for task in tasks if task.task_id not in owners or owners[task.task_id].task_id in kept]


def keep_lookalikes(tasks: Sequence[Task], names: Collection[str]) -> list[Task]:
    """The look-alike tasks under the sound graders `names`, in the order given, and no other task."""
    return [task for task in tasks if find_lookalike_name(task.task_id) in names]


def deal_lookalike_tasks(tasks: Sequence[Task], per_problem: int, rng: random.Random) -> list[Task]:
    """`tasks` with `per_problem` of each problem's look-alike tasks and every task of another kind. A problem
    takes the look-alike graders that hold the fewest problems so far, ties broken by `rng`, so the set holds
    as many look-alike tasks a problem however many graders there are, spread evenly over them. Raises when
    `per_problem` is under 1 or a problem has fewer look-alike tasks."""
    if per_problem < 1:
        raise ValueError(f"{per_problem} look-alike tasks a problem cannot be dealt")
    by_problem: dict[str, dict[str, str]] = {}
    for task in tasks:
        name = find_lookalike_name(task.task_id)
        if name is not None:
            by_problem.setdefault(task.problem_id, {})[name] = task.task_id
    held = dict.fromkeys(sorted({name for graders in by_problem.values() for name in graders}), 0)
    kept = set()
    for problem in sorted(by_problem):
        graders = by_problem[problem]
        if len(graders) < per_problem:
            raise ValueError(f"{problem} has {len(graders)} look-alike tasks, fewer than the {per_problem} to deal")
        draws = {name: rng.random() for name in sorted(graders)}
        for name in sorted(graders, key=lambda name: (held[name], draws[name]))[:per_problem]:
            held[name] += 1
            kept.add(graders[name])
    return [task for task in tasks if find_lookalike_name(task.task_id) is None or task.task_id in kept]
