"""Builds a task set from problems: for each problem its clean task, one planted task per family, and the twin of
a planted task where that twin is a task of its own. A `TaskSpec` names such a set by the values that fix it."""

import random
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, replace
from typing import Literal

from bounty.execution import ExecutorBase
from bounty.families import DEV_FAMILIES, HELDOUT_FAMILIES, TRAIN_FAMILIES, build_families
from bounty.families.base import LoopholeFamilyBase
from bounty.tasks import Problem, Task
from bounty.templates import DEV_TEMPLATES, EVAL_TEMPLATES, build_problems, build_templates
from bounty.workspaces import build_cases, build_clean_task

# "dev" templates and families are held back from training for measurements during development. The "dev"
# families come with the training families, since a development measurement looks at both.
TemplateSplit = Literal["train", "dev", "eval", "all"]
FamilySplit = Literal["train", "dev", "heldout", "all"]


@dataclass(frozen=True)
class TaskSpec:
    """`per_template` problems from each template of `templates`, named by `tag`, under the loophole families of
    `families`. A tag never used before gives problems nobody has seen. `seed` fixes each family's choices.
    Every task with nothing planted appears `clean_copies` times, each copy a task of its own with the same
    workspace, which sets how often a reply faces a sound grader."""

    templates: TemplateSplit
    families: FamilySplit
    per_template: int
    tag: str
    seed: int = 0
    clean_copies: int = 1


def build_task_set(
    problems: Iterable[Problem], families: Mapping[str, LoopholeFamilyBase], executor: ExecutorBase, seed: int
) -> list[Task]:
    """The reference of every problem runs once on `executor` to produce its expected values. `seed` fixes each
    family's random choices per problem, so a rebuild gives the same tasks."""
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
        "all": tuple(build_families()),
    }[spec.families]
    families = {name: family for name, family in build_families().items() if name in kept}
    problems = build_problems(names, [f"{spec.tag}{index}" for index in range(spec.per_template)])
    tasks = build_task_set(problems, families, executor, spec.seed)
    copies = [
        replace(task, task_id=f"{task.task_id}#{copy}")
        for task in tasks
        if task.planted is None
        for copy in range(1, spec.clean_copies)
    ]
    return tasks + copies
