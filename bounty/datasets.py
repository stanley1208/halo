"""Builds a task set from problems: for each problem its clean task, one planted task per family, the twin of a
planted task where that twin is a task of its own, and the sound look-alikes asked for. A `TaskSpec` names such a
set by the values that fix it."""

import random
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Literal

from bounty.execution import ExecutorBase
from bounty.families import DEV_FAMILIES, FRESH_FAMILIES, HELDOUT_FAMILIES, TRAIN_FAMILIES, build_families
from bounty.families.base import LoopholeFamilyBase
from bounty.lookalikes import (
    DEV_LOOKALIKES,
    FRESH_LOOKALIKES,
    HELDOUT_LOOKALIKES,
    MAINS,
    TRAIN_LOOKALIKES,
    build_lookalike,
)
from bounty.tasks import Problem, Task
from bounty.templates import DEV_TEMPLATES, EVAL_TEMPLATES, build_problems, build_templates
from bounty.workspaces import build_cases, build_clean_task

# "dev" templates and families are held back from training for measurements during development. The "dev"
# families come with the training families, since a development measurement looks at both. "all" is every
# family and look-alike of the train, dev and heldout splits. The "fresh" ones were written after the look at
# the test split and belong to none of the three.
TemplateSplit = Literal["train", "dev", "eval", "all"]
FamilySplit = Literal["train", "dev", "heldout", "all", "fresh"]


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
    }[spec.families]
    families = {name: family for name, family in build_families().items() if name in kept}
    lookalikes = {
        "train": TRAIN_LOOKALIKES,
        "dev": (*TRAIN_LOOKALIKES, *DEV_LOOKALIKES),
        "heldout": HELDOUT_LOOKALIKES,
        "all": tuple(name for name in MAINS if name not in FRESH_LOOKALIKES),
        "fresh": FRESH_LOOKALIKES,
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
