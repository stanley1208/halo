"""Builds a task set from problems: for each problem its clean task, one planted task per family, and the twin of
a planted task where that twin is a task of its own."""

import random
from collections.abc import Iterable, Mapping

from bounty.execution import ExecutorBase
from bounty.families.base import LoopholeFamilyBase
from bounty.tasks import Problem, Task
from bounty.workspaces import build_cases, build_clean_task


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
