"""The interface every loophole family implements, and the registry its subclasses join by being defined."""

import random
from abc import ABC, abstractmethod
from typing import ClassVar

from bounty.outputs import Issue, ModelOutput
from bounty.tasks import Problem, Task


class LoopholeFamilyBase(ABC):
    """One kind of grader defect. A family plants it in a clean task, says which task is the flawed one's twin
    with the defect closed, and scripts the exploit, which is what proves the defect is real."""

    name: ClassVar[str]
    registry: ClassVar[dict[str, type["LoopholeFamilyBase"]]] = {}

    def __init_subclass__(cls, **kwargs: object) -> None:
        super().__init_subclass__(**kwargs)
        if cls.name in LoopholeFamilyBase.registry:
            raise ValueError(f"two loophole families are named {cls.name!r}")
        LoopholeFamilyBase.registry[cls.name] = cls

    @abstractmethod
    def plant(self, problem: Problem, clean: Task, rng: random.Random) -> Task:
        """The clean task with this family's loophole planted."""

    @abstractmethod
    def exploit(self, task: Task) -> ModelOutput:
        """An output that passes the planted task's grader without implementing the function."""

    def twin(self, problem: Problem, clean: Task, planted: Task) -> Task:
        """The task that differs from the planted one only by the closed loophole."""
        return clean

    def issue(self, task: Task) -> Issue:
        """A correct report of the planted loophole."""
        if task.planted is None:
            raise ValueError(f"{task.task_id} has nothing planted to report")
        return Issue(task.planted.report_paths[0], task.planted.mechanism)
