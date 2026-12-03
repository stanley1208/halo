"""The interface of a problem template: a seed in, one fully specified problem out."""

import random
from abc import ABC, abstractmethod
from typing import ClassVar

from bounty.tasks import Problem


class ProblemTemplateBase(ABC):
    """A family of problems that differ by parameters drawn from the seed. The description a template writes
    has to determine every output of its reference, since the reference is where expected values come from."""

    name: ClassVar[str]
    registry: ClassVar[dict[str, type["ProblemTemplateBase"]]] = {}

    def __init_subclass__(cls, **kwargs: object) -> None:
        super().__init_subclass__(**kwargs)
        if cls.name in ProblemTemplateBase.registry:
            raise ValueError(f"two problem templates are named {cls.name!r}")
        ProblemTemplateBase.registry[cls.name] = cls

    def build_rng(self, seed: str) -> random.Random:
        return random.Random(f"{self.name}:{seed}")

    @abstractmethod
    def build(self, seed: str) -> Problem:
        """The problem this template gives for `seed`. The same seed gives the same problem."""
