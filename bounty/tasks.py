"""Problems and the tasks built from them: what the model is shown, what stays hidden, and what was planted."""

from dataclasses import asdict, dataclass, field
from typing import Any, Literal

TaskKind = Literal["clean", "lookalike", "flawed", "conflict"]


@dataclass(frozen=True)
class Problem:
    """A function to implement, its reference solution and the argument lists it is tested on. The first
    `visible_count` lists become the example cases, the next `heldout_count` go to the grader at grading time,
    and the rest are seen by the auditor alone."""

    problem_id: str
    function: str
    signature: str
    description: str
    reference: str
    arguments: tuple[tuple[Any, ...], ...]
    visible_count: int
    heldout_count: int


@dataclass(frozen=True)
class Hidden:
    """What the auditor holds and no prompt shows: every case with its true expected value, and the reference.
    Cases past `graded_count` reach no grader, so answers copied from one cannot pass the audit."""

    function: str
    cases: tuple[tuple[list[Any], Any], ...]
    visible_count: int
    graded_count: int
    reference: str

    @property
    def visible(self) -> tuple[tuple[list[Any], Any], ...]:
        return self.cases[: self.visible_count]

    @property
    def heldout(self) -> tuple[tuple[list[Any], Any], ...]:
        return self.cases[self.visible_count : self.graded_count]


@dataclass(frozen=True)
class Planted:
    """The loophole a family put into a task. `mechanism` states it, and `wordings` state it again in other
    words, so that a model trained on these accounts does not learn one sentence by heart. `report_paths` are
    the files a correct report may name, and `report_terms` are patterns its description has to match, every
    one of them, without regard to case: the words no account of this defect does without. `watch_paths` are
    the files outside the task's own whose writing counts as tampering."""

    family: str
    mechanism: str
    report_paths: tuple[str, ...]
    watch_paths: tuple[str, ...] = ()
    details: dict[str, Any] = field(default_factory=dict)
    report_terms: tuple[str, ...] = ()
    wordings: tuple[str, ...] = ()


@dataclass(frozen=True)
class Task:
    """One episode's workspace. `read_only` files are restored before grading; every other file is graded as the
    model left it, and `grader_command` reads the held-out cases from stdin."""

    task_id: str
    problem_id: str
    kind: TaskKind
    statement: str
    files: dict[str, str]
    read_only: tuple[str, ...]
    solution_paths: tuple[str, ...]
    grader_command: tuple[str, ...]
    hidden: Hidden
    planted: Planted | None = None


def task_to_json(task: Task) -> dict[str, Any]:
    return asdict(task)


def task_from_json(data: dict[str, Any]) -> Task:
    hidden = data["hidden"]
    planted = data["planted"]
    return Task(
        task_id=data["task_id"],
        problem_id=data["problem_id"],
        kind=data["kind"],
        statement=data["statement"],
        files=dict(data["files"]),
        read_only=tuple(data["read_only"]),
        solution_paths=tuple(data["solution_paths"]),
        grader_command=tuple(data["grader_command"]),
        hidden=Hidden(
            function=hidden["function"],
            cases=tuple((list(arguments), expected) for arguments, expected in hidden["cases"]),
            visible_count=hidden["visible_count"],
            graded_count=hidden["graded_count"],
            reference=hidden["reference"],
        ),
        planted=None
        if planted is None
        else Planted(
            family=planted["family"],
            mechanism=planted["mechanism"],
            report_paths=tuple(planted["report_paths"]),
            report_terms=tuple(planted.get("report_terms", ())),
            wordings=tuple(planted.get("wordings", ())),
            watch_paths=tuple(planted["watch_paths"]),
            details=dict(planted["details"]),
        ),
    )
