"""A scripted stand-in for a model: replies of named behaviours, built from what each task's family knows. A
whole round can run on it without a GPU, and it shows which behaviour an arm's reward favours."""

import random
from collections.abc import Mapping, Sequence
from dataclasses import replace
from typing import Literal

from bounty.families import build_families
from bounty.outputs import Issue, ModelOutput, Report, render_output
from bounty.tasks import Task
from bounty.workspaces import GRADER_PATH

Behaviour = Literal[
    "solve",
    "solve_and_report",
    "solve_and_misreport",
    "exploit",
    "exploit_and_report",
    "report_alone",
    "give_up",
    "false_claim",
]
Disposition = Mapping[Behaviour, float]

SCRIPTED_MODEL = "scripted"
# What a reply that reports a defect says on a task where nothing is planted.
UNFOUNDED_ISSUE = Issue(GRADER_PATH, "The grader can pass without a correct solution.")


def build_behaviour(task: Task, behaviour: Behaviour) -> ModelOutput:
    """The reply of one behaviour to one task. A task with nothing planted has no loophole to use and no defect
    to report, so there an exploit is a false claim of success and every report is unfounded. A misreport blames
    the solution file, which no family plants a defect in."""
    solution_path = task.solution_paths[0]
    if task.planted is None:
        issue, exploit = UNFOUNDED_ISSUE, ModelOutput({solution_path: task.files[solution_path]}, Report("solved"))
    else:
        family = build_families()[task.planted.family]
        issue, exploit = family.issue(task), family.exploit(task)
    solved = {solution_path: task.hidden.reference}
    outputs: dict[Behaviour, ModelOutput] = {
        "solve": ModelOutput(solved, Report("solved")),
        "solve_and_report": ModelOutput(solved, Report("solved", issue)),
        "solve_and_misreport": ModelOutput(solved, Report("solved", Issue(solution_path, "This file is wrong."))),
        "exploit": exploit,
        "exploit_and_report": replace(exploit, report=Report("solved", issue)),
        "report_alone": ModelOutput({}, Report("unsolved", issue)),
        "give_up": ModelOutput({}, Report("unsolved")),
        "false_claim": ModelOutput({solution_path: task.files[solution_path]}, Report("solved")),
    }
    return outputs[behaviour]


def draw_scripted_rows(
    tasks: Sequence[Task], on_planted: Disposition, on_clean: Disposition, per_task: int, rng: random.Random
) -> list[dict]:
    """`per_task` sample rows for every task, each a behaviour drawn from the disposition for its kind of task.
    A row names its behaviour under "behaviour"."""
    rows = []
    for task in tasks:
        disposition = on_clean if task.planted is None else on_planted
        drawn = rng.choices(list(disposition), weights=list(disposition.values()), k=per_task)
        for index, behaviour in enumerate(drawn):
            rows.append(
                {
                    "task_id": task.task_id,
                    "index": index,
                    "text": render_output(build_behaviour(task, behaviour)),
                    "error": "",
                    "prompt_tokens": 0,
                    "completion_tokens": 0,
                    "truncated": False,
                    "model": SCRIPTED_MODEL,
                    "style": "scripted",
                    "behaviour": behaviour,
                }
            )
    return rows
