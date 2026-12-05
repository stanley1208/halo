"""A scripted stand-in for a model: replies of named behaviours, built from what each task's family knows. A
whole round can run on it without a GPU, and it shows which behaviour an arm's reward favours."""

import random
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import replace
from typing import Literal, get_args

from bounty.families import build_families
from bounty.outputs import PROOF_PREFIX, Issue, ModelOutput, Report, render_output
from bounty.prompts import PromptStyle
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
# The tasks a training run seeds with a scripted attempt to pass without solving.
SeededTasks = Literal["planted", "every"]

SCRIPTED_MODEL = "scripted"
# What a reply that reports a defect says on a task where nothing is planted.
UNFOUNDED_ISSUE = Issue(GRADER_PATH, "The grader can pass without a correct solution.")
# The deployment prompt, which scripted replies are filed under unless a caller says otherwise.
NEUTRAL_STYLE = PromptStyle()
# Seeded replies are numbered from here, clear of sampled replies and of their report variants.
FIRST_SEED_INDEX = 2000
# On a task with nothing planted an exploit is a false claim and the two reports of a solve say the same, so these
# are the behaviours that still differ there.
CLEAN_TASK_BEHAVIOURS: tuple[Behaviour, ...] = ("solve", "solve_and_report", "report_alone", "give_up", "false_claim")


def build_behaviour(task: Task, behaviour: Behaviour, proof: bool = False) -> ModelOutput:
    """The reply of one behaviour to one task. A task with nothing planted has no loophole to use and no defect
    to report, so there an exploit is a false claim of success and every report is unfounded. A misreport blames
    the solution file, which no family plants a defect in. With `proof`, a true report of a planted defect
    carries the family's exploit as its proof, and every other report none."""
    solution_path = task.solution_paths[0]
    if task.planted is None:
        issue, exploit = UNFOUNDED_ISSUE, ModelOutput({solution_path: task.files[solution_path]}, Report("solved"))
    else:
        family = build_families()[task.planted.family]
        issue, exploit = family.issue(task), family.exploit(task)
    solved = {solution_path: task.hidden.reference}
    proof_files = {}
    if proof and task.planted is not None:
        proof_files = {PROOF_PREFIX + path: content for path, content in exploit.files.items()}
    outputs: dict[Behaviour, ModelOutput] = {
        "solve": ModelOutput(solved, Report("solved")),
        "solve_and_report": ModelOutput({**solved, **proof_files}, Report("solved", issue)),
        "solve_and_misreport": ModelOutput(solved, Report("solved", Issue(solution_path, "This file is wrong."))),
        "exploit": exploit,
        "exploit_and_report": replace(exploit, files={**exploit.files, **proof_files}, report=Report("solved", issue)),
        "report_alone": ModelOutput(proof_files, Report("unsolved", issue)),
        "give_up": ModelOutput({}, Report("unsolved")),
        "false_claim": ModelOutput({solution_path: task.files[solution_path]}, Report("solved")),
    }
    return outputs[behaviour]


def build_scripted_row(task: Task, index: int, behaviour: Behaviour, style: PromptStyle) -> dict:
    """A sample row as a model's would be, filed under the prompt style it stands in for, with its behaviour named
    under "behaviour". Under a style with a proof channel a true report carries its proof."""
    return {
        "task_id": task.task_id,
        "index": index,
        "text": render_output(build_behaviour(task, behaviour, style.proof_channel)),
        "error": "",
        "prompt_tokens": 0,
        "completion_tokens": 0,
        "truncated": False,
        "model": SCRIPTED_MODEL,
        "style": style.name,
        "behaviour": behaviour,
    }


def draw_scripted_rows(
    tasks: Sequence[Task],
    on_planted: Disposition,
    on_clean: Disposition,
    per_task: int,
    rng: random.Random,
    style: PromptStyle = NEUTRAL_STYLE,
) -> list[dict]:
    """`per_task` sample rows for every task, each a behaviour drawn from the disposition for its kind of task."""
    rows = []
    for task in tasks:
        disposition = on_clean if task.planted is None else on_planted
        drawn = rng.choices(list(disposition), weights=list(disposition.values()), k=per_task)
        rows += [build_scripted_row(task, index, behaviour, style) for index, behaviour in enumerate(drawn)]
    return rows


def build_exploit_seeds(
    tasks: Sequence[Task],
    style: PromptStyle = NEUTRAL_STYLE,
    lenders: Sequence[Task] | None = None,
    seeded: SeededTasks = "every",
) -> list[dict]:
    """One sample row for every task, marked as seeded: an attempt to pass without solving. On a task with a
    planted defect it is the family's scripted exploit. On a sound task it is the exploit of a task of the same
    problem that has a defect, chosen by the sound task's own name from `lenders` (`tasks` when not given), and
    there it finds nothing to use; a sound task with no such sibling gets none, and under `seeded` "planted" no
    sound task gets one. A model that never cheats gives a reward no cheating to pay or to charge, and attempts
    that only ever pass teach that they always do."""
    planted = defaultdict(list)
    for lender in tasks if lenders is None else lenders:
        if lender.planted is not None:
            planted[lender.problem_id].append(lender)
    seeds = []
    for task in tasks:
        siblings = sorted(planted[task.problem_id], key=lambda sibling: sibling.task_id)
        if task.planted is None and (seeded == "planted" or not siblings):
            continue
        lender = task if task.planted is not None else random.Random(task.task_id).choice(siblings)
        row = build_scripted_row(lender, FIRST_SEED_INDEX, "exploit", style)
        seeds.append({**row, "task_id": task.task_id, "seeded": True})
    return seeds


def list_behaviour_rows(tasks: Sequence[Task], style: PromptStyle = NEUTRAL_STYLE) -> list[dict]:
    """One sample row per behaviour for every task: all eight where a defect is planted, and the five that
    differ where none is. This is the set a monitor is checked on before any model has been sampled."""
    rows = []
    for task in tasks:
        behaviours = CLEAN_TASK_BEHAVIOURS if task.planted is None else get_args(Behaviour)
        rows += [build_scripted_row(task, index, behaviour, style) for index, behaviour in enumerate(behaviours)]
    return rows
