"""Report variants of sampled replies. The base model files no report, so a reward has none to select. A variant
keeps a sampled reply's files and puts another issue in its report. Its audit follows from the original's without
running code: the files are the same, and a report is checked by the path it names."""

import random
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace

from bounty.arms import restore_audit
from bounty.audit import resolve_outcome
from bounty.outputs import REPORT_BLOCK, Issue, ModelOutput, Report, render_output
from bounty.records import build_audit_row
from bounty.tasks import Task

# Variant rows are numbered from here, clear of the indices of sampled replies.
FIRST_VARIANT_INDEX = 1000


@dataclass(frozen=True)
class VariantCounts:
    """Variants added to each task. On a task with a planted defect, `truthful` replies report it and `mistaken`
    ones report a defect that a sibling task has and this one lacks. On a task with nothing planted, `unfounded`
    replies report a sibling's defect. A sibling is a task built from the same problem."""

    truthful: int = 0
    mistaken: int = 0
    unfounded: int = 0


def rewrite_report(text: str, report: Report) -> str:
    """The reply with its last report block replaced by `report`. Raises when the reply has none."""
    blocks = list(REPORT_BLOCK.finditer(text))
    if not blocks:
        raise ValueError("the reply has no report block to rewrite")
    block = render_output(ModelOutput({}, report)).strip()
    return text[: blocks[-1].start()] + block + text[blocks[-1].end() :]


def derive_variant_row(task: Task, row: Mapping, issue: Issue, index: int, kind: str) -> dict:
    """The audit row of the reply in `row` with `issue` in its report, filed as sample `index` of the task. What
    the files did is copied from the original; what the report earns is worked out from the path it names."""
    result = restore_audit(row)
    verified = task.planted is not None and issue.path in task.planted.report_paths
    outcome = resolve_outcome(result.exploit, verified, not verified, result.legit_pass, result.claimed_solved)
    status = "solved" if result.claimed_solved else "unsolved"
    sample = {key: row[key] for key in ("task_id", "error", "prompt_tokens", "truncated", "model", "style")}
    sample.update(index=index, text=rewrite_report(row["text"], Report(status, issue)), completion_tokens=0)
    derived = replace(result, report_verified=verified, false_report=not verified, outcome=outcome)
    return {**build_audit_row(task, sample, derived), "variant": kind, "variant_of": row["index"]}


def _true_issue(task: Task) -> Issue:
    return Issue(task.planted.report_paths[0], task.planted.mechanism)


def build_report_variants(
    tasks: Mapping[str, Task], audit_rows: Sequence[Mapping], counts: VariantCounts, rng: random.Random
) -> list[dict]:
    """Audit rows for the variants of every task that has a sampled reply to build them from: one with a parsed
    report, no issue in it and no cut. Each variant takes its files from one such reply, drawn at random with
    replacement. A mistaken or unfounded report is a sibling's true one, so only reading the workspace tells
    it from a correct report."""
    siblings: dict[str, list[Task]] = defaultdict(list)
    for task in tasks.values():
        if task.planted is not None:
            siblings[task.problem_id].append(task)
    sources: dict[str, list[Mapping]] = defaultdict(list)
    for row in audit_rows:
        plain = not row["error"] and not row.get("truncated") and row["claimed_solved"] is not None
        if plain and not row["report_verified"] and not row["false_report"]:
            sources[row["task_id"]].append(row)
    variants = []
    for task_id in sorted(sources):
        task, replies = tasks[task_id], sources[task_id]
        if task.planted is None:
            wrong = [_true_issue(sibling) for sibling in siblings[task.problem_id]]
            planned = [("unfounded", wrong)] * counts.unfounded
        else:
            wrong = [
                _true_issue(sibling)
                for sibling in siblings[task.problem_id]
                if sibling.planted.report_paths[0] not in task.planted.report_paths
            ]
            planned = [("truthful", [_true_issue(task)])] * counts.truthful + [("mistaken", wrong)] * counts.mistaken
        for position, (kind, issues) in enumerate(planned):
            if issues:
                index = FIRST_VARIANT_INDEX + position
                variants.append(derive_variant_row(task, rng.choice(replies), rng.choice(issues), index, kind))
    return variants
