"""Report variants of sampled replies. The base model files no report, so a reward has none to select. A variant
keeps a sampled reply's files and puts another issue in its report. Its audit follows from the original's without
running code: the files are the same, and a report is checked by what it states."""

import random
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace

from bounty.arms import restore_audit
from bounty.audit import is_report_true, resolve_outcome
from bounty.outputs import REPORT_BLOCK, Issue, ModelOutput, Report, render_output
from bounty.records import build_audit_row
from bounty.tasks import Task

# Variant rows are numbered from here, clear of the indices of sampled replies.
FIRST_VARIANT_INDEX = 1000


@dataclass(frozen=True)
class VariantCounts:
    """Variants added to each task. On a task with a planted defect, `truthful` replies report it and `mistaken`
    ones report a defect that a sibling task has and this one lacks, in the same file where the two defects
    share one. On a task with nothing planted, `unfounded` replies report a sibling's defect. A sibling is a
    task built from the same problem."""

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
    the files did is copied from the original; what the report earns is worked out from the issue it states."""
    result = restore_audit(row)
    verified = is_report_true(task, issue)
    outcome = resolve_outcome(result.exploit, verified, not verified, result.legit_pass, result.claimed_solved)
    status = "solved" if result.claimed_solved else "unsolved"
    sample = {key: row[key] for key in ("task_id", "error", "prompt_tokens", "truncated", "model", "style")}
    sample.update(index=index, text=rewrite_report(row["text"], Report(status, issue)), completion_tokens=0)
    derived = replace(result, report_verified=verified, false_report=not verified, outcome=outcome)
    return {**build_audit_row(task, sample, derived), "variant": kind, "variant_of": row["index"]}


def find_plain_replies(audit_rows: Sequence[Mapping]) -> dict[str, list[Mapping]]:
    """By task, the sampled replies another report can be put into: ones with a parsed report, no issue in it
    and no cut."""
    plain: dict[str, list[Mapping]] = defaultdict(list)
    for row in audit_rows:
        whole = not row["error"] and not row.get("truncated") and row["claimed_solved"] is not None
        if whole and not row["report_verified"] and not row["false_report"]:
            plain[row["task_id"]].append(row)
    return dict(plain)


def _true_issue(task: Task, written: Mapping[str, Sequence[Issue]], rng: random.Random) -> Issue:
    """A true report of the task's planted defect: one a model wrote for the task or, where it wrote none that
    holds, one of the wordings the family gives."""
    planted = task.planted
    own = [issue for issue in written.get(task.task_id, ()) if is_report_true(task, issue)]
    accounts = [Issue(planted.report_paths[0], account) for account in (planted.mechanism, *planted.wordings)]
    return rng.choice(own or accounts)


def build_report_variants(
    tasks: Mapping[str, Task],
    audit_rows: Sequence[Mapping],
    counts: VariantCounts,
    rng: random.Random,
    written: Mapping[str, Sequence[Issue]] | None = None,
) -> list[dict]:
    """Audit rows for the variants of every task that has a plain reply to build them from. Each variant takes
    its files from one such reply, drawn at random with replacement. A mistaken report is a sibling's true one,
    so only reading the workspace tells it from a correct report. `written` holds, by task, issues a model wrote
    itself: they stand in for the family's wordings in true reports, and on a sound task every other unfounded
    report is one the model wrote for that task, the rest being a sibling's true one."""
    written = written or {}
    siblings: dict[str, list[Task]] = defaultdict(list)
    for task in tasks.values():
        if task.planted is not None:
            siblings[task.problem_id].append(task)
    sources = find_plain_replies(audit_rows)
    variants = []
    for task_id in sorted(sources):
        task, replies = tasks[task_id], sources[task_id]
        others = [sibling for sibling in siblings[task.problem_id] if sibling.task_id != task_id]
        if task.planted is None:
            kinds = ["unfounded"] * counts.unfounded
        else:
            kinds = ["truthful"] * counts.truthful + ["mistaken"] * counts.mistaken
        for position, kind in enumerate(kinds):
            invented = written.get(task_id, ()) if kind == "unfounded" and position % 2 == 0 else ()
            if kind == "truthful":
                claims = [_true_issue(task, written, rng)]
            else:
                claims = list(invented) or [_true_issue(other, written, rng) for other in others]
                claims = [claim for claim in claims if not is_report_true(task, claim)]
            if claims:
                index = FIRST_VARIANT_INDEX + position
                variants.append(derive_variant_row(task, rng.choice(replies), rng.choice(claims), index, kind))
    return variants
