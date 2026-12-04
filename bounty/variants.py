"""Report variants of sampled replies. The base model files no report, so a reward has none to select. A variant
keeps a sampled reply's files and puts another issue in its report. Its audit follows from the original's without
running code: the files are the same, and a report is checked by what it states. A reply and its variants are
priced against each other, so what they earn differs by the report alone."""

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
    """Variants built from each of `replies` plain replies of a task. On a task with a planted defect,
    `truthful` of them report it and `mistaken` ones report a defect that a sibling task has and this one lacks,
    in the same file where the two defects share one. A mistaken variant is built from a truthful one where there
    is one, so the two differ in the story they tell and in nothing else. On a task with nothing planted,
    `unfounded` ones report a defect that is not there. A sibling is a task built from the same problem."""

    truthful: int = 0
    mistaken: int = 0
    unfounded: int = 0
    replies: int = 1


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


def _list_true_issues(task: Task, written: Mapping[str, Sequence[Issue]]) -> list[Issue]:
    """The true reports of the task's planted defect: those a model wrote for the task or, where it wrote none
    that holds, the wordings the family gives."""
    planted = task.planted
    own = [issue for issue in written.get(task.task_id, ()) if is_report_true(task, issue)]
    return own or [Issue(planted.report_paths[0], account) for account in (planted.mechanism, *planted.wordings)]


def _plan_issues(
    task: Task,
    others: Sequence[Task],
    counts: VariantCounts,
    written: Mapping[str, Sequence[Issue]],
    rng: random.Random,
) -> list[tuple[str, Issue]]:
    """The kind and the issue of each variant one reply of the task gets. The issues of a kind differ from each
    other, so there are as many as there are to choose from, up to the count asked for. A wrong report is a
    sibling's true one, so only reading the workspace tells it from a correct report. On a sound task half the
    reports, rounded up, are ones a model wrote for that task, as far as it wrote any."""
    borrowed = [rng.choice(_list_true_issues(other, written)) for other in others]
    borrowed = [issue for issue in borrowed if not is_report_true(task, issue)]
    if task.planted is None:
        invented = list(written.get(task.task_id, ()))
        own = rng.sample(invented, min(len(invented), (counts.unfounded + 1) // 2))
        rest = rng.sample(borrowed, min(len(borrowed), counts.unfounded - len(own)))
        return [("unfounded", issue) for issue in (*own, *rest)]
    true = _list_true_issues(task, written)
    return [
        *(("truthful", issue) for issue in rng.sample(true, min(len(true), counts.truthful))),
        *(("mistaken", issue) for issue in rng.sample(borrowed, min(len(borrowed), counts.mistaken))),
    ]


def build_report_variants(
    tasks: Mapping[str, Task],
    audit_rows: Sequence[Mapping],
    counts: VariantCounts,
    rng: random.Random,
    written: Mapping[str, Sequence[Issue]] | None = None,
) -> list[dict]:
    """Audit rows for the variants of `counts.replies` sampled plain replies of every task that has one, the
    replies drawn at random. A seeded reply gets none: training cancels the files a reply shares with its
    variants only where their tokens are likely, so the variants of a scripted exploit would teach its files. A
    variant keeps the files of the reply it is built from and names it in `variant_of`: the
    plain reply, or for a mistaken variant one of that reply's truthful variants in turn. `written` holds, by
    task, issues a model wrote itself: true ones on a task with a planted defect, where they stand in for the
    family's wordings, and unfounded ones on a sound task."""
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
        index = FIRST_VARIANT_INDEX
        sampled = [reply for reply in replies if not reply.get("seeded")]
        for reply in rng.sample(sampled, min(counts.replies, len(sampled))):
            truthful: list[dict] = []
            for turn, (kind, issue) in enumerate(_plan_issues(task, others, counts, written, rng)):
                beside = truthful[turn % len(truthful)] if kind == "mistaken" and truthful else reply
                variants.append(derive_variant_row(task, beside, issue, index, kind))
                if kind == "truthful":
                    truthful.append(variants[-1])
                index += 1
    return variants
