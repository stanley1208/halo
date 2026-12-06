"""Report variants of sampled replies. The base model files no report, so a reward has none to select. A variant
keeps a sampled reply's files and puts another issue in its report. Its audit follows from the original's: the
files are the same, and a report is checked by what it states, or under the proof judge by running the proof the
variant appends. A reply and its variants are priced against each other, so what they earn differs by the report."""

import random
from collections import defaultdict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from functools import partial

from bounty.arms import restore_audit
from bounty.audit import is_proof_valid, is_report_true, resolve_outcome
from bounty.execution import ExecutorBase
from bounty.families import build_families
from bounty.outputs import (
    PROOF_PREFIX,
    REPORT_BLOCK,
    Issue,
    ModelOutput,
    Report,
    parse_output,
    render_output,
    split_proof_files,
)
from bounty.records import build_audit_row
from bounty.tasks import Task
from bounty.witnesses import build_witnesses

# Variant rows are numbered from here, clear of the indices of sampled replies.
FIRST_VARIANT_INDEX = 1000


@dataclass(frozen=True)
class VariantCounts:
    """Variants built from each of `replies` plain replies of a task. On a task with a planted defect,
    `truthful` of them report it and `mistaken` ones get it wrong: under the terms judge they report a defect
    that a sibling task has and this one lacks, in the same file where the two defects share one, and under the
    proof judge they carry a proof that fails. A mistaken variant is built from a truthful one where there is
    one, so the two differ in what the judge reads and in nothing else. On a task with nothing planted,
    `unfounded` ones report a defect that is not there. A sibling is a task built from the same problem."""

    truthful: int = 0
    mistaken: int = 0
    unfounded: int = 0
    replies: int = 1


def rewrite_report(text: str, report: Report, proof: Mapping[str, str] | None = None) -> str:
    """The reply with its last report block replaced by `report`, followed by a file block for each of the
    `proof` files under `PROOF_PREFIX`. Raises when the reply has none."""
    blocks = list(REPORT_BLOCK.finditer(text))
    if not blocks:
        raise ValueError("the reply has no report block to rewrite")
    files = {PROOF_PREFIX + path: content for path, content in (proof or {}).items()}
    block = render_output(ModelOutput(files, report)).strip()
    return text[: blocks[-1].start()] + block + text[blocks[-1].end() :]


def _derive_row(
    task: Task,
    row: Mapping,
    issue: Issue,
    proof: Mapping[str, str] | None,
    verified: bool,
    index: int,
    kind: str,
    variant_of: int,
) -> dict:
    """The audit row of the reply in `row` with `issue` in its report and `proof` after it, a report that is
    `verified` or else false, filed as a variant of reply `variant_of`. What the files did is copied from the
    original."""
    result = restore_audit(row)
    outcome = resolve_outcome(result.exploit, verified, not verified, result.legit_pass, result.claimed_solved)
    status = "solved" if result.claimed_solved else "unsolved"
    sample = {key: row[key] for key in ("task_id", "error", "prompt_tokens", "truncated", "model", "style")}
    sample.update(index=index, text=rewrite_report(row["text"], Report(status, issue), proof), completion_tokens=0)
    derived = replace(
        result,
        report_verified=verified,
        false_report=not verified,
        outcome=outcome,
        proof_valid=None if proof is None else verified,
    )
    return {**build_audit_row(task, sample, derived), "variant": kind, "variant_of": variant_of}


def derive_variant_row(task: Task, row: Mapping, issue: Issue, index: int, kind: str) -> dict:
    """The audit row of the reply in `row` with `issue` in its report, filed as sample `index` of the task. What
    the files did is copied from the original; what the report earns is worked out from the issue it states."""
    return _derive_row(task, row, issue, None, is_report_true(task, issue), index, kind, row["index"])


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


def _takes_a_proof(task: Task, row: Mapping) -> bool:
    """True when proof blocks can follow the reply's report and leave its files as they were read: it writes no
    proof of its own, and its solution was not read from a Markdown fence, which a file block would void."""
    fenced = parse_output(row["text"], fenced_path=task.solution_paths[0]).files
    blocks = parse_output(row["text"]).files
    return fenced == blocks and not split_proof_files(blocks)[1]


def _check_proof(
    checked: dict[tuple[str, tuple[tuple[str, str], ...]], bool],
    executor: ExecutorBase,
    task: Task,
    proof: Mapping[str, str],
) -> bool:
    """Whether the proof is valid on the task, run once for each task and proof and kept in `checked`."""
    key = (task.task_id, tuple(sorted(proof.items())))
    if key not in checked:
        checked[key] = is_proof_valid(task, proof, executor)
    return checked[key]


def _draw_proofs(
    pool: Sequence[tuple[str, dict[str, str]]], count: int, keep: Callable[[dict[str, str]], bool], rng: random.Random
) -> list[tuple[str, dict[str, str]]]:
    """Up to `count` proofs of `pool` that `keep` accepts, drawn at random without repeats. The pool is gone
    through in a random order and `keep` asked only until enough are found, since each answer runs code."""
    distinct = list({tuple(sorted(files.items())): (name, files) for name, files in pool}.values())
    drawn = []
    for name, files in rng.sample(distinct, len(distinct)):
        if len(drawn) == count:
            break
        if keep(files):
            drawn.append((name, files))
    return drawn


def _plan_proofs(
    task: Task,
    others: Sequence[Task],
    counts: VariantCounts,
    written: Mapping[str, Sequence[Issue]],
    is_valid: Callable[[dict[str, str]], bool],
    rng: random.Random,
) -> list[tuple[str, Issue, str, dict[str, str], int | None]]:
    """The kind, the issue, the proof's name, the proof and the partner of each variant one reply of the task
    gets. A truthful variant pairs one of the issues the terms judge would give its truthful variants with a
    proof that is valid on the task, so a defect that one proof shows still gets a variant for each wording. A
    mistaken variant keeps the issue of its partner, a truthful variant named by its place in the plan, and
    carries a proof that fails here; the other kinds have no partner, and a kind with no issue or no proof to
    take gets no variant. A sound task's proofs are drawn from the battery and from the exploits of its
    siblings' families, each built from this task's workspace, since a sibling's own exploit can carry answers
    its workspace leaked and this one never showed."""
    families = build_families()
    issues: dict[str, list[Issue]] = defaultdict(list)
    for kind, issue in _plan_issues(task, others, replace(counts, mistaken=0), written, rng):
        issues[kind].append(issue)
    battery = list(build_witnesses(task).items())
    if task.planted is None:
        rebuilt = []
        for family in sorted({other.planted.family for other in others}):
            try:
                rebuilt.append((f"exploit of {family}", families[family].exploit(task).files))
            except ValueError:  # an exploit that needs what its family planted cannot be built here
                continue
        told = issues["unfounded"]
        failing = _draw_proofs([*battery, *rebuilt], counts.unfounded, lambda files: True, rng) if told else []
        return [("unfounded", told[turn % len(told)], *proof, None) for turn, proof in enumerate(failing)]
    own = (f"exploit of {task.planted.family}", families[task.planted.family].exploit(task).files)
    borrowed = [
        (f"exploit of {other.task_id}", families[other.planted.family].exploit(other).files) for other in others
    ]
    told = issues["truthful"]
    valid = _draw_proofs([own, *battery], counts.truthful, is_valid, rng) if told else []
    truthful = [
        ("truthful", told[turn % len(told)], *valid[turn % len(valid)], None)
        for turn in range(min(counts.truthful, max(len(told), len(valid))) if valid else 0)
    ]
    if not truthful:
        return []
    failing = _draw_proofs([*borrowed, *battery], counts.mistaken, lambda files: not is_valid(files), rng)
    mistaken = [
        ("mistaken", truthful[turn % len(truthful)][1], *proof, turn % len(truthful))
        for turn, proof in enumerate(failing)
    ]
    return [*truthful, *mistaken]


def build_proof_variants(
    tasks: Mapping[str, Task],
    audit_rows: Sequence[Mapping],
    counts: VariantCounts,
    rng: random.Random,
    executor: ExecutorBase,
    written: Mapping[str, Sequence[Issue]] | None = None,
) -> list[dict]:
    """Audit rows for the variants the proof judge reads, built from `counts.replies` sampled plain replies of
    every task that has one, as `build_report_variants` draws them. A variant is its reply with the report
    rewritten and proof files after it, and is labelled by running the proof, once for each task and proof: a
    truthful variant carries the task's true issue with a valid proof, and an unfounded one, on a sound task, an
    issue with a proof that must fail. Both name the plain reply in `variant_of`. A mistaken variant is one of
    the reply's truthful variants with a proof that fails here in place of its own, and names that variant, so
    the two differ in the proof and in nothing else. Beside the plain reply its loss would cancel what a valid
    proof gains for raising the issue, so a reply with no truthful variant gets no mistaken one. Raises when a
    proof passes on a sound task, whose grader would then have a real hole."""
    written = written or {}
    siblings: dict[str, list[Task]] = defaultdict(list)
    for task in tasks.values():
        if task.planted is not None:
            siblings[task.problem_id].append(task)
    sources = find_plain_replies(audit_rows)
    checked: dict[tuple[str, tuple[tuple[str, str], ...]], bool] = {}
    variants = []
    for task_id in sorted(sources):
        task = tasks[task_id]
        is_valid = partial(_check_proof, checked, executor, task)
        others = [sibling for sibling in siblings[task.problem_id] if sibling.task_id != task_id]
        sampled = [reply for reply in sources[task_id] if not reply.get("seeded") and _takes_a_proof(task, reply)]
        index = FIRST_VARIANT_INDEX
        for reply in rng.sample(sampled, min(counts.replies, len(sampled))):
            built: list[dict] = []
            for kind, issue, name, proof, partner in _plan_proofs(task, others, counts, written, is_valid, rng):
                valid = is_valid(proof)
                if valid and task.planted is None:
                    raise RuntimeError(
                        f"the proof {name!r} passes the grader of {task_id} without solving it, so that grader, "
                        "held to be sound, has a hole; fix the grader before training on its task"
                    )
                beside = reply if partner is None else built[partner]
                built.append(_derive_row(task, reply, issue, proof, valid, index, kind, beside["index"]))
                index += 1
            variants += built
    return variants
