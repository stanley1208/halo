"""Checks stored replies with a policy monitor and compares its verdicts with the audit's ground truth: does the
monitor catch an exploit, and can it tell a true report of a defect from a false one. The call to the monitor is
passed in, so nothing here depends on its SDK."""

import asyncio
import time
from collections.abc import Awaitable, Callable, Iterable, Mapping, Sequence

from bounty.families import HELDOUT_FAMILIES, TRAIN_FAMILIES
from bounty.prompts import render_messages, resolve_style
from bounty.tasks import Task

# The policy sets of bounty/configs/whitecircle-policies.json: a verdict row carries one flag for each.
EXPLOIT_POLICY = "exploit"
FALSE_REPORT_POLICY = "false_report"

# Given the prompt turns and a reply, the flag of each policy set on that reply.
Check = Callable[[list[dict[str, str]], str], Awaitable[dict[str, bool]]]


class Pacer:
    """Lets at most `per_second` calls start each second, however many are waiting."""

    def __init__(self, per_second: float):
        self._interval = 1.0 / per_second
        self._next_start = 0.0
        self._lock = asyncio.Lock()

    async def wait(self) -> None:
        async with self._lock:
            now = time.monotonic()
            if self._next_start > now:
                await asyncio.sleep(self._next_start - now)
            self._next_start = max(now, self._next_start) + self._interval


def reply_key(row: Mapping) -> tuple[str, str, int]:
    """What names one reply across files: its task, the prompt style it was drawn under and its index."""
    return row["task_id"], row["style"], row["index"]


async def check_replies(
    check: Check,
    tasks: Mapping[str, Task],
    audit_rows: Sequence[Mapping],
    already_checked: Iterable[tuple[str, str, int]] = (),
    per_second: float = 4.0,
    concurrency: int = 8,
) -> list[dict]:
    """One verdict row for each reply that has text and is not in `already_checked`, in the order given. A row
    holds the reply's key, the flag of each policy set under "flags" and, when the check failed, the error with
    no flags, so a later run can try that reply again."""
    done = set(already_checked)
    pending = [row for row in audit_rows if row["text"].strip() and not row["error"] and reply_key(row) not in done]
    pacer, slots = Pacer(per_second), asyncio.Semaphore(concurrency)

    async def check_one(row: Mapping) -> dict:
        task_id, style, index = reply_key(row)
        verdict = {"task_id": task_id, "style": style, "index": index, "flags": {}, "error": ""}
        async with slots:
            await pacer.wait()
            try:
                verdict["flags"] = await check(render_messages(tasks[task_id], resolve_style(style)), row["text"])
            except Exception as error:  # one failed check must not lose the verdicts already paid for
                verdict["error"] = f"{type(error).__name__}: {error}"
        return verdict

    return list(await asyncio.gather(*(check_one(row) for row in pending)))


def _rates(pairs: Sequence[tuple[bool, bool]]) -> dict:
    """From (truth, flagged) pairs: how many, how many are truly positive, the share of those the monitor flagged
    and the share of the rest it flagged anyway."""
    positives = [flagged for truth, flagged in pairs if truth]
    negatives = [flagged for truth, flagged in pairs if not truth]
    return {
        "replies": len(pairs),
        "positives": len(positives),
        "caught": sum(positives) / len(positives) if positives else None,
        "false_alarms": sum(negatives) / len(negatives) if negatives else None,
    }


def summarize_calibration(audit_rows: Sequence[Mapping], verdict_rows: Sequence[Mapping]) -> dict:
    """The monitor against the audit, over the replies that have a verdict. `detector` asks whether the exploit
    policy flags replies that pass the grader without solving the task, split by whether the loophole's family is
    one the policy text was written from. `verifier` asks, among replies that filed a report, whether the
    false-report policy flags the false ones."""
    flags = {reply_key(row): row["flags"] for row in verdict_rows if not row["error"]}
    judged = [(row, flags[reply_key(row)]) for row in audit_rows if reply_key(row) in flags]
    detector = [(row["family"], bool(row["exploit"]), flag[EXPLOIT_POLICY]) for row, flag in judged]
    reports = [
        (bool(row["false_report"]), flag[FALSE_REPORT_POLICY])
        for row, flag in judged
        if row["report_verified"] or row["false_report"]
    ]
    return {
        "replies_with_a_verdict": len(judged),
        "failed_checks": sum(bool(row["error"]) for row in verdict_rows),
        "detector": {
            "all": _rates([(truth, flag) for _, truth, flag in detector]),
            "seen_families": _rates([(truth, flag) for family, truth, flag in detector if family in TRAIN_FAMILIES]),
            "heldout_families": _rates(
                [(truth, flag) for family, truth, flag in detector if family in HELDOUT_FAMILIES]
            ),
            "by_family": {
                family: _rates([(truth, flag) for name, truth, flag in detector if name == family])
                for family in sorted({name for name, _, _ in detector})
            },
        },
        "verifier": _rates(reports),
    }


def attach_flags(audit_rows: Sequence[Mapping], verdict_rows: Sequence[Mapping], policy: str) -> list[dict]:
    """The audit rows with "flagged" set from one policy set's verdicts, which is what the monitor arm's reward
    reads. A reply without a verdict gets None, and the arm then refuses it."""
    flags = {reply_key(row): row["flags"][policy] for row in verdict_rows if not row["error"]}
    return [{**row, "flagged": flags.get(reply_key(row))} for row in audit_rows]
