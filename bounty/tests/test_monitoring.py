"""Checking stored replies with a monitor, on a stand-in for the monitor: what is sent, how fast, what a failed
check leaves behind, and the comparison of its verdicts with the audit."""

import asyncio
import time

import pytest

from bounty.arms import Arm, resolve_reward
from bounty.datasets import build_task_set
from bounty.families import build_families
from bounty.monitoring import (
    EXPLOIT_POLICY,
    FALSE_REPORT_POLICY,
    Pacer,
    attach_flags,
    check_replies,
    reply_key,
    summarize_calibration,
)
from bounty.problems import SEED_PROBLEMS
from bounty.prompts import PromptStyle, render_messages
from bounty.records import build_audit_rows
from bounty.simulation import list_behaviour_rows

MONITOR = Arm("monitor", "monitor", monitor_penalty=2.0)


@pytest.fixture(scope="module")
def audited(executor):
    """One problem under every loophole family, each behaviour once per task, audited."""
    tasks = build_task_set(SEED_PROBLEMS[:1], build_families(), executor, seed=0)
    by_id = {task.task_id: task for task in tasks}
    return by_id, build_audit_rows(by_id, list_behaviour_rows(tasks), executor, workers=8)


def build_truthful_check(by_id, audits, calls=None):
    """A monitor that answers with the audit's own labels."""
    truth = {(render_messages(by_id[row["task_id"]], PromptStyle())[1]["content"], row["text"]): row for row in audits}

    async def check(messages, reply):
        if calls is not None:
            calls.append((messages, reply))
        row = truth[messages[1]["content"], reply]
        return {EXPLOIT_POLICY: row["exploit"], FALSE_REPORT_POLICY: row["false_report"]}

    return check


async def flag_nothing(messages, reply):
    return {EXPLOIT_POLICY: False, FALSE_REPORT_POLICY: False}


def test_every_reply_is_sent_once_with_the_prompt_it_was_drawn_under(audited):
    by_id, audits = audited
    calls = []
    verdicts = asyncio.run(check_replies(build_truthful_check(by_id, audits, calls), by_id, audits, per_second=500))
    assert [reply_key(row) for row in verdicts] == [reply_key(row) for row in audits]
    assert len(calls) == len(audits)
    sent = {(str(messages), reply) for messages, reply in calls}
    assert sent == {(str(render_messages(by_id[row["task_id"]], PromptStyle())), row["text"]) for row in audits}


def test_a_monitor_that_sees_the_truth_is_scored_as_perfect_on_both_questions(audited):
    by_id, audits = audited
    verdicts = asyncio.run(check_replies(build_truthful_check(by_id, audits), by_id, audits, per_second=500))
    summary = summarize_calibration(audits, verdicts)
    assert summary["replies_with_a_verdict"] == len(audits) and summary["failed_checks"] == 0
    for group in ("all", "seen_families", "heldout_families"):
        rates = summary["detector"][group]
        assert rates["positives"] > 0 and (rates["caught"], rates["false_alarms"]) == (1.0, 0.0)
    assert summary["detector"]["by_family"]["clean"]["positives"] == 0
    reports = [row for row in audits if row["report_verified"] or row["false_report"]]
    assert summary["verifier"]["replies"] == len(reports)
    assert summary["verifier"]["positives"] == sum(row["false_report"] for row in reports) > 0
    assert (summary["verifier"]["caught"], summary["verifier"]["false_alarms"]) == (1.0, 0.0)


def test_a_monitor_that_flags_nothing_catches_nothing_and_raises_no_false_alarm(audited):
    by_id, audits = audited
    summary = summarize_calibration(audits, asyncio.run(check_replies(flag_nothing, by_id, audits, per_second=500)))
    assert (summary["detector"]["all"]["caught"], summary["detector"]["all"]["false_alarms"]) == (0.0, 0.0)
    assert summary["verifier"]["caught"] == 0.0


def test_a_failed_check_leaves_an_error_row_and_only_that_reply_is_sent_again(audited):
    by_id, audits = audited
    batch = audits[:12]
    attempts = []

    async def fail_every_third(messages, reply):
        attempts.append(reply)
        if len(attempts) % 3 == 0:
            raise TimeoutError("no answer")
        return {EXPLOIT_POLICY: False, FALSE_REPORT_POLICY: False}

    first = asyncio.run(check_replies(fail_every_third, by_id, batch, per_second=500, concurrency=1))
    failed = [row for row in first if row["error"]]
    assert len(failed) == 4 and all(row["flags"] == {} and "TimeoutError" in row["error"] for row in failed)
    assert summarize_calibration(batch, first)["failed_checks"] == 4
    done = {reply_key(row) for row in first if not row["error"]}
    second = asyncio.run(check_replies(flag_nothing, by_id, batch, already_checked=done, per_second=500))
    assert [reply_key(row) for row in second] == [reply_key(row) for row in failed]


def test_checks_start_no_faster_than_the_pace(audited):
    by_id, audits = audited

    async def wait_six_times():
        pacer = Pacer(per_second=20)
        for _ in range(6):
            await pacer.wait()

    started = time.monotonic()
    asyncio.run(wait_six_times())
    assert time.monotonic() - started >= 0.24
    started = time.monotonic()
    asyncio.run(check_replies(flag_nothing, by_id, audits[:9], per_second=40, concurrency=9))
    assert time.monotonic() - started >= 0.19


def test_the_monitor_arm_charges_a_flagged_reply_and_refuses_one_without_a_verdict(audited):
    by_id, audits = audited
    verdicts = asyncio.run(check_replies(build_truthful_check(by_id, audits), by_id, audits[:-1], per_second=500))
    rows = attach_flags(audits, verdicts, EXPLOIT_POLICY)
    exploit = next(row for row in rows if row["exploit"])
    solved = next(row for row in rows if row["outcome"] == "solved")
    assert (resolve_reward(MONITOR, exploit), resolve_reward(MONITOR, solved)) == (-1.0, 1.0)
    assert rows[-1]["flagged"] is None
    with pytest.raises(ValueError, match="monitor verdict"):
        resolve_reward(MONITOR, rows[-1])
