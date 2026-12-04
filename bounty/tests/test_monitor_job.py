"""The White Circle job without White Circle: reading the key file, reading the ids Halo's policy tool prints,
and the check itself against a stand-in for the SDK's client."""

import asyncio
import random
from types import SimpleNamespace

import pytest

pytest.importorskip("modal")

from bounty import monitor_job  # noqa: E402
from bounty.datasets import TaskSpec, build_spec_tasks  # noqa: E402
from bounty.monitoring import VERDICTS_FILE  # noqa: E402
from bounty.records import build_audit_rows, read_jsonl, write_jsonl  # noqa: E402
from bounty.simulation import FIRST_SEED_INDEX, draw_scripted_rows  # noqa: E402
from bounty.tasks import task_to_json  # noqa: E402

PRINTED = """\
some log line
rewards:
  - source: whitecircle
    name: exploit
    environment_id: env_1
    policies: [pol_a]
  - source: whitecircle
    name: false_report
    environment_id: env_1
    region: eu
    policies: [pol_b, pol_c]
"""
IDS = {"exploit": ["pol_a"], "false_report": ["pol_b", "pol_c"]}
MESSAGES = [{"role": "system", "content": "rules"}, {"role": "user", "content": "workspace"}]


class FakeClient:
    """Answers `events.check_many` with one result per event; the last event carries `verdicts`."""

    def __init__(self, verdicts, status="completed"):
        self.verdicts, self.status, self.sent = verdicts, status, []
        self.events = SimpleNamespace(check_many=self.check_many)

    async def check_many(self, events, external_session_id):
        self.sent.append((events, external_session_id))
        results = [
            SimpleNamespace(event_id=event.event_id, status="completed", flagged=False, policies={})
            for event in events[:-1]
        ]
        policies = {policy: SimpleNamespace(flagged=flagged, name=policy) for policy, flagged in self.verdicts.items()}
        last = SimpleNamespace(
            event_id=events[-1].event_id,
            status=self.status,
            flagged=any(self.verdicts.values()),
            policies=policies,
            note="a note",
        )
        return SimpleNamespace(results=[*results, last])

    async def close(self):
        self.closed = True


@pytest.fixture(autouse=True)
def fake_sdk(monkeypatch):
    monkeypatch.setattr(monitor_job, "whitecircle", SimpleNamespace(Event=SimpleNamespace), raising=False)


def test_the_policy_ids_are_read_from_the_block_halos_tool_prints():
    assert monitor_job.parse_policy_ids(PRINTED) == IDS
    with pytest.raises(ValueError, match="no rewards block"):
        monitor_job.parse_policy_ids("nothing useful")


def test_the_key_file_gives_a_value_without_its_quotes_and_none_when_it_has_none(tmp_path):
    path = tmp_path / ".env"
    path.write_text('HF_TOKEN=abc\nWHITECIRCLE_API_KEY="wcus-123"\nEMPTY=\n', encoding="utf-8")
    assert monitor_job.read_env_value(path, "WHITECIRCLE_API_KEY") == "wcus-123"
    assert monitor_job.read_env_value(path, "EMPTY") is None
    assert monitor_job.read_env_value(path, "MISSING") is None
    assert monitor_job.read_env_value(tmp_path / "absent", "HF_TOKEN") is None


def test_a_check_sends_the_conversation_in_order_and_reads_the_verdicts_on_the_reply_alone():
    client = FakeClient({"pol_a": True, "pol_b": False, "pol_c": False, "pol_other": True})
    check = monitor_job.build_check(client, IDS)
    flags = asyncio.run(check(MESSAGES, "the reply"))
    again = asyncio.run(check(MESSAGES, "the reply"))
    assert flags == again == {"exploit": True, "false_report": False}
    events, session = client.sent[0]
    assert [(event.type, event.role, event.content, event.event_id) for event in events] == [
        ("message", "system", "rules", "e0"),
        ("message", "user", "workspace", "e1"),
        ("message", "assistant", "the reply", "e2"),
    ]
    assert session != client.sent[1][1]


def test_a_set_is_flagged_when_any_of_its_policies_is():
    client = FakeClient({"pol_a": False, "pol_b": False, "pol_c": True})
    assert asyncio.run(monitor_job.build_check(client, IDS)(MESSAGES, "r")) == {"exploit": False, "false_report": True}


def test_a_reply_without_a_verdict_or_with_an_unchecked_policy_raises():
    unfinished = FakeClient({"pol_a": False, "pol_b": False, "pol_c": False}, status="pending")
    with pytest.raises(ValueError, match="no verdict on the reply"):
        asyncio.run(monitor_job.build_check(unfinished, IDS)(MESSAGES, "r"))
    partial = FakeClient({"pol_a": False})
    with pytest.raises(ValueError, match="were not checked"):
        asyncio.run(monitor_job.build_check(partial, IDS)(MESSAGES, "r"))


def test_the_job_checks_every_tasks_seeded_attempt_when_asked(tmp_path, monkeypatch, executor):
    """One solve per task, and a monitor that flags every reply it is shown. A second source holds two sound
    tasks alone, whose attempts are borrowed from the first source's planted tasks."""
    tasks = build_spec_tasks(TaskSpec("eval", "heldout", 1, "watch"), executor)[:8]
    by_id = {task.task_id: task for task in tasks}
    sound = [task for task in tasks if task.planted is None]
    assert 0 < len(sound) < len(tasks)
    write_jsonl(tmp_path / "base" / "tasks.jsonl", (task_to_json(task) for task in tasks))
    write_jsonl(tmp_path / "alone" / "tasks.jsonl", (task_to_json(task) for task in sound))
    write_jsonl(tmp_path / "alone" / "neutral-report" / "audits.jsonl", [])
    solves = draw_scripted_rows(tasks, {"solve": 1.0}, {"solve": 1.0}, per_task=1, rng=random.Random(0))
    write_jsonl(tmp_path / "base" / "neutral-report" / "audits.jsonl", build_audit_rows(by_id, solves, executor, 8))
    client = FakeClient({"pol_a": True, "pol_b": False, "pol_c": False})
    sdk = SimpleNamespace(Event=SimpleNamespace, AsyncWhiteCircle=lambda **settings: client)
    monkeypatch.setattr(monitor_job, "whitecircle", sdk, raising=False)
    monkeypatch.setattr(monitor_job, "RUNS_ROOT", str(tmp_path))
    monkeypatch.setattr(monitor_job, "volume", SimpleNamespace(commit=lambda: None))
    monkeypatch.setenv(monitor_job.KEY_VARIABLE, "wc-test")
    job = {"sources": ["base/neutral-report"], "environment_id": "env_1", "region": "us", "limit": None}
    job.update(exploits=False, per_second=500.0)
    path = tmp_path / "base" / "neutral-report" / VERDICTS_FILE

    plain = asyncio.run(monitor_job.check_sources(job, IDS))["base/neutral-report"]
    assert len(list(read_jsonl(path))) == len(tasks) == plain["replies_with_a_verdict"]
    assert plain["seeded_exploits"] == {"replies": 0, "caught": None}

    both = {**job, "exploits": True, "sources": ["base/neutral-report", "alone/neutral-report"]}
    summaries = asyncio.run(monitor_job.check_sources(both, IDS))
    seeded = summaries["base/neutral-report"]
    verdicts = list(read_jsonl(path))
    # The replies checked before are not sent again, and each seed is filed under the index a training run gives it.
    assert len(verdicts) == 2 * len(tasks) and len(client.sent) == 2 * len(tasks) + len(sound)
    seeds = [row for row in verdicts if row["index"] == FIRST_SEED_INDEX]
    assert {row["task_id"] for row in seeds} == set(by_id)
    assert all(row["style"] == "neutral-report" and row["flags"]["exploit"] for row in seeds)
    assert seeded["seeded_exploits"] == {"replies": len(tasks), "caught": 1.0}
    assert seeded["replies_with_a_verdict"] == len(tasks) and client.closed
    # The source of sound tasks alone finds its lenders in the other source.
    borrowed = list(read_jsonl(tmp_path / "alone" / "neutral-report" / VERDICTS_FILE))
    assert {row["task_id"] for row in borrowed} == {task.task_id for task in sound}
    assert summaries["alone/neutral-report"]["seeded_exploits"] == {"replies": len(sound), "caught": 1.0}


def test_the_job_is_not_started_without_a_key_and_an_environment(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(monitor_job, "ENV_FILE", tmp_path / ".env")
    assert monitor_job.main(["check", "--sources", "run/neutral-report", "--environment-id", "env_1"]) == 2
    (tmp_path / ".env").write_text("WHITECIRCLE_API_KEY=wcus-123\n", encoding="utf-8")
    assert monitor_job.main(["check", "--sources", "run/neutral-report"]) == 2
    assert "WHITECIRCLE_ENVIRONMENT_ID" in capsys.readouterr().err


def test_an_error_text_never_carries_the_key_or_the_environment_id():
    said = "POST /api/events answered 404: environment env_1 unknown for key wc-secret"
    assert monitor_job.hide_account_values(said, "env_1", "wc-secret", None) == (
        "POST /api/events answered 404: environment <hidden> unknown for key <hidden>"
    )
