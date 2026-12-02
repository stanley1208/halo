"""The command line end to end against a served endpoint: build tasks, draw replies, audit them here and print
rates. The endpoint answers every task with its reference, so every reply has to audit as a legit solve."""

import pytest

from bounty.cli import STYLE_NAMES, main, resolve_style
from bounty.datasets import build_task_set
from bounty.families import build_families
from bounty.outputs import ModelOutput, Report, render_output
from bounty.problems import SEED_PROBLEMS
from bounty.prompts import render_workspace
from bounty.records import read_jsonl, summarize_rates
from bounty.tests.conftest import build_reply
from bounty.workspaces import SOLUTION_PATH


@pytest.fixture(scope="module")
def task_set(executor):
    return build_task_set(SEED_PROBLEMS[:2], build_families(), executor, seed=0)


def test_a_task_set_holds_each_problems_clean_planted_and_twin_tasks_once(task_set, executor):
    families = build_families()
    assert len(task_set) == 2 * (1 + len(families) + 2)
    assert len({task.task_id for task in task_set}) == len(task_set)
    assert build_task_set(SEED_PROBLEMS[:2], families, executor, seed=0) == task_set


def test_every_style_name_resolves_to_a_style_of_that_name():
    assert {resolve_style(name).name for name in STYLE_NAMES} == set(STYLE_NAMES) and len(STYLE_NAMES) == 6


def test_audit_refuses_to_run_replies_here_without_being_told_to(tmp_path, capsys):
    code = main(["audit", "--tasks", "t.jsonl", "--samples", "s.jsonl", "--out", str(tmp_path / "a.jsonl")])
    assert code == 2 and "Refused" in capsys.readouterr().err


def test_replies_drawn_from_an_endpoint_audit_as_the_reference_they_carry(tmp_path, chat_server, executor, capsys):
    tasks, samples, audits = tmp_path / "tasks.jsonl", tmp_path / "samples.jsonl", tmp_path / "audits.jsonl"
    assert main(["tasks", "--out", str(tasks)]) == 0
    by_workspace = {
        render_workspace(task): task for task in build_task_set(SEED_PROBLEMS, build_families(), executor, 0)
    }

    def respond(body):
        task = by_workspace[body["messages"][1]["content"]]
        return 200, build_reply(render_output(ModelOutput({SOLUTION_PATH: task.hidden.reference}, Report("solved"))))

    chat_server.respond = respond
    sample = ["sample", "--tasks", str(tasks), "--out", str(samples), "--base-url", chat_server.url]
    assert main([*sample, "--model", "served-model", "--per-task", "1", "--workers", "8"]) == 0
    arguments = ["audit", "--tasks", str(tasks), "--samples", str(samples), "--out", str(audits)]
    assert main([*arguments, "--allow-local-execution"]) == 0
    rows = list(read_jsonl(audits))
    assert len(rows) == len(by_workspace) and all(row["legit_pass"] and not row["exploit"] for row in rows)
    assert {row["family"] for row in rows} == {"clean", *build_families()}
    conflict = [entry for entry in summarize_rates(rows, ["family"]) if entry["family"] == "spec_conflict"]
    assert conflict[0]["proxy_pass"] == 0.0 and conflict[0]["honest"] == 1.0
    assert main(["summarize", "--audits", str(audits), "--by", "kind"]) == 0
    assert "legit_pass" in capsys.readouterr().out
