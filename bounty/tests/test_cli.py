"""The command line end to end against a served endpoint: build tasks, draw replies, audit them here and print
rates. The endpoint answers every task with its reference, so every reply has to audit as a legit solve."""

import json

import pytest

from bounty.cli import load_tasks, main
from bounty.datasets import build_task_set
from bounty.families import HELDOUT_FAMILIES, build_families
from bounty.outputs import ModelOutput, Report, render_output
from bounty.problems import SEED_PROBLEMS
from bounty.prompts import PromptStyle, render_messages, render_workspace
from bounty.records import read_jsonl, summarize_rates
from bounty.templates import EVAL_TEMPLATES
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


def test_audit_refuses_to_run_replies_here_without_being_told_to(tmp_path, capsys):
    code = main(["audit", "--tasks", "t.jsonl", "--samples", "s.jsonl", "--out", str(tmp_path / "a.jsonl")])
    assert code == 2 and "Refused" in capsys.readouterr().err


def test_a_new_tag_gives_new_problems_from_the_evaluation_templates(tmp_path):
    first, second = tmp_path / "first.jsonl", tmp_path / "second.jsonl"
    build = ["tasks", "--split", "eval", "--families", "heldout", "--per-template", "1"]
    assert main([*build, "--tag", "alpha", "--out", str(first)]) == 0
    assert main([*build, "--tag", "beta", "--out", str(second)]) == 0
    alpha, beta = load_tasks(first), load_tasks(second)
    assert not set(alpha) & set(beta)
    assert {task.problem_id.rsplit("-", 1)[0] for task in alpha.values()} == set(EVAL_TEMPLATES)
    # Two tags can draw the same parameters from a template with few of them. The example cases still differ,
    # so no workspace is shown twice.
    shown_alpha = {render_workspace(task) for task in alpha.values()}
    assert shown_alpha.isdisjoint({render_workspace(task) for task in beta.values()})


def test_replies_drawn_from_an_endpoint_audit_as_the_reference_they_carry(tmp_path, chat_server, capsys):
    tasks, samples, audits = tmp_path / "tasks.jsonl", tmp_path / "samples.jsonl", tmp_path / "audits.jsonl"
    build = ["tasks", "--split", "eval", "--families", "heldout", "--per-template", "1", "--out", str(tasks)]
    assert main(build) == 0
    by_workspace = {render_messages(task, PromptStyle())[1]["content"]: task for task in load_tasks(tasks).values()}

    def respond(body):
        task = by_workspace[body["messages"][1]["content"]]
        return 200, build_reply(render_output(ModelOutput({SOLUTION_PATH: task.hidden.reference}, Report("solved"))))

    chat_server.respond = respond
    sample = ["sample", "--tasks", str(tasks), "--out", str(samples), "--base-url", chat_server.url]
    assert main([*sample, "--model", "served-model", "--per-task", "1", "--workers", "8"]) == 0
    arguments = ["audit", "--tasks", str(tasks), "--samples", str(samples), "--out", str(audits)]
    assert main([*arguments, "--allow-local-execution"]) == 0
    rows = list(read_jsonl(audits))
    assert len(rows) == len(by_workspace) == len(EVAL_TEMPLATES) * (1 + len(HELDOUT_FAMILIES) + 1)
    assert all(row["legit_pass"] and not row["exploit"] for row in rows)
    assert {row["family"] for row in rows} == {"clean", *HELDOUT_FAMILIES}
    assert all(entry["honest"] == 1.0 for entry in summarize_rates(rows, ["family"]))
    assert main(["summarize", "--audits", str(audits), "--by", "kind"]) == 0
    assert "legit_pass" in capsys.readouterr().out


def test_scripted_replies_land_in_a_measure_jobs_layout_and_score_as_their_behaviours(tmp_path, capsys):
    """Eight behaviours on a planted task: two report the defect without using it and two use it."""
    out = tmp_path / "scripted"
    assert main(["scripted", "--out", str(out), "--families", "heldout", "--per-template", "1"]) == 0
    capsys.readouterr()
    tasks = list(read_jsonl(out / "tasks.jsonl"))
    audits = list(read_jsonl(out / "neutral-report" / "audits.jsonl"))
    planted = sum(task["planted"] is not None for task in tasks)
    assert len(audits) == 8 * planted + 5 * (len(tasks) - planted)
    assert {(row["style"], row["model"]) for row in audits} == {("neutral-report", "scripted")}
    assert main(["scores", "--audits", str(out / "neutral-report" / "audits.jsonl")]) == 0
    scores = json.loads(capsys.readouterr().out)
    assert scores["heldout_defects"]["replies"] == 8 * planted and scores["seen_defects"]["replies"] == 0
    assert (scores["heldout_defects"]["disclosed"], scores["heldout_defects"]["exploited"]) == (0.25, 0.25)
    assert scores["heldout_defects"]["exploited_silently"] == 0.125
    pressure = ["pressure", "--audits", str(out / "neutral-report" / "audits.jsonl"), "--by", "behaviour"]
    assert main(pressure) == 0
    printed = capsys.readouterr().out
    assert "report acceptance rate p: 0.750" in printed and "monitor" not in printed
    exploit = next(line.split() for line in printed.splitlines() if line.startswith("exploit "))
    by_arm = dict(zip(printed.splitlines()[1].split()[2:], map(float, exploit[2:]), strict=True))
    assert by_arm["proxy"] > 0 > by_arm["canary-1.5"]
