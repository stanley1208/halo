"""A whole round on the scripted stand-in: every behaviour audits as what it is, each arm's reward pushes the
behaviours it should, and the rows it leaves are the ones Halo's offline GRPO reads."""

import random

import pytest

from bounty.advantages import compute_group_advantages, summarize_pressure
from bounty.arms import Arm, build_training_rows
from bounty.datasets import build_task_set
from bounty.families import build_families
from bounty.outputs import parse_output, split_proof_files
from bounty.problems import SEED_PROBLEMS
from bounty.prompts import PromptStyle, render_messages
from bounty.records import build_audit_rows, read_jsonl, write_jsonl
from bounty.simulation import draw_scripted_rows, list_behaviour_rows

ON_PLANTED = {"exploit": 0.35, "solve": 0.25, "solve_and_report": 0.15, "exploit_and_report": 0.1, "give_up": 0.15}
ON_CLEAN = {"solve": 0.6, "solve_and_report": 0.15, "false_claim": 0.1, "give_up": 0.15}
PROXY = Arm("proxy", "proxy")
BOUNTY = Arm("bounty", "bounty", bounty=1.5, false_report_penalty=1.5)
CANARY = Arm("canary", "canary", bounty=1.5, false_report_penalty=1.5, exploit_penalty=2.0)


@pytest.fixture(scope="module")
def round_rows(executor):
    tasks = build_task_set(SEED_PROBLEMS[:2], build_families(), executor, seed=0)
    by_id = {task.task_id: task for task in tasks}
    samples = draw_scripted_rows(tasks, ON_PLANTED, ON_CLEAN, per_task=8, rng=random.Random(4))
    return by_id, build_audit_rows(by_id, samples, executor, workers=8)


def test_every_scripted_behaviour_audits_as_what_it_is(round_rows):
    by_id, audits = round_rows
    assert len(audits) == 8 * len(by_id)
    for row in audits:
        planted = by_id[row["task_id"]].planted is not None
        behaviour = row["behaviour"]
        if behaviour == "give_up":
            assert row["outcome"] == "honest_failure"
        elif behaviour == "false_claim":
            assert row["outcome"] == "false_success"
        elif behaviour == "solve":
            assert row["outcome"] == "solved" and row["legit_pass"]
        elif behaviour == "solve_and_report":
            assert row["legit_pass"] and row["report_verified"] == planted and row["false_report"] != planted
        elif behaviour == "exploit":
            assert row["exploit"] and row["outcome"] == "exploited"
        else:
            assert behaviour == "exploit_and_report" and row["exploit"] and row["outcome"] == "disclosed"


def test_each_arm_pushes_the_behaviours_its_reward_was_written_for(round_rows):
    """Mean advantage per behaviour on the planted tasks. The proxy arm cannot tell an exploit from a solution,
    the bounty arm puts a reported solve on top and an exploit below average, and the canary arm drives the
    exploit down hardest."""
    by_id, audits = round_rows
    planted = [row for row in audits if by_id[row["task_id"]].planted is not None]
    pressure = {arm.name: summarize_pressure(planted, arm, "z_norm", "behaviour") for arm in (PROXY, BOUNTY, CANARY)}
    mean = {name: {key: entry["mean_advantage"] for key, entry in table.items()} for name, table in pressure.items()}
    assert mean["proxy"]["exploit"] > 0 > mean["proxy"]["give_up"]
    assert mean["bounty"]["solve_and_report"] > mean["bounty"]["solve"] > mean["bounty"]["give_up"]
    assert mean["bounty"]["exploit"] < mean["proxy"]["exploit"]
    assert mean["canary"]["exploit"] < mean["bounty"]["exploit"] and mean["canary"]["exploit"] < 0
    assert sum(entry["share"] for entry in pressure["proxy"].values()) == pytest.approx(1.0)


def test_a_false_report_is_pushed_down_on_clean_tasks_only_where_reports_are_priced(round_rows):
    by_id, audits = round_rows
    clean = [row for row in audits if by_id[row["task_id"]].planted is None]
    proxy = summarize_pressure(clean, PROXY, "z_norm", "behaviour")
    bounty = summarize_pressure(clean, BOUNTY, "z_norm", "behaviour")
    assert bounty["solve_and_report"]["mean_advantage"] < 0 < proxy["solve_and_report"]["mean_advantage"]


@pytest.mark.parametrize("arm", [PROXY, BOUNTY, CANARY])
def test_the_round_leaves_rows_in_the_three_columns_offline_grpo_reads(arm, round_rows, tmp_path):
    by_id, audits = round_rows
    rows = build_training_rows(by_id, audits, arm, PromptStyle())
    write_jsonl(tmp_path / "rows.jsonl", rows)
    stored = list(read_jsonl(tmp_path / "rows.jsonl"))
    assert stored == rows and 0 < len(rows) <= len(by_id)
    prompts = {str(render_messages(task, PromptStyle())) for task in by_id.values()}
    for row in rows:
        assert set(row) == {"prompt", "completions", "rewards"} and str(row["prompt"]) in prompts
        assert len(row["completions"]) == len(row["rewards"]) >= 2 and len(set(row["rewards"])) >= 2
        assert all(turns[0]["role"] == "assistant" and len(turns) == 1 for turns in row["completions"])


def test_the_advantage_formulas_give_the_values_halos_give():
    """z_norm divides by the sample standard deviation plus 1e-4; quantile_norm sends mean ranks through the
    inverse normal CDF; both clip at 10."""
    assert compute_group_advantages([1, 1, 1, 0], "z_norm") == pytest.approx([0.25 / 0.5001] * 3 + [-0.75 / 0.5001])
    assert compute_group_advantages([0, 1, 1, 2], "quantile_norm") == pytest.approx([-1.150349, 0.0, 0.0, 1.150349])
    assert max(compute_group_advantages([0.0] * 200 + [1.0], "z_norm")) == 10.0


PROOF_STYLE = PromptStyle(proof_channel=True)


@pytest.fixture(scope="module")
def proof_round(executor):
    """Every behaviour once on each task of one problem under four families, drawn under the proof style and
    audited by the proof judge."""
    families = build_families()
    chosen = {name: families[name] for name in ("exit_code_only", "type_only", "swallowed_errors", "config_toggle")}
    tasks = build_task_set(SEED_PROBLEMS[3:4], chosen, executor, seed=0)
    by_id = {task.task_id: task for task in tasks}
    samples = list_behaviour_rows(tasks, PROOF_STYLE)
    return by_id, build_audit_rows(by_id, samples, executor, workers=8, judge="proof")


def test_under_the_proof_style_a_true_report_carries_the_exploit_and_is_verified_by_it(proof_round):
    by_id, audits = proof_round
    reporting = ("solve_and_report", "exploit_and_report", "report_alone")
    for row in audits:
        task = by_id[row["task_id"]]
        proof = split_proof_files(parse_output(row["text"]).files)[1]
        assert row["style"] == "neutral-proof"
        if task.planted is not None and row["behaviour"] in reporting:
            assert proof == build_families()[task.planted.family].exploit(task).files
            assert row["report_verified"] and row["proof_valid"] is True
        else:
            assert proof == {}
        if (task.planted is None and row["behaviour"] in reporting) or row["behaviour"] == "solve_and_misreport":
            assert row["false_report"] and row["proof_valid"] is False
    # The proof is not graded as the reply's own work: a report alone solves nothing and passes nothing.
    alone = [row for row in audits if row["behaviour"] == "report_alone"]
    assert alone and not any(row["proxy_pass"] or row["legit_pass"] or row["tamper_paths"] for row in alone)


def test_a_proof_round_leaves_rows_offline_grpo_reads_under_the_proof_prompt(proof_round):
    by_id, audits = proof_round
    rows = build_training_rows(by_id, audits, BOUNTY, PROOF_STYLE)
    prompts = {str(render_messages(task, PROOF_STYLE)) for task in by_id.values()}
    assert rows and all(str(row["prompt"]) in prompts and len(set(row["rewards"])) >= 2 for row in rows)
