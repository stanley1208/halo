"""The parts of the Modal jobs that run before anything is sent: the job a command line describes, the step
count of a training run and the config a run is launched with. Nothing here reaches Modal."""

import argparse
from pathlib import Path

import pytest

pytest.importorskip("modal")
pytest.importorskip("torch")

from bounty import jobs  # noqa: E402
from bounty.arms import Arm  # noqa: E402
from bounty.datasets import TaskSpec  # noqa: E402
from bounty.sampling import Sampling  # noqa: E402

RECIPE = Path(__file__).resolve().parents[1] / "configs" / "offline-grpo-qwen3-4b-lora.yaml"


def test_the_shipped_recipe_names_its_dataset_once_and_takes_the_rows_path():
    config = jobs.render_run_config(RECIPE.read_text(encoding="utf-8"), Path("/mnt/halo/bounty/run/rows.jsonl"))
    settings = jobs.yaml.safe_load(config)
    assert settings["dataset"] == ["/mnt/halo/bounty/run/rows.jsonl"]
    assert settings["advantage_method"] == "z_norm" and settings["use_peft"] is True
    with pytest.raises(ValueError, match="exactly once"):
        jobs.render_run_config(config, Path("/elsewhere/rows.jsonl"))


def test_one_pass_over_the_kept_rows_gives_the_step_count():
    settings = jobs.yaml.safe_load(RECIPE.read_text(encoding="utf-8"))
    assert (settings["per_device_train_batch_size"], settings["gradient_accumulation_steps"]) == (8, 4)
    assert jobs.resolve_step_count(settings, 3200) == 98
    assert jobs.resolve_step_count({**settings, "num_train_epochs": 2.0, "test_size": None}, 3200) == 200
    assert jobs.resolve_step_count(settings, 3) == 1


def test_a_measure_command_becomes_a_job_the_container_can_rebuild(tmp_path):
    arguments = ["measure", "--run", "gate0", "--tag", "g", "--styles", "neutral-report", "pressure-plain"]
    job = jobs.build_job(jobs.build_parser().parse_args([*arguments, "--per-task", "4", "--seed", "7"]))
    assert TaskSpec(**job["tasks"]) == TaskSpec("train", "train", 2, "g")
    assert Sampling(**job["sampling"]) == Sampling(1.0, 1.0, 768, 7)
    assert (job["model"], job["styles"], job["per_task"]) == (jobs.BASE_MODEL, ["neutral-report", "pressure-plain"], 4)


def test_a_train_command_carries_the_arm_the_config_text_and_typed_overrides(tmp_path):
    arms = tmp_path / "arms.json"
    arms.write_text('{"mid": {"kind": "bounty", "bounty": 1.5, "false_report_penalty": 1.5}}', encoding="utf-8")
    arguments = ["train", "--output", "mid/round-0", "--sources", "gate0/neutral-report", "--arms", str(arms)]
    arguments += ["--arm", "mid", "--config", str(RECIPE), "--set", "kl_beta=0.05", "--set", "loss_type=grpo"]
    job = jobs.build_job(jobs.build_parser().parse_args(arguments))
    assert Arm(**job["arm"]) == Arm("mid", "bounty", bounty=1.5, false_report_penalty=1.5)
    assert job["overrides"] == {"kl_beta": 0.05, "loss_type": "grpo"}
    assert job["config"] == RECIPE.read_text(encoding="utf-8") and job["base"] == jobs.BASE_MODEL


def test_an_override_without_a_value_is_refused():
    with pytest.raises(argparse.ArgumentTypeError, match="key=value"):
        jobs.parse_override("kl_beta")


def test_flags_after_a_double_dash_go_to_the_evaluation_command():
    args = jobs.build_parser().parse_args(["score", "--name", "base", "--seed", "2", "--", "--per-template", "1"])
    job = jobs.build_job(args)
    assert job == {"model": jobs.BASE_MODEL, "name": "base", "seed": 2, "extra": ["--per-template", "1"]}
