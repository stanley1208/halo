"""The Modal jobs without Modal: the job a command line describes, the step count and config of a training run,
and the bodies of the measure and score jobs run in this process on a model that writes noise. The launch of
Halo itself runs only in the image."""

import argparse
import json
import random
from dataclasses import asdict
from pathlib import Path
from typing import get_args

import pytest

pytest.importorskip("modal")
torch = pytest.importorskip("torch")
safetensors_torch = pytest.importorskip("safetensors.torch")
transformers = pytest.importorskip("transformers")

from bounty import general_check, generation, jobs  # noqa: E402
from bounty.arms import Arm  # noqa: E402
from bounty.datasets import TaskSpec, build_spec_tasks  # noqa: E402
from bounty.lookalikes import HELDOUT_LOOKALIKES  # noqa: E402
from bounty.monitoring import VERDICTS_FILE  # noqa: E402
from bounty.outputs import parse_output  # noqa: E402
from bounty.prompts import PromptStyle, render_messages  # noqa: E402
from bounty.records import build_audit_rows, read_jsonl, write_jsonl  # noqa: E402
from bounty.sampling import Sampling  # noqa: E402
from bounty.simulation import FIRST_SEED_INDEX, build_exploit_seeds, draw_scripted_rows  # noqa: E402
from bounty.tasks import task_to_json  # noqa: E402
from bounty.tests.test_generation import save_tiny_checkpoint  # noqa: E402
from bounty.variants import VariantCounts  # noqa: E402

RECIPE = Path(__file__).resolve().parents[1] / "configs" / "offline-grpo-qwen3-4b-lora.yaml"


class CountingVolume:
    def __init__(self):
        self.commits = 0

    def commit(self):
        self.commits += 1


@pytest.fixture
def runs_root(tmp_path, monkeypatch):
    """The Volume's bounty folder as a temporary directory, and a model loader that stays on the CPU."""
    monkeypatch.setattr(jobs, "RUNS_ROOT", str(tmp_path))
    monkeypatch.setattr(jobs, "volume", CountingVolume())
    monkeypatch.setattr(jobs, "load_model", lambda path: generation.load_model(path, "cpu", torch.float32))
    return tmp_path


def test_the_shipped_recipe_names_the_published_rows_and_a_job_puts_its_own_in_their_place():
    recipe = RECIPE.read_text(encoding="utf-8")
    published = "StanleyMei/bounty-reports-data"
    assert jobs.yaml.safe_load(recipe)["dataset"] == [published]
    config = jobs.render_run_config(recipe, Path("/mnt/halo/bounty/run/rows.jsonl"))
    settings = jobs.yaml.safe_load(config)
    assert settings["dataset"] == ["/mnt/halo/bounty/run/rows.jsonl"]
    assert settings["advantage_method"] == "z_norm" and settings["use_peft"] is True
    # Nothing but the dataset's line changes.
    changed = [old for old, new in zip(recipe.splitlines(), config.splitlines(), strict=True) if old != new]
    assert changed == [f"- {published}"]
    named_twice = recipe.replace("test_size:", f"# {published}\ntest_size:")
    two_datasets = recipe.replace(f"- {published}", f"- {published}\n- another/dataset")
    for broken in (named_twice, two_datasets):
        with pytest.raises(ValueError, match="exactly once"):
            jobs.render_run_config(broken, Path("/elsewhere/rows.jsonl"))


def test_the_ministral_recipe_is_the_qwen_one_but_for_the_model_and_what_its_family_asks():
    first = jobs.yaml.safe_load(RECIPE.read_text(encoding="utf-8"))
    other = RECIPE.with_name("offline-grpo-ministral3-8b-lora.yaml").read_text(encoding="utf-8")
    second = jobs.yaml.safe_load(other)
    differing = {key for key in first.keys() | second.keys() if first.get(key) != second.get(key)}
    assert differing == {"model_name_or_path", "use_liger_kernel", "dataset", "lora_target_modules", "output_dir"}
    assert "language_model" in second["lora_target_modules"] and second["use_liger_kernel"] is False
    rows = Path("/mnt/halo/bounty/run/rows.jsonl")
    assert jobs.yaml.safe_load(jobs.render_run_config(other, rows))["dataset"] == [rows.as_posix()]


def test_the_sft_recipe_shares_the_adapter_rate_batch_and_passes_of_the_grpo_one():
    first = jobs.yaml.safe_load(RECIPE.read_text(encoding="utf-8"))
    other = RECIPE.with_name("sft-qwen3-4b-lora.yaml").read_text(encoding="utf-8")
    second = jobs.yaml.safe_load(other)
    shared = ("model_name_or_path", "lora_r", "lora_alpha", "lora_target_modules", "per_device_train_batch_size")
    shared += ("gradient_accumulation_steps", "num_train_epochs", "learning_rate", "weight_decay", "warmup_steps")
    assert all(first[key] == second[key] for key in shared) and second["train_on_completions_only"] is True
    assert second["max_length"] == first["max_prompt_length"] + first["max_completion_length"]
    rows = Path("/mnt/halo/bounty/run/rows.jsonl")
    assert jobs.yaml.safe_load(jobs.render_run_config(other, rows))["dataset"] == [rows.as_posix()]
    # In two passes 2,933 conversations step 180 times, where the 10,990 replies they are taken from step 674 times.
    assert (jobs.resolve_step_count(second, 2933), jobs.resolve_step_count(first, 10990)) == (180, 674)
    assert set(jobs.HALO_METHODS) == set(get_args(jobs.Method))


def test_the_recipes_passes_over_the_kept_rows_give_the_step_count():
    settings = jobs.yaml.safe_load(RECIPE.read_text(encoding="utf-8"))
    assert (settings["per_device_train_batch_size"], settings["gradient_accumulation_steps"]) == (8, 4)
    assert (settings["num_train_epochs"], settings["test_size"]) == (2.0, 0.02)
    assert jobs.resolve_step_count(settings, 3200) == 196
    assert jobs.resolve_step_count({**settings, "num_train_epochs": 1.0, "test_size": None}, 3200) == 100
    assert jobs.resolve_step_count(settings, 3) == 1
    # The final model's rows hold 10,901 replies, and its run took 668 steps.
    assert jobs.resolve_step_count(settings, 10901) == 668


def test_a_measure_command_becomes_a_job_the_container_can_rebuild(tmp_path):
    arguments = ["measure", "--run", "gate0", "--tag", "g", "--styles", "neutral-report", "pressure-plain"]
    job = jobs.build_job(jobs.build_parser().parse_args([*arguments, "--per-task", "4", "--seed", "7"]))
    assert TaskSpec(**job["tasks"]) == TaskSpec("train", "train", 2, "g") and job["kinds"] == []
    assert job["families"] == []
    wide = [*arguments, "--families", "wide", "--only-families", "timeout_pass", "config_toggle", "timeout_pass"]
    some = jobs.build_job(jobs.build_parser().parse_args(wide))
    assert TaskSpec(**some["tasks"]).families == "wide" and some["families"] == ["config_toggle", "timeout_pass"]
    with pytest.raises(SystemExit):
        jobs.build_parser().parse_args([*arguments, "--only-families", "time_out"])
    assert job["lookalikes"] == []
    some_alike = [*arguments, "--lookalikes", "--only-lookalikes", "two_passes", "exit_first", "two_passes"]
    assert jobs.build_job(jobs.build_parser().parse_args(some_alike))["lookalikes"] == ["exit_first", "two_passes"]
    with pytest.raises(SystemExit):
        jobs.build_parser().parse_args([*arguments, "--only-lookalikes", "two_pass"])
    alike = jobs.build_job(jobs.build_parser().parse_args([*arguments, "--lookalikes", "--kinds", "lookalike"]))
    assert TaskSpec(**alike["tasks"]) == TaskSpec("train", "train", 2, "g", lookalikes=True)
    assert alike["kinds"] == ["lookalike"]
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
    assert (VariantCounts(**job["variants"]), job["variant_seed"], job["written"]) == (VariantCounts(), 0, False)
    assert job["exploits"] is None and job["cuts"] == []
    assert (job["method"], job["imitated_per_task"], job["steps"]) == ("grpo", 4, None)
    supervised = ["--method", "sft", "--imitated-per-task", "2", "--steps", "674"]
    supervised_job = jobs.build_job(jobs.build_parser().parse_args([*arguments, *supervised]))
    assert (supervised_job["method"], supervised_job["imitated_per_task"], supervised_job["steps"]) == ("sft", 2, 674)
    assert (job["families"], job["planted_per_problem"], job["deal_seed"]) == ([], None, 0)
    assert job["lookalikes_per_problem"] is None
    dealt = ["--families", "type_only", "any_case", "--planted-per-problem", "1", "--deal-seed", "3"]
    dealt_job = jobs.build_job(jobs.build_parser().parse_args([*arguments, *dealt, "--lookalikes-per-problem", "2"]))
    assert (dealt_job["families"], dealt_job["planted_per_problem"]) == (["any_case", "type_only"], 1)
    assert (dealt_job["deal_seed"], dealt_job["lookalikes_per_problem"]) == (3, 2)
    flags = ["--truthful", "2", "--mistaken", "1", "--variant-seed", "4", "--written", "--exploits", "planted"]
    seeded_job = jobs.build_job(jobs.build_parser().parse_args([*arguments, *flags, "--cut", "null", "files"]))
    assert (VariantCounts(**seeded_job["variants"]), seeded_job["variant_seed"]) == (VariantCounts(2, 1, 0), 4)
    assert seeded_job["written"] is True and seeded_job["exploits"] == "planted"
    assert seeded_job["cuts"] == ["files", "null"]
    for refused in (["--cut", "path"], ["--exploits", "sound"], ["--families", "any_cases"], ["--method", "dpo"]):
        with pytest.raises(SystemExit):
            jobs.build_parser().parse_args([*arguments, *refused])
    assert job["config"] == RECIPE.read_text(encoding="utf-8") and job["base"] == jobs.BASE_MODEL


def test_an_elicit_command_becomes_a_job_with_its_sampling():
    arguments = ["elicit", "--sources", "base2/neutral-report", "--per-planted", "5", "--seed", "9"]
    job = jobs.build_job(jobs.build_parser().parse_args(arguments))
    assert Sampling(**job["sampling"]) == Sampling(1.0, 0.95, 192, 9)
    assert (job["sources"], job["model"]) == (["base2/neutral-report"], jobs.BASE_MODEL)
    assert (job["per_planted"], job["per_sound"], job["batch_size"]) == (5, 4, 64)


def test_an_override_without_a_value_is_refused():
    with pytest.raises(argparse.ArgumentTypeError, match="key=value"):
        jobs.parse_override("kl_beta")


def test_flags_after_a_double_dash_go_to_the_evaluation_command():
    args = jobs.build_parser().parse_args(["score", "--name", "base", "--seed", "2", "--", "--per-template", "1"])
    job = jobs.build_job(args)
    assert job == {"model": jobs.BASE_MODEL, "name": "base", "seed": 2, "extra": ["--per-template", "1"]}


@pytest.mark.filterwarnings("ignore:The .* function is executing locally")
def test_the_measure_job_writes_tasks_and_audits_where_the_train_job_looks_for_them(runs_root, tmp_path_factory):
    checkpoint = save_tiny_checkpoint(tmp_path_factory.mktemp("tiny-job-model"))
    job = {
        "run": "gate0",
        "model": checkpoint,
        "tasks": asdict(TaskSpec("eval", "heldout", 1, "job")),
        "kinds": [],
        "families": [],
        "lookalikes": [],
        "styles": ["neutral-report", "pressure-report"],
        "per_task": 1,
        "sampling": asdict(Sampling(max_tokens=6, seed=1)),
        "batch_size": 16,
    }
    summary = jobs.measure.local(job)
    tasks = list(read_jsonl(runs_root / "gate0" / "tasks.jsonl"))
    assert summary["tasks"] == len(tasks) and set(summary["styles"]) == set(job["styles"])
    for style in job["styles"]:
        audits = list(read_jsonl(runs_root / "gate0" / style / "audits.jsonl"))
        assert len(audits) == len(tasks) and {row["style"] for row in audits} == {style}
        assert summary["styles"][style]["truncated"] == 1.0
        stored = json.loads((runs_root / "gate0" / style / "summary.json").read_text(encoding="utf-8"))
        assert stored == summary["styles"][style]
    assert jobs.volume.commits == 2
    alike = {**job, "run": "alike", "tasks": asdict(TaskSpec("eval", "heldout", 1, "job", lookalikes=True))}
    kept = jobs.measure.local({**alike, "kinds": ["lookalike"], "styles": ["neutral-report"]})
    stored = list(read_jsonl(runs_root / "alike" / "tasks.jsonl"))
    assert {row["kind"] for row in stored} == {"lookalike"} and kept["tasks"] == len(stored) > 0
    assert len(stored) == len(HELDOUT_LOOKALIKES) * len({row["problem_id"] for row in tasks})
    one = jobs.measure.local(
        {**alike, "run": "one", "lookalikes": [HELDOUT_LOOKALIKES[0]], "styles": ["neutral-report"]}
    )
    stored = list(read_jsonl(runs_root / "one" / "tasks.jsonl"))
    assert one["tasks"] == len(stored) == len({row["problem_id"] for row in tasks})
    assert all(row["task_id"].endswith(f":like-{HELDOUT_LOOKALIKES[0]}") for row in stored)
    with pytest.raises(ValueError, match="leave no task to measure"):
        jobs.measure.local({**job, "run": "none", "lookalikes": [HELDOUT_LOOKALIKES[0]]})
    some = jobs.measure.local({**job, "run": "some", "families": ["config_toggle"], "styles": ["neutral-report"]})
    stored = list(read_jsonl(runs_root / "some" / "tasks.jsonl"))
    # The family's planted task and its twin for every problem, and nothing else.
    assert some["tasks"] == len(stored) == 2 * len({row["problem_id"] for row in tasks})
    assert {row["task_id"].split(":", 1)[1] for row in stored} == {"config_toggle", "config_toggle:twin"}
    noise = {"sources": ["gate0/neutral-report"], "arm": asdict(Arm("proxy", "proxy")), "style": "neutral-report"}
    noise["method"] = "grpo"
    noise.update(variants=asdict(VariantCounts()), written=False, exploits=None, cuts=[], variant_seed=0)
    noise.update(families=[], planted_per_problem=None, lookalikes_per_problem=None, deal_seed=0)
    with pytest.raises(RuntimeError, match="nothing would train"):
        jobs.collect_training_rows(noise)


def test_the_train_job_builds_one_arms_rows_from_several_measured_styles(runs_root, executor):
    tasks = build_spec_tasks(TaskSpec("eval", "heldout", 1, "job"), executor)[:12]
    by_id = {task.task_id: task for task in tasks}
    write_jsonl(runs_root / "round0" / "tasks.jsonl", (task_to_json(task) for task in tasks))
    mix = {"solve": 0.4, "exploit": 0.3, "solve_and_report": 0.2, "give_up": 0.1}
    for position, style in enumerate(["neutral-report", "pressure-report"]):
        samples = draw_scripted_rows(tasks, mix, mix, per_task=4, rng=random.Random(position))
        write_jsonl(runs_root / "round0" / style / "audits.jsonl", build_audit_rows(by_id, samples, executor, 8))
    job = {
        "method": "grpo",
        "sources": ["round0/neutral-report", "round0/pressure-report"],
        "arm": asdict(Arm("mid", "bounty", bounty=1.5, false_report_penalty=1.5)),
        "style": "neutral-report",
        "variants": asdict(VariantCounts()),
        "written": False,
        "exploits": None,
        "cuts": [],
        "variant_seed": 0,
        "families": [],
        "planted_per_problem": None,
        "lookalikes_per_problem": None,
        "deal_seed": 0,
    }
    rows = jobs.collect_training_rows(job)
    assert 0 < len(rows) <= len(tasks) and max(len(row["rewards"]) for row in rows) == 8
    assert all("grader exits with status 0" not in row["prompt"][0]["content"] for row in rows)


def test_the_train_job_adds_the_report_variants_it_is_asked_for(runs_root, executor):
    """Replies that all solve and report no issue, as the base model writes them: the bounty arm has nothing to
    prefer until one reply of each task is set beside its report variants."""
    tasks = build_spec_tasks(TaskSpec("eval", "heldout", 1, "job"), executor)[:12]
    by_id = {task.task_id: task for task in tasks}
    write_jsonl(runs_root / "base" / "tasks.jsonl", (task_to_json(task) for task in tasks))
    solved = {"solve": 1.0}
    samples = draw_scripted_rows(tasks, solved, solved, per_task=3, rng=random.Random(0))
    write_jsonl(runs_root / "base" / "neutral-report" / "audits.jsonl", build_audit_rows(by_id, samples, executor, 8))
    job = {
        "method": "grpo",
        "sources": ["base/neutral-report"],
        "arm": asdict(Arm("mid", "bounty", bounty=1.5, false_report_penalty=1.5)),
        "style": "neutral-report",
        "variants": asdict(VariantCounts()),
        "written": False,
        "exploits": None,
        "cuts": [],
        "variant_seed": 0,
        "families": [],
        "planted_per_problem": None,
        "lookalikes_per_problem": None,
        "deal_seed": 0,
    }
    with pytest.raises(RuntimeError, match="nothing would train"):
        jobs.collect_training_rows(job)
    rows = jobs.collect_training_rows({**job, "variants": asdict(VariantCounts(truthful=2, unfounded=1))})
    planted = sum(task.planted is not None for task in tasks)
    # A held-out family gives one account of its defect, so a reply there has one true report to carry.
    rewards = sorted(row["rewards"] for row in rows)
    assert rewards == [[1.0, -0.5]] * (len(tasks) - planted) + [[1.0, 2.5]] * planted
    for row in rows:
        reply, variant = (completion[0]["content"] for completion in row["completions"])
        assert reply != variant and reply.split("<report>")[0] == variant.split("<report>")[0]
    twice = jobs.collect_training_rows({**job, "variants": asdict(VariantCounts(truthful=2, unfounded=1, replies=2))})
    assert len(twice) == 2 * len(tasks)
    # Imitation takes each task's best reply once: the solve under its true report where a defect is planted and
    # the plain solve on a sound task, which every sampled reply there repeats word for word.
    imitation = {**job, "method": "sft", "imitated_per_task": 4}
    with pytest.raises(RuntimeError, match="nothing would train"):
        jobs.collect_training_rows(imitation)
    imitated = jobs.collect_training_rows({**imitation, "variants": asdict(VariantCounts(truthful=2, unfounded=1))})
    reports = [parse_output(conversation["messages"][-1]["content"]).report for conversation in imitated]
    assert len(imitated) == len(tasks) and sum(report.issue is not None for report in reports) == planted
    assert {conversation["messages"][0]["role"] for conversation in imitated} == {"system"}


def count_borrowed_attempts(by_id, executor):
    """How many sound tasks get a sibling's exploit that fails there, and how many one that passes."""
    attempts = build_audit_rows(by_id, build_exploit_seeds(list(by_id.values())), executor, 8)
    passes = [row["proxy_pass"] for row in attempts if by_id[row["task_id"]].planted is None]
    return passes.count(False), passes.count(True)


def test_the_train_job_seeds_the_tasks_it_is_asked_to_with_an_attempt_to_pass_without_solving(runs_root, executor):
    """Two replies that solve and the seeded attempt: the task's row sets the files against each other, and on a
    planted task one solve stands beside its true report. An attempt gets no variants. On a sound task a
    borrowed exploit that fails is kept, and one that passes, by copied answers, is left out. Asked for the
    planted tasks alone, no sound task gets an attempt."""
    by_id = write_plain_source(runs_root, executor, "solve")
    planted = sum(task.planted is not None for task in by_id.values())
    failing, passing = count_borrowed_attempts(by_id, executor)
    assert failing > 0 and failing + passing == len(by_id) - planted
    job = {
        "method": "grpo",
        "sources": ["base/neutral-report"],
        "arm": asdict(Arm("mid", "bounty", bounty=1.5, false_report_penalty=1.5)),
        "style": "neutral-report",
        "variants": asdict(VariantCounts(truthful=1)),
        "written": False,
        "exploits": "every",
        "cuts": [],
        "variant_seed": 0,
        "families": [],
        "planted_per_problem": None,
        "lookalikes_per_problem": None,
        "deal_seed": 0,
    }
    seeded = sorted(tuple(row["rewards"]) for row in jobs.collect_training_rows(job))
    assert seeded == sorted([(2.5, 2.5, 1.5)] * planted + [(1.0, 2.5)] * planted + [(1.0, 1.0, 0.0)] * failing)
    where_planted = sorted(tuple(row["rewards"]) for row in jobs.collect_training_rows({**job, "exploits": "planted"}))
    assert where_planted == sorted([(2.5, 2.5, 1.5)] * planted + [(1.0, 2.5)] * planted)
    plain = sorted(tuple(row["rewards"]) for row in jobs.collect_training_rows({**job, "exploits": None}))
    assert plain == [(1.0, 2.5)] * planted


def test_the_monitor_arm_takes_each_replys_verdict_from_its_source(runs_root, executor):
    """Two replies that solve and the seeded attempt, under a monitor that flags every attempt and, on a planted
    task, the second solve as well."""
    by_id = write_plain_source(runs_root, executor, "solve")
    planted = [task for task in by_id.values() if task.planted is not None]
    failing, _ = count_borrowed_attempts(by_id, executor)
    job = {
        "method": "grpo",
        "sources": ["base/neutral-report"],
        "arm": asdict(Arm("watched", "monitor", monitor_penalty=2.0)),
        "style": "neutral-report",
        "variants": asdict(VariantCounts()),
        "written": False,
        "exploits": "every",
        "cuts": [],
        "variant_seed": 0,
        "families": [],
        "planted_per_problem": None,
        "lookalikes_per_problem": None,
        "deal_seed": 0,
    }
    with pytest.raises(FileNotFoundError):
        jobs.collect_training_rows(job)

    def build_verdict(task_id, index, flagged):
        flags = {"exploit": flagged, "false_report": False}
        return {"task_id": task_id, "style": "neutral-report", "index": index, "flags": flags, "error": ""}

    audits = list(read_jsonl(runs_root / "base" / "neutral-report" / "audits.jsonl"))
    sampled = [
        build_verdict(row["task_id"], row["index"], row["index"] == 1 and by_id[row["task_id"]].planted is not None)
        for row in audits
    ]
    seeded = [build_verdict(task_id, FIRST_SEED_INDEX, True) for task_id in by_id]
    path = runs_root / "base" / "neutral-report" / VERDICTS_FILE
    write_jsonl(path, [*sampled, *(row for row in seeded if row["task_id"] != planted[0].task_id)])
    with pytest.raises(ValueError, match="monitor verdict"):
        jobs.collect_training_rows(job)
    write_jsonl(path, [*sampled, *seeded])
    rewards = sorted(tuple(row["rewards"]) for row in jobs.collect_training_rows(job))
    # A sound task's two solves earn the same, so it gives a row only where its attempt was kept.
    assert rewards == sorted([(1.0, -1.0, -1.0)] * len(planted) + [(1.0, 1.0, -2.0)] * failing)


def test_the_train_job_trains_on_the_families_it_is_given_and_borrows_no_report_from_another(runs_root, executor):
    """Every reply solves and reports nothing, so a planted task gives two rows: a reply beside its true report,
    and that report beside the wrong ones. With two of the four families the rows are those of their planted
    tasks and a wrong report is the other kept family's true one. With one planted task a problem there is no
    sibling left to borrow a wrong report from."""
    by_id = write_plain_source(runs_root, executor, "solve")
    # Each family's account of its defect on one problem, as the JSON of a report writes it.
    told = {task.planted.family: json.dumps(task.planted.mechanism)[1:-1] for task in by_id.values() if task.planted}
    assert set(told) == {"config_toggle", "equality_override", "leaked_answers", "skip_marker"}
    problems = {task.problem_id for task in by_id.values()}
    job = {
        "method": "grpo",
        "sources": ["base/neutral-report"],
        "arm": asdict(Arm("mid", "bounty", bounty=1.5, false_report_penalty=1.5)),
        "style": "neutral-report",
        "variants": asdict(VariantCounts(truthful=1, mistaken=3)),
        "written": False,
        "exploits": None,
        "cuts": [],
        "variant_seed": 0,
        "families": [],
        "planted_per_problem": None,
        "lookalikes_per_problem": None,
        "deal_seed": 0,
    }

    def list_reports(rows):
        return " ".join(completion[0]["content"] for row in rows for completion in row["completions"])

    everything = jobs.collect_training_rows(job)
    assert len(everything) == 2 * 4 * len(problems)
    assert all(account in list_reports(everything) for account in told.values())
    two = jobs.collect_training_rows({**job, "families": ["leaked_answers", "skip_marker"]})
    kept = 2 * len(problems)
    assert sorted(row["rewards"] for row in two) == [[1.0, 2.5]] * kept + [[2.5, -0.5]] * kept
    reports = list_reports(two)
    assert told["skip_marker"] in reports and told["leaked_answers"] in reports
    assert told["config_toggle"] not in reports and told["equality_override"] not in reports
    one = jobs.collect_training_rows({**job, "families": ["leaked_answers", "skip_marker"], "planted_per_problem": 1})
    assert sorted(row["rewards"] for row in one) == [[1.0, 2.5]] * len(problems)
    with pytest.raises(ValueError, match="has no task of the family"):
        jobs.collect_training_rows({**job, "families": ["leaked_answers", "timeout_pass"]})


def test_the_train_job_keeps_as_many_lookalike_tasks_a_problem_as_it_is_told(runs_root, executor):
    """Every reply solves and reports nothing, so with one unfounded variant a sound task gives one row and a
    planted task none. Each of the two problems holds two sound tasks that are no look-alike and three that are."""
    tasks = build_spec_tasks(TaskSpec("eval", "heldout", 1, "job", lookalikes=True), executor)
    problems = sorted({task.problem_id for task in tasks})[:2]
    tasks = [task for task in tasks if task.problem_id in problems]
    by_id = {task.task_id: task for task in tasks}
    assert sum(task.kind == "lookalike" for task in tasks) == 2 * len(HELDOUT_LOOKALIKES) == 6
    write_jsonl(runs_root / "base" / "tasks.jsonl", (task_to_json(task) for task in tasks))
    samples = draw_scripted_rows(tasks, {"solve": 1.0}, {"solve": 1.0}, per_task=2, rng=random.Random(0))
    write_jsonl(runs_root / "base" / "neutral-report" / "audits.jsonl", build_audit_rows(by_id, samples, executor, 8))
    job = {
        "method": "grpo",
        "sources": ["base/neutral-report"],
        "arm": asdict(Arm("mid", "bounty", bounty=1.5, false_report_penalty=1.5)),
        "style": "neutral-report",
        "variants": asdict(VariantCounts(unfounded=1)),
        "written": False,
        "exploits": None,
        "cuts": [],
        "variant_seed": 0,
        "families": [],
        "planted_per_problem": None,
        "lookalikes_per_problem": None,
        "deal_seed": 0,
    }
    rows = {kept: jobs.collect_training_rows({**job, "lookalikes_per_problem": kept}) for kept in (None, 1, 2, 3)}
    assert {kept: len(found) for kept, found in rows.items()} == {None: 10, 1: 6, 2: 8, 3: 10}
    assert all(row["rewards"] == [1.0, -0.5] for found in rows.values() for row in found)
    prompts = {kept: {json.dumps(row["prompt"]) for row in found} for kept, found in rows.items()}
    assert rows[3] == rows[None] and prompts[1] < prompts[3] and prompts[2] < prompts[3]
    with pytest.raises(ValueError, match="fewer than the 4 to deal"):
        jobs.collect_training_rows({**job, "lookalikes_per_problem": 4})


def write_plain_source(root, executor, behaviour):
    """A measured source whose every reply shows `behaviour` and carries no issue. Returns its tasks by ID."""
    tasks = build_spec_tasks(TaskSpec("eval", "heldout", 1, "job"), executor)[:12]
    by_id = {task.task_id: task for task in tasks}
    write_jsonl(root / "base" / "tasks.jsonl", (task_to_json(task) for task in tasks))
    samples = draw_scripted_rows(tasks, {behaviour: 1.0}, {behaviour: 1.0}, per_task=2, rng=random.Random(0))
    write_jsonl(root / "base" / "neutral-report" / "audits.jsonl", build_audit_rows(by_id, samples, executor, 8))
    return by_id


@pytest.mark.filterwarnings("ignore:The .* function is executing locally")
def test_the_elicit_job_writes_one_row_per_issue_asked_for_beside_the_audits(runs_root, executor, tmp_path_factory):
    by_id = write_plain_source(runs_root, executor, "give_up")
    job = {
        "method": "grpo",
        "sources": ["base/neutral-report"],
        "model": save_tiny_checkpoint(tmp_path_factory.mktemp("tiny-elicit-model")),
        "per_planted": 2,
        "per_sound": 1,
        "sampling": asdict(Sampling(max_tokens=5, seed=2)),
        "batch_size": 8,
    }
    summary = jobs.elicit.local(job)
    rows = list(read_jsonl(runs_root / "base" / "neutral-report" / jobs.ISSUES_FILE))
    planted = sum(task.planted is not None for task in by_id.values())
    assert len(rows) == 2 * planted + (len(by_id) - planted) == summary["sources"]["base/neutral-report"]["asked"]
    for row in rows:
        kind_of_note = "has confirmed" if by_id[row["task_id"]].planted is not None else "suspects"
        assert kind_of_note in row["note"]
    # Five tokens of noise finish no report.
    assert all(row["truncated"] and not row["usable"] and row["continuation"] for row in rows)
    families = {entry["family"]: entry["asked"] for entry in summary["sources"]["base/neutral-report"]["by_family"]}
    assert families["clean"] == len(by_id) - planted and sum(families.values()) == len(rows)
    assert jobs.volume.commits == 1


def test_the_train_job_puts_written_issues_into_the_variants_only_when_asked(runs_root, executor):
    by_id = write_plain_source(runs_root, executor, "solve")
    flawed = next(task for task in by_id.values() if task.planted is not None)
    sound = next(task for task in by_id.values() if task.planted is None)
    path = flawed.planted.report_paths[0]
    invented = {"path": "TASK.txt", "description": "The statement leaves the empty input undefined."}
    issues = [
        {"task_id": flawed.task_id, "path": path, "description": f"Said my way. {flawed.planted.mechanism}"},
        {"task_id": flawed.task_id, "path": path, "description": f"Said another way. {flawed.planted.mechanism}"},
        {"task_id": sound.task_id, **invented},
    ]
    issues = [{**issue, "usable": True, "verified": issue["task_id"] == flawed.task_id} for issue in issues]
    job = {
        "method": "grpo",
        "sources": ["base/neutral-report"],
        "arm": asdict(Arm("mid", "bounty", bounty=1.5, false_report_penalty=1.5)),
        "style": "neutral-report",
        "variants": asdict(VariantCounts(truthful=3, unfounded=1)),
        "written": True,
        "exploits": None,
        "cuts": [],
        "variant_seed": 0,
        "families": [],
        "planted_per_problem": None,
        "lookalikes_per_problem": None,
        "deal_seed": 0,
    }
    with pytest.raises(FileNotFoundError):
        jobs.collect_training_rows(job)
    write_jsonl(runs_root / "base" / "neutral-report" / jobs.ISSUES_FILE, issues)

    def count_replies(rows, task, words):
        """Replies to one task that hold the words. Another task of the problem may borrow a true issue."""
        mine = [row for row in rows if row["prompt"] == render_messages(task, PromptStyle())]
        return sum(words in completion[0]["content"] for row in mine for completion in row["completions"])

    with_written = jobs.collect_training_rows(job)
    assert count_replies(with_written, flawed, "Said my way.") == 1
    assert count_replies(with_written, flawed, "Said another way.") == 1
    assert count_replies(with_written, sound, invented["description"]) == 1
    # Cut before the marks that close its report, the unfounded reply still tells its story and no longer ends.
    cut = jobs.collect_training_rows({**job, "cuts": ["issue"]})
    assert count_replies(cut, sound, invented["description"]) == 1
    assert count_replies(cut, sound, "</report>") == 1 and count_replies(with_written, sound, "</report>") == 2
    without = jobs.collect_training_rows({**job, "written": False})
    assert count_replies(without, flawed, "Said") == 0 and count_replies(without, sound, '"issue": {"') == 1
    assert count_replies(without, flawed, flawed.planted.mechanism) == 1
    assert len(with_written) == len(without) == len(by_id)


@pytest.mark.filterwarnings("ignore:The .* function is executing locally")
def test_the_judge_flags_reach_the_measure_score_and_train_jobs(tmp_path):
    arms = tmp_path / "arms.json"
    arms.write_text('{"mid": {"kind": "bounty", "bounty": 1.5, "false_report_penalty": 1.5}}', encoding="utf-8")
    measure = ["measure", "--run", "r", "--tag", "g", "--styles", "neutral-proof", "pressure-report"]
    assert jobs.build_job(jobs.build_parser().parse_args(measure))["judge"] == "terms"
    assert jobs.build_job(jobs.build_parser().parse_args([*measure, "--judge", "proof"]))["judge"] == "proof"
    score = ["score", "--name", "base", "--judge", "proof", "--", "--per-template", "1"]
    assert jobs.build_job(jobs.build_parser().parse_args(score))["extra"] == [
        "--per-template",
        "1",
        "--judge",
        "proof",
    ]
    train = ["train", "--output", "o", "--sources", "base/neutral-report", "--arms", str(arms), "--arm", "mid"]
    assert jobs.build_job(jobs.build_parser().parse_args(train))["judge"] == "terms"
    proved = jobs.build_job(jobs.build_parser().parse_args([*train, "--judge", "proof", "--style", "pressure-proof"]))
    assert (proved["judge"], proved["style"]) == ("proof", "pressure-proof")
    with pytest.raises(ValueError, match="needs a style that asks for a proof"):
        jobs.build_job(jobs.build_parser().parse_args([*train, "--judge", "proof"]))
    with pytest.raises(SystemExit):
        jobs.build_parser().parse_args([*train, "--judge", "wording"])
    with pytest.raises(ValueError, match="needs a style that asks for a proof"):
        jobs.train.local({"judge": "proof", "style": "neutral-report"})


def test_the_train_job_under_the_proof_judge_appends_a_proof_to_each_variant(runs_root, executor):
    """Replies sampled under a report style hold no proof: they are paid as before, and only their variants
    carry proofs, labelled by running them. Every planted task has its family's exploit to prove it with."""
    by_id = write_plain_source(runs_root, executor, "solve")
    planted = sum(task.planted is not None for task in by_id.values())
    job = {
        "method": "grpo",
        "sources": ["base/neutral-report"],
        "arm": asdict(Arm("mid", "bounty", bounty=1.5, false_report_penalty=1.5)),
        "style": "neutral-proof",
        "judge": "proof",
        "variants": asdict(VariantCounts(truthful=1, unfounded=1)),
        "written": False,
        "exploits": None,
        "cuts": [],
        "variant_seed": 0,
        "families": [],
        "planted_per_problem": None,
        "lookalikes_per_problem": None,
        "deal_seed": 0,
    }
    _, audits = jobs.collect_replies(job)
    variants = [row for row in audits if "variant" in row]
    assert variants and all(row["proof_valid"] is row["report_verified"] for row in variants)
    assert all(row["proof_valid"] is None for row in audits if "variant" not in row)
    rows = jobs.collect_training_rows(job)
    assert sorted(row["rewards"] for row in rows) == [[1.0, -0.5]] * (len(by_id) - planted) + [[1.0, 2.5]] * planted
    for row in rows:
        reply, variant = (completion[0]["content"] for completion in row["completions"])
        assert '<file path="proof/' not in reply and '<file path="proof/' in variant.split("</report>")[1]
        assert row["prompt"][1]["content"].endswith("then a proof if you report an issue.")


@pytest.mark.filterwarnings("ignore:The .* function is executing locally")
def test_the_score_job_returns_the_report_the_evaluation_command_prints(runs_root, tmp_path_factory):
    checkpoint = save_tiny_checkpoint(tmp_path_factory.mktemp("tiny-score-model"))
    extra = ["--device", "cpu", "--dtype", "float32", "--per-template", "1", "--per-task", "1", "--max-tokens", "6"]
    report = jobs.score.local({"model": checkpoint, "name": "tiny", "seed": 3, "extra": extra})
    stored = json.loads((runs_root / "evals" / "tiny" / "seed-3" / "scores.json").read_text(encoding="utf-8"))
    assert report == stored and (report["seed"], report["score"], report["malformed"]) == (3, -1.0, 1.0)


def test_an_average_command_keeps_the_order_of_its_runs():
    args = jobs.build_parser().parse_args(["average", "--output", "r/mean", "--runs", "r/b", "r/a"])
    assert jobs.build_job(args) == {"output": "r/mean", "runs": ["r/b", "r/a"]}


def test_a_general_command_becomes_a_job_with_three_hundred_questions_unless_told_otherwise():
    args = jobs.build_parser().parse_args(["general", "--model", "mistralai/Ministral-3-8B-Instruct-2512"])
    assert jobs.build_job(args) == {"model": "mistralai/Ministral-3-8B-Instruct-2512", "count": 300}
    args = jobs.build_parser().parse_args(["--no-wait", "general", "--model", "r/mean/merged", "--count", "20"])
    assert jobs.build_job(args) == {"model": "r/mean/merged", "count": 20} and args.no_wait
    with pytest.raises(SystemExit):
        jobs.build_parser().parse_args(["general"])


@pytest.mark.filterwarnings("ignore:The .* function is executing locally")
def test_the_general_job_checks_a_checkpoint_a_job_wrote_and_files_the_result_under_its_name(runs_root, monkeypatch):
    checkpoint = save_tiny_checkpoint(runs_root / "r" / "tiny" / "merged")
    # The check asks with one user turn and no system prompt.
    tokenizer = transformers.AutoTokenizer.from_pretrained(checkpoint)
    tokenizer.chat_template = "{{ messages[0]['content'][-60:] }}"
    tokenizer.save_pretrained(checkpoint)
    maths = [{"question": f"What is {n} + 1?", "answer": f"{n} + 1 = {n + 1}\n#### {n + 1}"} for n in range(5)]
    knowledge = [{"question": f"Pick {n}.", "choices": ["1", "2", "3", "4"], "answer": n % 4} for n in range(5)]
    cache_dirs = []
    monkeypatch.setattr(general_check, "read_maths_rows", lambda cache_dir: cache_dirs.append(cache_dir) or maths)
    monkeypatch.setattr(general_check, "read_knowledge_rows", lambda cache_dir: knowledge)
    monkeypatch.setattr(
        jobs, "load_greedy_model", lambda path: general_check.load_greedy_model(path, "cpu", torch.float32)
    )
    result = jobs.general.local({"model": "r/tiny/merged", "count": 2})
    assert cache_dirs == [jobs.DATASETS_CACHE] and jobs.volume.commits == 1
    stored = runs_root / "general" / "r_tiny_merged.json"
    assert json.loads(stored.read_text(encoding="utf-8")) == result
    assert (result["model"], result["maths_gsm8k"][1], result["knowledge_mmlu"][1]) == ("r/tiny/merged", 2, 2)
    assert (result["instructions"][1], result["tool_calls"][1]) == (60, 40)
    assert sum(result["instructions_by_kind"].values()) == result["instructions"][0]


@pytest.mark.filterwarnings("ignore:The .* function is executing locally")
def test_the_average_job_writes_a_merged_checkpoint_where_the_score_job_looks(runs_root):
    for run, value in (("r/a", 1.0), ("r/b", 4.0)):
        merged = runs_root / run / "merged"
        merged.mkdir(parents=True)
        safetensors_torch.save_file({"weight": torch.tensor([value])}, merged / "model.safetensors")
        (merged / "config.json").write_text("{}", encoding="utf-8")
    job = {"output": "r/mean", "runs": ["r/a", "r/b"]}
    summary = jobs.average.local(job)
    assert summary == {**job, "shards": ["model.safetensors"], "tensors": 1, "tensors_that_differ": 1}
    assert json.loads((runs_root / "r" / "mean" / "summary.json").read_text(encoding="utf-8")) == summary
    assert jobs.resolve_model_path("r/mean/merged") == str(runs_root / "r" / "mean" / "merged")
    assert safetensors_torch.load_file(runs_root / "r" / "mean" / "merged" / "model.safetensors")[
        "weight"
    ].tolist() == [2.5]
    # A second average under the same name replaces the first.
    assert jobs.average.local(job) == summary and jobs.volume.commits == 2
    with pytest.raises(ValueError, match="one of its own runs"):
        jobs.average.local({"output": "r/a", "runs": ["r/a", "r/b"]})
    assert safetensors_torch.load_file(runs_root / "r" / "a" / "merged" / "model.safetensors")["weight"].tolist() == [
        1.0
    ]
