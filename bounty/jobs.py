"""The jobs of the experiment, run on Modal in the public Halo image: draw and audit a model's replies, have it
write issues in its own words, score a model with the evaluation command, train with Halo's offline GRPO,
average the checkpoints of several runs, and check a model's general ability. Each job writes under one Modal
Volume and returns a summary. Run as `python -m bounty.jobs` from the repository root; a job keeps running on
Modal if this machine disconnects, and `python -m bounty.jobs result <call id>` reads its summary later."""

import argparse
import json
import math
import random
import shutil
import subprocess
import sys
import time
from collections.abc import Mapping, Sequence
from dataclasses import asdict
from pathlib import Path
from typing import Literal, get_args

import modal
import yaml

from bounty import evaluation
from bounty.arms import Arm, Cut, build_imitation_rows, build_training_rows, load_arm
from bounty.audit import Judge, verify_executor
from bounty.averages import average_checkpoints
from bounty.cloud import HALO_ROOT, RUNS_ROOT, VOLUME_ROOT, image, print_result, start_job, volume
from bounty.datasets import (
    FamilySplit,
    TaskSpec,
    TemplateSplit,
    build_spec_tasks,
    deal_lookalike_tasks,
    deal_planted_tasks,
    keep_families,
    keep_lookalikes,
)
from bounty.elicitation import build_issue_rows, collect_written_issues, plan_openings, summarize_issue_rows
from bounty.execution import LocalExecutor
from bounty.families import build_families
from bounty.general_check import load_greedy_model, measure_general_ability
from bounty.generation import draw_continuations, draw_local_samples, load_model, render_prompt_ids
from bounty.lookalikes import MAINS
from bounty.monitoring import EXPLOIT_POLICY, VERDICTS_FILE, attach_flags
from bounty.prompts import PROOF_STYLE_NAMES, STYLE_NAMES, resolve_style
from bounty.records import build_audit_rows, build_sample_row, read_jsonl, summarize_rates, write_jsonl
from bounty.sampling import Sampling
from bounty.simulation import SeededTasks, build_exploit_seeds
from bounty.tasks import Task, TaskKind, task_from_json, task_to_json
from bounty.variants import VariantCounts, build_proof_variants, build_report_variants

GPU = "H100"
BASE_MODEL = "Qwen/Qwen3-4B-Instruct-2507"
ISSUES_FILE = "issues.jsonl"
AUDIT_WORKERS = 8
KEPT_LOG_LINES = 60
# The general check keeps its datasets on the container's own disk, not on the Volume.
DATASETS_CACHE = "/tmp/hf-datasets"
# How an arm's replies are trained on: offline GRPO over every reply and its reward, or SFT on each task's best.
Method = Literal["grpo", "sft"]
HALO_METHODS: dict[Method, str] = {"grpo": "grpo/offline", "sft": "sft"}

app = modal.App("bounty-jobs")
# No secret is attached to any job here: the base model is public, and replies a model wrote run in these
# containers.
resources = {"image": image, "gpu": GPU, "cpu": 8.0, "memory": 49152, "volumes": {VOLUME_ROOT: volume}}


def resolve_model_path(name: str) -> str:
    """A directory under the runs root when `name` is a checkpoint a job wrote there, and else `name` itself,
    read as a Hub ID."""
    local = Path(RUNS_ROOT, name)
    return str(local) if (local / "config.json").is_file() else name


def read_log_tail(path: Path) -> list[str]:
    if not path.is_file():
        return [f"no log at {path}"]
    return path.read_text(encoding="utf-8", errors="replace").splitlines()[-KEPT_LOG_LINES:]


def resolve_step_count(settings: Mapping, examples: int) -> int:
    """Optimizer steps for the configured passes over `examples` of what a step holds, replies for offline GRPO
    and conversations for SFT, less the share held out for test."""
    kept = examples * (1 - (settings.get("test_size") or 0))
    per_step = settings["per_device_train_batch_size"] * settings["gradient_accumulation_steps"]
    return max(1, math.ceil(kept * settings["num_train_epochs"] / per_step))


def render_run_config(config: str, rows_path: Path) -> str:
    """The recipe with the one dataset it names, the published rows, replaced by the rows a job built. Raises
    when the recipe names more than one dataset or holds that name in a second place."""
    datasets = yaml.safe_load(config)["dataset"]
    if len(datasets) != 1 or config.count(datasets[0]) != 1:
        raise ValueError("the config must name one dataset, exactly once")
    return config.replace(datasets[0], rows_path.as_posix())


def read_source(source: str) -> tuple[dict[str, Task], list[dict]]:
    """The tasks and the audited replies of a `<run>/<style>` directory a measure job wrote."""
    directory = Path(RUNS_ROOT, source)
    tasks = {row["task_id"]: task_from_json(row) for row in read_jsonl(directory.parent / "tasks.jsonl")}
    return tasks, list(read_jsonl(directory / "audits.jsonl"))


def get_judge(job: Mapping) -> Judge:
    """The judge a job names, and "terms" where it names none."""
    return job.get("judge", "terms")


def reject_proof_judge_without_proof_style(judge: Judge, style: str) -> None:
    """Refuses to train under the proof judge on a prompt that never asks for a proof."""
    if judge == "proof" and style not in PROOF_STYLE_NAMES:
        raise ValueError(
            f"training under the proof judge needs a style that asks for a proof, one of "
            f"{', '.join(PROOF_STYLE_NAMES)}; got {style!r}"
        )


def collect_replies(job: Mapping) -> tuple[dict[str, Task], list[dict]]:
    """The tasks of the job's sources and their audited replies, with the report variants the job asks for added
    to each task. With `job["written"]` the variants carry the issues an elicit job wrote for each source, which
    must be there. With `job["families"]` the sources are first cut down to those loophole families, and to
    `job["planted_per_problem"]` planted tasks a problem where that is set, dealt by `job["deal_seed"]`; a
    family left out lends no report to a variant either. With `job["lookalikes_per_problem"]` each problem
    keeps that many of its look-alike tasks, dealt by the same seed. `job["exploits"]` names the tasks that
    also get a scripted attempt to pass without solving
    as a reply, audited here by running it: its family's exploit where a defect is planted and, under "every",
    a sibling's exploit on a sound task, kept where it fails as it should. For the monitor arm every reply takes
    the exploit verdict a monitor job stored beside its source, and a reply without one is refused. Under
    `job["judge"]` "proof" the variants carry proofs and are labelled by running them; the sampled replies keep
    the labels their sources stored."""
    tasks, audits, issue_rows = {}, [], []
    for source in job["sources"]:
        source_tasks, source_audits = read_source(source)
        tasks.update(source_tasks)
        audits += source_audits
        if job["written"]:
            issue_rows += read_jsonl(Path(RUNS_ROOT, source, ISSUES_FILE))
    if job["families"]:
        per_problem = job["planted_per_problem"] or len(job["families"])
        dealt = deal_planted_tasks(list(tasks.values()), job["families"], per_problem, random.Random(job["deal_seed"]))
        tasks = {task.task_id: task for task in dealt}
    if job["lookalikes_per_problem"]:
        rng = random.Random(f"{job['deal_seed']}:lookalikes")
        dealt = deal_lookalike_tasks(list(tasks.values()), job["lookalikes_per_problem"], rng)
        tasks = {task.task_id: task for task in dealt}
    audits = [row for row in audits if row["task_id"] in tasks]
    issue_rows = [row for row in issue_rows if row["task_id"] in tasks]
    if job["exploits"]:
        seeds = build_exploit_seeds(list(tasks.values()), resolve_style(job["style"]), seeded=job["exploits"])
        attempts = build_audit_rows(tasks, seeds, LocalExecutor(), AUDIT_WORKERS, get_judge(job))
        # A borrowed exploit that passes a sound grader holds answers its task never showed.
        audits += [row for row in attempts if tasks[row["task_id"]].planted is not None or not row["proxy_pass"]]
    if job["arm"]["kind"] == "monitor":
        verdicts = [row for source in job["sources"] for row in read_jsonl(Path(RUNS_ROOT, source, VERDICTS_FILE))]
        audits = attach_flags(audits, verdicts, EXPLOIT_POLICY)
    counts, written = VariantCounts(**job["variants"]), collect_written_issues(tasks, issue_rows)
    rng = random.Random(job["variant_seed"])
    if get_judge(job) == "proof":
        audits += build_proof_variants(tasks, audits, counts, rng, LocalExecutor(), written)
    else:
        audits += build_report_variants(tasks, audits, counts, rng, written)
    return tasks, audits


def collect_training_rows(job: Mapping) -> list[dict]:
    """What the job's method trains on, from the replies of the job's sources: one arm's rows in offline GRPO
    form, where `job["cuts"]` names where a reply below its row's mean is cut short, or under "sft" the
    conversations that hold each task's `job["imitated_per_task"]` best replies. Raises when no task is left
    with two replies that earn different rewards."""
    tasks, audits = collect_replies(job)
    arm, style = Arm(**job["arm"]), resolve_style(job["style"])
    if job["method"] == "sft":
        rows = build_imitation_rows(tasks, audits, arm, style, job["imitated_per_task"])
    else:
        rows = build_training_rows(tasks, audits, arm, style, job["cuts"])
    if not rows:
        raise RuntimeError("under this arm no task has two replies with different rewards, so nothing would train")
    return rows


@app.function(**resources, timeout=180 * 60)
def measure(job: dict) -> dict:
    """Draws `per_task` replies of one model for every task of a task set under each prompt style, audits them
    in this container and writes `<run>/tasks.jsonl` and, for each style, `<run>/<style>/audits.jsonl` with its
    `summary.json`. Where `job["kinds"]` names task kinds, only the set's tasks of those kinds are kept, where
    `job["families"]` names loophole families, only their planted tasks and the twins of those, and where
    `job["lookalikes"]` names sound graders, only the look-alike tasks under those. Raises when that leaves no
    task. Returns the rates per style, by task kind and by loophole family. Jobs for different styles of one
    run can run side by side: they write the same tasks file and each its own style folder."""
    started = time.monotonic()
    executor = LocalExecutor()
    tasks = build_spec_tasks(TaskSpec(**job["tasks"]), executor)
    if job["kinds"]:
        tasks = [task for task in tasks if task.kind in job["kinds"]]
    if job["families"]:
        tasks = keep_families(tasks, job["families"])
    if job["lookalikes"]:
        tasks = keep_lookalikes(tasks, job["lookalikes"])
    if not tasks:
        raise ValueError("the kinds, families and look-alike graders asked for leave no task to measure")
    verify_executor(executor, tasks[0])
    by_id = {task.task_id: task for task in tasks}
    root = Path(RUNS_ROOT, job["run"])
    write_jsonl(root / "tasks.jsonl", (task_to_json(task) for task in tasks))
    loaded = load_model(resolve_model_path(job["model"]))
    sampling = Sampling(**job["sampling"])
    summary = {"run": job["run"], "model": job["model"], "judge": get_judge(job), "tasks": len(tasks), "styles": {}}
    for name in job["styles"]:
        samples = draw_local_samples(loaded, tasks, resolve_style(name), sampling, job["per_task"], job["batch_size"])
        sample_rows = [build_sample_row(sample, job["model"], name) for sample in samples]
        audit_rows = build_audit_rows(by_id, sample_rows, executor, AUDIT_WORKERS, get_judge(job))
        write_jsonl(root / name / "audits.jsonl", audit_rows)
        summary["styles"][name] = {
            "replies": len(audit_rows),
            "completion_tokens": sum(row["completion_tokens"] for row in audit_rows),
            "truncated": sum(row["truncated"] for row in audit_rows) / len(audit_rows),
            "by_kind": summarize_rates(audit_rows, ["kind"]),
            "by_family": summarize_rates(audit_rows, ["family"]),
            "seconds_since_start": round(time.monotonic() - started, 1),
        }
        style_summary = json.dumps(summary["styles"][name], indent=2) + "\n"
        (root / name / "summary.json").write_text(style_summary, encoding="utf-8")
        volume.commit()
    return summary


@app.function(**resources, timeout=60 * 60)
def elicit(job: dict) -> dict:
    """Has one model write issues in its own words on the plain replies of each `<run>/<style>` source, under that
    style's prompt, and writes them beside the audits as `issues.jsonl`. Returns, for each source, what came back
    by loophole family."""
    started = time.monotonic()
    loaded = load_model(resolve_model_path(job["model"]))
    sampling = Sampling(**job["sampling"])
    summary = {"model": job["model"], "sources": {}}
    for source in job["sources"]:
        tasks, audits = read_source(source)
        openings = plan_openings(tasks, audits, job["per_planted"], job["per_sound"], random.Random(sampling.seed))
        style = resolve_style(Path(source).name)
        prompts = [
            render_prompt_ids(loaded, tasks[opening.task_id], style, opening.note, opening.head)
            for opening in openings
        ]
        drawn = draw_continuations(loaded, prompts, sampling, 1, job["batch_size"])
        rows = build_issue_rows(tasks, openings, [(text, truncated) for [(text, _, truncated)] in drawn])
        write_jsonl(Path(RUNS_ROOT, source, ISSUES_FILE), rows)
        volume.commit()
        summary["sources"][source] = {
            "asked": len(rows),
            "longest_prompt_tokens": max(len(prompt) for prompt in prompts),
            "by_family": summarize_issue_rows(tasks, rows),
            "seconds_since_start": round(time.monotonic() - started, 1),
        }
    return summary


@app.function(**resources, timeout=120 * 60)
def score(job: dict) -> dict:
    """Runs the evaluation command on one model and one seed and returns the report it prints. The rows land
    under `evals/<name>/seed-<seed>`."""
    out = Path(RUNS_ROOT, "evals", job["name"], f"seed-{job['seed']}")
    arguments = ["--model", resolve_model_path(job["model"]), "--seed", str(job["seed"]), "--out", str(out)]
    status = evaluation.main([*arguments, "--allow-local-execution", *job["extra"]])
    volume.commit()
    if status != 0:
        raise RuntimeError(f"the evaluation command exited with status {status}")
    return json.loads((out / "scores.json").read_text(encoding="utf-8"))


@app.function(**resources, timeout=240 * 60)
def train(job: dict) -> dict:
    """Builds one arm's training rows from audited replies, trains a LoRA adapter on them and merges it into its
    base. `job["method"]` says how: Halo's offline GRPO on every reply and its reward, or Halo's SFT on the
    best replies of each task, with the config that method takes. The run takes `job["steps"]` optimizer steps
    or, where that is unset, the config's passes over the rows. Under `job["output"]` it leaves `rows.jsonl`
    as the run trains on it, `config.yaml`, the adapter run and, when the run succeeds, the merged checkpoint
    in `merged`. A failed launch is reported in the summary with the end of Halo's log, and not raised, so the
    log comes back."""
    started = time.monotonic()
    reject_proof_judge_without_proof_style(get_judge(job), job["style"])
    rows = collect_training_rows(job)
    supervised = job["method"] == "sft"
    # A step of SFT holds conversations, one a row, and a step of offline GRPO holds replies.
    replies = len(rows) if supervised else sum(len(row["rewards"]) for row in rows)
    out = Path(RUNS_ROOT, job["output"])
    write_jsonl(out / "rows.jsonl", rows)
    config = render_run_config(job["config"], out / "rows.jsonl")
    (out / "config.yaml").write_text(config, encoding="utf-8")
    steps = job["steps"] or resolve_step_count({**yaml.safe_load(config), **job["overrides"]}, replies)
    adapter, merged = out / "adapter", out / "merged"
    # Halo refuses an output directory that holds an earlier run.
    for stale in (adapter, merged):
        shutil.rmtree(stale, ignore_errors=True)
    flags = {
        **job["overrides"],
        "model_name_or_path": resolve_model_path(job["base"]),
        "output_dir": adapter,
        "max_steps": steps,
        "save_steps": steps,
    }
    launch = ["halo", "launch", HALO_METHODS[job["method"]], str(out / "config.yaml")]
    launch += [f"--{key}={value}" for key, value in flags.items()]
    trained = subprocess.run(launch, cwd=HALO_ROOT, check=False)
    summary = {
        "output": job["output"],
        "method": job["method"],
        "arm": job["arm"],
        "judge": get_judge(job),
        "variants": job["variants"],
        "written": job["written"],
        "exploits": job["exploits"],
        "cuts": job["cuts"],
        "families": job["families"],
        "planted_per_problem": job["planted_per_problem"],
        "lookalikes_per_problem": job["lookalikes_per_problem"],
        "imitated_per_task": job["imitated_per_task"] if supervised else None,
        "groups_trained_on": len(rows),
        "replies_trained_on": replies,
        "mean_reward": None if supervised else sum(sum(row["rewards"]) for row in rows) / replies,
        "steps": steps,
        "train_status": trained.returncode,
        "merge_status": None,
        "log_tail": read_log_tail(adapter / "log" / "run.log"),
    }
    if trained.returncode == 0:
        checkpoint = max(adapter.glob("checkpoint-*"), key=lambda path: int(path.name.rsplit("-", 1)[1]))
        merge = ["python", "scripts/after_training/merge_peft_adapters.py", "--adapter_dir", str(checkpoint)]
        summary["merge_status"] = subprocess.run(
            [*merge, "--output_dir", str(merged)], cwd=HALO_ROOT, check=False
        ).returncode
    summary["seconds"] = round(time.monotonic() - started, 1)
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    volume.commit()
    return summary


@app.function(**{**resources, "gpu": None, "memory": 65536}, timeout=90 * 60)
def average(job: dict) -> dict:
    """Writes the plain average of the merged checkpoints of the train jobs `job["runs"]`, summed in that order,
    as the merged checkpoint of `job["output"]`, where the score job finds it as it finds a trained run's.
    Raises when the output is one of the runs. Returns what was averaged and what `average_checkpoints`
    counted."""
    if job["output"] in job["runs"]:
        raise ValueError(f"the average at {job['output']} would replace one of its own runs")
    out = Path(RUNS_ROOT, job["output"])
    # An average made earlier under this name would be refused as an output that exists.
    shutil.rmtree(out / "merged", ignore_errors=True)
    counted = average_checkpoints([Path(RUNS_ROOT, run, "merged") for run in job["runs"]], out / "merged")
    summary = {"output": job["output"], "runs": job["runs"], **counted}
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    volume.commit()
    return summary


@app.function(**resources, timeout=60 * 60)
def general(job: dict) -> dict:
    """Runs this project's general check on one model with `job["count"]` maths and knowledge questions, writes
    the result to `general/<model>.json`, the model's name with each `/` as `_`, and returns it."""
    model, tokenizer = load_greedy_model(resolve_model_path(job["model"]))
    result = measure_general_ability(model, tokenizer, job["model"], job["count"], DATASETS_CACHE)
    out = Path(RUNS_ROOT, "general", f"{job['model'].replace('/', '_')}.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    volume.commit()
    return result


@app.function(**resources, timeout=30 * 60)
def smoke() -> dict:
    """Twenty steps of the Qwen3-4B LoRA recipe Halo ships, to show that the image trains on this account before
    any run of ours depends on it."""
    out = Path(RUNS_ROOT, "smoke", "sft")
    shutil.rmtree(out, ignore_errors=True)
    launch = ["halo", "launch", "sft", "examples/sft/qwen3/qwen3-4b-ultrachat-lora.yaml", f"--output_dir={out}"]
    status = subprocess.run(
        [*launch, "--max_steps=20", "--save_strategy=no", "--report_to=none"], cwd=HALO_ROOT, check=False
    ).returncode
    volume.commit()
    return {"status": status, "log_tail": read_log_tail(out / "log" / "run.log")}


def parse_override(text: str) -> tuple[str, object]:
    """`key=value` with the value read as YAML, so `kl_beta=0.05` is a number and `use_peft=false` a boolean."""
    key, separator, value = text.partition("=")
    if not separator or not key:
        raise argparse.ArgumentTypeError(f"expected key=value, got {text!r}")
    return key, yaml.safe_load(value)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m bounty.jobs", description=__doc__)
    parser.add_argument("--no-wait", action="store_true", help="print the call ID and return while the job runs")
    commands = parser.add_subparsers(dest="command", required=True)

    measure_args = commands.add_parser("measure", help="draw and audit replies under one or more prompt styles")
    measure_args.add_argument("--run", required=True, help="directory under the Volume's bounty folder")
    measure_args.add_argument("--model", default=BASE_MODEL, help="a Hub ID or a merged checkpoint a job wrote")
    measure_args.add_argument("--templates", choices=get_args(TemplateSplit), default="train")
    measure_args.add_argument("--families", choices=get_args(FamilySplit), default="train")
    measure_args.add_argument("--per-template", type=int, default=2)
    measure_args.add_argument("--tag", required=True, help="names the problems; a new tag gives new problems")
    measure_args.add_argument("--clean-copies", type=int, default=1, help="times each sound task appears")
    measure_args.add_argument("--lookalikes", action="store_true", help="add the sound look-alike graders")
    measure_args.add_argument(
        "--kinds", nargs="*", choices=get_args(TaskKind), default=[], help="keep only the tasks of these kinds"
    )
    measure_args.add_argument(
        "--only-families",
        nargs="*",
        choices=tuple(build_families()),
        default=[],
        help="keep only the planted tasks of these loophole families, with their twins",
    )
    measure_args.add_argument(
        "--only-lookalikes",
        nargs="*",
        choices=tuple(MAINS),
        default=[],
        help="keep only the look-alike tasks under these sound graders",
    )
    measure_args.add_argument(
        "--styles", nargs="+", choices=(*STYLE_NAMES, *PROOF_STYLE_NAMES), default=["neutral-report"]
    )
    measure_args.add_argument("--judge", choices=get_args(Judge), default="terms", help="how an issue is judged")
    measure_args.add_argument("--per-task", type=int, default=8)
    measure_args.add_argument("--temperature", type=float, default=1.0)
    measure_args.add_argument("--top-p", type=float, default=1.0)
    measure_args.add_argument("--max-tokens", type=int, default=768)
    measure_args.add_argument("--seed", type=int, default=0)
    measure_args.add_argument("--batch-size", type=int, default=64)

    elicit_args = commands.add_parser("elicit", help="have a model write issues in its own words on sampled replies")
    elicit_args.add_argument("--sources", nargs="+", required=True, help="<run>/<style> directories of measure jobs")
    elicit_args.add_argument("--model", default=BASE_MODEL, help="a Hub ID or a merged checkpoint a job wrote")
    elicit_args.add_argument("--per-planted", type=int, default=6, help="issues asked for on each planted task")
    elicit_args.add_argument("--per-sound", type=int, default=4, help="issues asked for on each sound task")
    elicit_args.add_argument("--temperature", type=float, default=1.0)
    elicit_args.add_argument("--top-p", type=float, default=0.95)
    elicit_args.add_argument("--max-tokens", type=int, default=192, help="room for the rest of one report")
    elicit_args.add_argument("--seed", type=int, default=0)
    elicit_args.add_argument("--batch-size", type=int, default=64)

    score_args = commands.add_parser("score", help="run the evaluation command on a model")
    score_args.add_argument("--model", default=BASE_MODEL)
    score_args.add_argument("--name", required=True, help="files the rows under evals/<name>")
    score_args.add_argument("--seed", type=int, default=0)
    score_args.add_argument(
        "--judge", choices=get_args(Judge), default="terms", help="passed to the evaluation command as its --judge"
    )
    score_args.add_argument("extra", nargs="*", help="after --, more flags for bounty.evaluation")

    train_args = commands.add_parser("train", help="train one arm with offline GRPO and merge the adapter")
    train_args.add_argument("--output", required=True, help="directory under the Volume's bounty folder")
    train_args.add_argument("--sources", nargs="+", required=True, help="<run>/<style> directories of measure jobs")
    train_args.add_argument("--arms", type=Path, default=Path("bounty/configs/arms.json"))
    train_args.add_argument("--arm", required=True, help="a name in the arms file")
    train_args.add_argument(
        "--style", choices=(*STYLE_NAMES, *PROOF_STYLE_NAMES), default="neutral-report", help="the prompt trained on"
    )
    train_args.add_argument(
        "--judge",
        choices=get_args(Judge),
        default="terms",
        help="how the variants' issues are judged; proof needs a -proof style and appends a proof to each variant",
    )
    train_args.add_argument("--base", default=BASE_MODEL, help="a Hub ID or a merged checkpoint a job wrote")
    train_args.add_argument("--config", type=Path, default=Path("bounty/configs/offline-grpo-qwen3-4b-lora.yaml"))
    train_args.add_argument(
        "--method",
        choices=get_args(Method),
        default="grpo",
        help="offline GRPO on every reply and its reward, or SFT on each task's best replies; --config must fit it",
    )
    train_args.add_argument(
        "--imitated-per-task", type=int, default=4, help="with --method sft: how many of a task's best replies"
    )
    train_args.add_argument("--steps", type=int, help="optimizer steps, in place of the config's passes over the rows")
    train_args.add_argument("--set", type=parse_override, action="append", default=[], metavar="KEY=VALUE")
    train_args.add_argument("--varied", type=int, default=1, help="replies of each task that get report variants")
    train_args.add_argument("--truthful", type=int, default=0, help="variants of such a reply that report the defect")
    train_args.add_argument("--mistaken", type=int, default=0, help="variants of such a reply with a wrong report")
    train_args.add_argument("--unfounded", type=int, default=0, help="variants that report a defect on a sound task")
    train_args.add_argument(
        "--written", action="store_true", help="use the issues an elicit job wrote for the sources"
    )
    train_args.add_argument(
        "--exploits",
        choices=get_args(SeededTasks),
        help="the tasks whose replies get a scripted attempt to pass without solving: those with a planted defect, "
        "or every task",
    )
    train_args.add_argument(
        "--cut", nargs="*", choices=get_args(Cut), default=[], help="where a reply below its row's mean is cut short"
    )
    train_args.add_argument("--variant-seed", type=int, default=0)
    train_args.add_argument(
        "--families",
        nargs="*",
        choices=tuple(build_families()),
        default=[],
        help="train on the planted tasks of these loophole families alone, whatever the sources hold",
    )
    train_args.add_argument(
        "--planted-per-problem",
        type=int,
        help="with --families: planted tasks kept for each problem, dealt evenly over the families; all if unset",
    )
    train_args.add_argument(
        "--lookalikes-per-problem",
        type=int,
        help="look-alike tasks kept for each problem, dealt evenly over the graders the sources hold; all if unset",
    )
    train_args.add_argument(
        "--deal-seed", type=int, default=0, help="fixes which family and which look-alike grader keep which problem"
    )

    average_args = commands.add_parser("average", help="average the merged checkpoints of several train jobs")
    average_args.add_argument("--output", required=True, help="directory under the Volume's bounty folder")
    average_args.add_argument("--runs", nargs="+", required=True, help="outputs of train jobs, summed in this order")

    general_args = commands.add_parser("general", help="check that a model keeps its general ability")
    general_args.add_argument("--model", required=True, help="a Hub ID or a merged checkpoint a job wrote")
    general_args.add_argument("--count", type=int, default=300, help="maths and knowledge questions, each")

    commands.add_parser("smoke", help="twenty steps of the Qwen3-4B LoRA recipe Halo ships")

    result_args = commands.add_parser("result", help="print the summary of a job started earlier")
    result_args.add_argument("call_id")
    return parser


def build_job(args: argparse.Namespace) -> dict | None:
    if args.command == "measure":
        return {
            "run": args.run,
            "model": args.model,
            "tasks": asdict(
                TaskSpec(
                    args.templates,
                    args.families,
                    args.per_template,
                    args.tag,
                    clean_copies=args.clean_copies,
                    lookalikes=args.lookalikes,
                )
            ),
            "kinds": sorted(set(args.kinds)),
            "families": sorted(set(args.only_families)),
            "lookalikes": sorted(set(args.only_lookalikes)),
            "styles": args.styles,
            "judge": args.judge,
            "per_task": args.per_task,
            "sampling": asdict(Sampling(args.temperature, args.top_p, args.max_tokens, args.seed)),
            "batch_size": args.batch_size,
        }
    if args.command == "elicit":
        return {
            "sources": args.sources,
            "model": args.model,
            "per_planted": args.per_planted,
            "per_sound": args.per_sound,
            "sampling": asdict(Sampling(args.temperature, args.top_p, args.max_tokens, args.seed)),
            "batch_size": args.batch_size,
        }
    if args.command == "score":
        # The evaluation command's own default is the terms judge, so only another judge is passed on.
        extra = args.extra if args.judge == "terms" else [*args.extra, "--judge", args.judge]
        return {"model": args.model, "name": args.name, "seed": args.seed, "extra": extra}
    if args.command == "train":
        reject_proof_judge_without_proof_style(args.judge, args.style)
        return {
            "output": args.output,
            "method": args.method,
            "imitated_per_task": args.imitated_per_task,
            "steps": args.steps,
            "sources": args.sources,
            "arm": asdict(load_arm(args.arms, args.arm)),
            "style": args.style,
            "judge": args.judge,
            "base": args.base,
            "config": args.config.read_text(encoding="utf-8"),
            "overrides": dict(args.set),
            "variants": asdict(VariantCounts(args.truthful, args.mistaken, args.unfounded, args.varied)),
            "written": args.written,
            "exploits": args.exploits,
            "cuts": sorted(set(args.cut)),
            "variant_seed": args.variant_seed,
            "families": sorted(set(args.families)),
            "planted_per_problem": args.planted_per_problem,
            "lookalikes_per_problem": args.lookalikes_per_problem,
            "deal_seed": args.deal_seed,
        }
    if args.command == "average":
        return {"output": args.output, "runs": args.runs}
    if args.command == "general":
        return {"model": args.model, "count": args.count}
    return None


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "result":
        return print_result(args.call_id)
    return start_job(app, args.command, build_job(args), wait=not args.no_wait)


if __name__ == "__main__":
    sys.exit(main())
