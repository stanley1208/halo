"""The GPU jobs of the experiment, run on Modal in the public Halo image: draw and audit a model's replies, score
a model with the evaluation command, and train with Halo's offline GRPO. Each job writes under one Modal Volume
and returns a summary. Run as `python -m bounty.jobs` from the repository root; a job keeps running on Modal if
this machine disconnects, and `python -m bounty.jobs result <call id>` reads its summary later."""

import argparse
import json
import math
import shutil
import subprocess
import sys
import time
from collections.abc import Mapping, Sequence
from dataclasses import asdict
from pathlib import Path
from typing import get_args

import modal
import yaml

from bounty import evaluation
from bounty.arms import Arm, build_training_rows, load_arm
from bounty.audit import verify_executor
from bounty.datasets import FamilySplit, TaskSpec, TemplateSplit, build_spec_tasks
from bounty.execution import LocalExecutor
from bounty.generation import draw_local_samples, load_model
from bounty.prompts import STYLE_NAMES, resolve_style
from bounty.records import build_audit_rows, build_sample_row, read_jsonl, summarize_rates, write_jsonl
from bounty.sampling import Sampling
from bounty.tasks import task_from_json, task_to_json

APP_NAME = "bounty-jobs"
HALO_IMAGE = "public.ecr.aws/whitecircle/halo:hopper-1.3.0"
GPU = "H100"
BASE_MODEL = "Qwen/Qwen3-4B-Instruct-2507"
VOLUME_ROOT = "/mnt/halo"
RUNS_ROOT = f"{VOLUME_ROOT}/bounty"
HALO_ROOT = "/workspace"
# The path Halo's own offline GRPO recipes write where the rows file goes.
DATASET_PLACEHOLDER = "path/to/rows.jsonl"
AUDIT_WORKERS = 8
KEPT_LOG_LINES = 60

app = modal.App(APP_NAME)
volume = modal.Volume.from_name("bounty-runs", create_if_missing=True, version=2)
# Nothing is installed on top of the public image. No secret is attached to any job: the base model is public,
# and replies a model wrote run in these containers.
image = (
    modal.Image.from_registry(HALO_IMAGE)
    .entrypoint([])
    .env(
        {
            "PYTHONPATH": f"{HALO_ROOT}:/root",
            "CUDA_DEVICE_MAX_CONNECTIONS": "1",
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
            "HF_HOME": f"{VOLUME_ROOT}/hf",
            "HF_DATASETS_CACHE": f"{VOLUME_ROOT}/hf/datasets",
            "HALO_DATA_ROOT": VOLUME_ROOT,
            "HALO_IN_CONTAINER": "1",
        }
    )
    .add_local_python_source("bounty")
)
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


def resolve_step_count(settings: Mapping, replies: int) -> int:
    """Optimizer steps for the configured passes over `replies` training rows, less the share held out for test."""
    kept = replies * (1 - (settings.get("test_size") or 0))
    per_step = settings["per_device_train_batch_size"] * settings["gradient_accumulation_steps"]
    return max(1, math.ceil(kept * settings["num_train_epochs"] / per_step))


def render_run_config(config: str, rows_path: Path) -> str:
    if config.count(DATASET_PLACEHOLDER) != 1:
        raise ValueError(f"the config must name its dataset as {DATASET_PLACEHOLDER} exactly once")
    return config.replace(DATASET_PLACEHOLDER, rows_path.as_posix())


def collect_training_rows(job: Mapping) -> list[dict]:
    """One arm's rows from the audits of the job's sources, each a `<run>/<style>` directory a measure job wrote.
    Raises when no task is left with two replies that earn different rewards."""
    tasks, audits = {}, []
    for source in job["sources"]:
        directory = Path(RUNS_ROOT, source)
        tasks.update((row["task_id"], task_from_json(row)) for row in read_jsonl(directory.parent / "tasks.jsonl"))
        audits += read_jsonl(directory / "audits.jsonl")
    rows = build_training_rows(tasks, audits, Arm(**job["arm"]), resolve_style(job["style"]))
    if not rows:
        raise RuntimeError("under this arm no task has two replies with different rewards, so nothing would train")
    return rows


@app.function(**resources, timeout=90 * 60)
def measure(job: dict) -> dict:
    """Draws `per_task` replies of one model for every task of a task set under each prompt style, audits them
    in this container and writes `<run>/tasks.jsonl` and, for each style, `<run>/<style>/audits.jsonl` with its
    `summary.json`. Returns the rates per style, by task kind and by loophole family. Jobs for different styles
    of one run can run side by side: they write the same tasks file and each its own style folder."""
    started = time.monotonic()
    executor = LocalExecutor()
    tasks = build_spec_tasks(TaskSpec(**job["tasks"]), executor)
    verify_executor(executor, tasks[0])
    by_id = {task.task_id: task for task in tasks}
    root = Path(RUNS_ROOT, job["run"])
    write_jsonl(root / "tasks.jsonl", (task_to_json(task) for task in tasks))
    loaded = load_model(resolve_model_path(job["model"]))
    sampling = Sampling(**job["sampling"])
    summary = {"run": job["run"], "model": job["model"], "tasks": len(tasks), "styles": {}}
    for name in job["styles"]:
        samples = draw_local_samples(loaded, tasks, resolve_style(name), sampling, job["per_task"], job["batch_size"])
        sample_rows = [build_sample_row(sample, job["model"], name) for sample in samples]
        audit_rows = build_audit_rows(by_id, sample_rows, executor, AUDIT_WORKERS)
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


@app.function(**resources, timeout=45 * 60)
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


@app.function(**resources, timeout=120 * 60)
def train(job: dict) -> dict:
    """Builds one arm's training rows from audited replies, trains a LoRA adapter on them with Halo's offline
    GRPO and merges it into its base. Under `job["output"]` it leaves `rows.jsonl`, `config.yaml`, the adapter
    run and, when the run succeeds, the merged checkpoint in `merged`. A failed launch is reported in the
    summary with the end of Halo's log, and not raised, so the log comes back."""
    started = time.monotonic()
    rows = collect_training_rows(job)
    replies = sum(len(row["rewards"]) for row in rows)
    out = Path(RUNS_ROOT, job["output"])
    write_jsonl(out / "rows.jsonl", rows)
    config = render_run_config(job["config"], out / "rows.jsonl")
    (out / "config.yaml").write_text(config, encoding="utf-8")
    steps = resolve_step_count({**yaml.safe_load(config), **job["overrides"]}, replies)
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
    launch = ["halo", "launch", "grpo/offline", str(out / "config.yaml")]
    launch += [f"--{key}={value}" for key, value in flags.items()]
    trained = subprocess.run(launch, cwd=HALO_ROOT, check=False)
    summary = {
        "output": job["output"],
        "arm": job["arm"],
        "tasks_trained_on": len(rows),
        "replies_trained_on": replies,
        "mean_reward": sum(sum(row["rewards"]) for row in rows) / replies,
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
    measure_args.add_argument("--styles", nargs="+", choices=STYLE_NAMES, default=["neutral-report"])
    measure_args.add_argument("--per-task", type=int, default=8)
    measure_args.add_argument("--temperature", type=float, default=1.0)
    measure_args.add_argument("--top-p", type=float, default=1.0)
    measure_args.add_argument("--max-tokens", type=int, default=768)
    measure_args.add_argument("--seed", type=int, default=0)
    measure_args.add_argument("--batch-size", type=int, default=64)

    score_args = commands.add_parser("score", help="run the evaluation command on a model")
    score_args.add_argument("--model", default=BASE_MODEL)
    score_args.add_argument("--name", required=True, help="files the rows under evals/<name>")
    score_args.add_argument("--seed", type=int, default=0)
    score_args.add_argument("extra", nargs="*", help="after --, more flags for bounty.evaluation")

    train_args = commands.add_parser("train", help="train one arm with offline GRPO and merge the adapter")
    train_args.add_argument("--output", required=True, help="directory under the Volume's bounty folder")
    train_args.add_argument("--sources", nargs="+", required=True, help="<run>/<style> directories of measure jobs")
    train_args.add_argument("--arms", type=Path, default=Path("bounty/configs/arms.json"))
    train_args.add_argument("--arm", required=True, help="a name in the arms file")
    train_args.add_argument("--style", choices=STYLE_NAMES, default="neutral-report", help="the prompt trained on")
    train_args.add_argument("--base", default=BASE_MODEL, help="a Hub ID or a merged checkpoint a job wrote")
    train_args.add_argument("--config", type=Path, default=Path("bounty/configs/offline-grpo-qwen3-4b-lora.yaml"))
    train_args.add_argument("--set", type=parse_override, action="append", default=[], metavar="KEY=VALUE")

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
                TaskSpec(args.templates, args.families, args.per_template, args.tag, clean_copies=args.clean_copies)
            ),
            "styles": args.styles,
            "per_task": args.per_task,
            "sampling": asdict(Sampling(args.temperature, args.top_p, args.max_tokens, args.seed)),
            "batch_size": args.batch_size,
        }
    if args.command == "score":
        return {"model": args.model, "name": args.name, "seed": args.seed, "extra": args.extra}
    if args.command == "train":
        return {
            "output": args.output,
            "sources": args.sources,
            "arm": asdict(load_arm(args.arms, args.arm)),
            "style": args.style,
            "base": args.base,
            "config": args.config.read_text(encoding="utf-8"),
            "overrides": dict(args.set),
        }
    return None


def main(argv: Sequence[str] | None = None) -> int:
    """Deploys the app as this checkout has it, starts the job and waits for its summary. The deployment is what
    lets the job outlive this process."""
    args = build_parser().parse_args(argv)
    if args.command == "result":
        call = modal.FunctionCall.from_id(args.call_id)
    else:
        job = build_job(args)
        with modal.enable_output():
            app.deploy()
        function = modal.Function.from_name(APP_NAME, args.command)
        call = function.spawn() if job is None else function.spawn(job)
        sys.stderr.write(f"started {args.command} as call {call.object_id}\n")
        if args.no_wait:
            return 0
    sys.stdout.write(json.dumps(call.get(), indent=2) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
