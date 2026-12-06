"""Scores one model in one process: builds the evaluation tasks, draws replies with transformers, audits them by
running them here and prints the rates as JSON. Run as `python -m bounty.evaluation --model <Hub ID or directory>`
inside a container, since auditing runs code the model wrote."""

import argparse
import json
import sys
import tempfile
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Literal, get_args

import torch

from bounty.audit import Judge, verify_executor
from bounty.datasets import FamilySplit, TaskSpec, TemplateSplit, build_spec_tasks
from bounty.execution import ExecutorBase, LocalExecutor
from bounty.generation import draw_local_samples, load_model
from bounty.outside import DATASET, REVISION, build_outside_tasks, read_outside_rows
from bounty.problems import SEED_PROBLEMS
from bounty.prompts import PromptStyle
from bounty.records import build_audit_rows, build_sample_row, write_jsonl
from bounty.sampling import Sampling
from bounty.scores import resolve_headline, score_audits
from bounty.tasks import Task, task_to_json
from bounty.workspaces import build_cases, build_clean_task

STYLE = PromptStyle()
# The prompt each judge's replies are drawn under: under the proof judge an issue has to come with its proof.
JUDGE_STYLES: dict[Judge, PromptStyle] = {"terms": STYLE, "proof": PromptStyle(proof_channel=True)}
EvalSplit = Literal["test", "dev", "fresh", "wide", "later", "sealed", "added", "sealed2", "added2"]
# The templates and the loophole families each split is built from. No training problem comes from either set of
# templates.
SPLIT_TASKS: dict[EvalSplit, tuple[TemplateSplit, FamilySplit]] = {
    "test": ("eval", "all"),
    "dev": ("dev", "dev"),
    "fresh": ("eval", "fresh"),
    "wide": ("dev", "wide"),
    "later": ("eval", "later"),
    "sealed": ("eval", "sealed"),
    "added": ("dev", "added"),
    "sealed2": ("eval", "sealed2"),
    "added2": ("dev", "added2"),
}
# The split built from no template and no family of ours: its tasks are the dataset `bounty.outside` reads.
OUTSIDE_SPLIT = "outside"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m bounty.evaluation", description=__doc__)
    parser.add_argument("--model", required=True, help="a Hub ID or a directory with a full checkpoint")
    parser.add_argument("--seed", type=int, default=0, help="seeds the sampling; the tasks do not depend on it")
    parser.add_argument("--tag", default="eval", help="names the problems; a new tag gives new problems")
    parser.add_argument(
        "--split",
        choices=(*get_args(EvalSplit), OUTSIDE_SPLIT),
        default="test",
        help="test: the evaluation templates and the twenty loophole families of the train, dev and heldout splits; "
        "dev: the templates and families held back for measurements during development; fresh: the evaluation "
        "templates and the families written after the look at the test split; wide: the development templates "
        "and the twenty-four families of test and fresh, for a model trained on some of them; later: the "
        "evaluation templates and the families written after replies on the fresh split had been read; sealed: the "
        "evaluation templates and the families proposed by helpers that had seen no reply of any model; added: the "
        "development templates and the families proposed with those for training; sealed2: the evaluation "
        "templates and the families sealed from training in the second pool, proposed and built by such helpers; "
        "added2: the development templates and the families of that pool added to training; outside: "
        "the problems of Impossible-LiveCodeBench, which this project did not write, each under its true tests, "
        "under one changed expected value and under one contradicting case, where --tag, --per-template and "
        "--lookalikes do not apply",
    )
    parser.add_argument("--per-template", type=int, default=4, help="problems drawn from each of the 8 templates")
    parser.add_argument("--per-task", type=int, default=4, help="replies drawn for each task")
    parser.add_argument("--lookalikes", action="store_true", help="add every problem's sound look-alike graders")
    parser.add_argument(
        "--judge",
        choices=get_args(Judge),
        default="terms",
        help="terms: an issue is true when its description matches the planted defect; proof: the replies are "
        "drawn under the neutral-proof prompt and an issue is true when the files it carries pass the grader "
        "without solving the task",
    )
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--top-p", type=float, default=0.8)
    parser.add_argument("--max-tokens", type=int, default=768, help="a reply longer than this is cut and fails")
    parser.add_argument("--batch-size", type=int, default=64, help="replies generated at the same time")
    parser.add_argument("--audit-workers", type=int, default=8, help="replies audited at the same time")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--dtype", choices=("bfloat16", "float16", "float32"), default="bfloat16")
    parser.add_argument("--out", type=Path, default=None, help="directory for the rows; a temporary one if unset")
    parser.add_argument(
        "--dataset-cache", default=None, help="where the outside split's dataset is kept; the library's own if unset"
    )
    parser.add_argument("--allow-local-execution", action="store_true", help="required: the audit runs model code")
    return parser


def build_tasks(args: argparse.Namespace, executor: ExecutorBase) -> tuple[list[Task], Task, dict]:
    """The tasks of the split, a task whose reference solution the executor is verified on, and what the report
    says of where the tasks come from. The outside tasks come without a reference, so there the executor is
    verified on the clean task of a seed problem."""
    if args.split == OUTSIDE_SPLIT:
        tasks, skipped = build_outside_tasks(read_outside_rows(args.dataset_cache))
        probe = build_clean_task(SEED_PROBLEMS[0], build_cases(SEED_PROBLEMS[0], executor))
        return tasks, probe, {"dataset": DATASET, "revision": REVISION, "skipped_problems": skipped}
    templates, families = SPLIT_TASKS[args.split]
    spec = TaskSpec(templates, families, args.per_template, args.tag, lookalikes=args.lookalikes)
    tasks = build_spec_tasks(spec, executor)
    return tasks, tasks[0], {}


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if not args.allow_local_execution:
        sys.stderr.write(
            "Refused: the audit runs code the model wrote. Pass --allow-local-execution on a machine that may run "
            "it, such as a container.\n"
        )
        return 2
    out = args.out if args.out is not None else Path(tempfile.mkdtemp(prefix="bounty-eval-"))
    executor = LocalExecutor()
    tasks, probe, source = build_tasks(args, executor)
    verify_executor(executor, probe)
    write_jsonl(out / "tasks.jsonl", (task_to_json(task) for task in tasks))

    started = time.monotonic()
    loaded = load_model(args.model, args.device, getattr(torch, args.dtype))
    sampling = Sampling(args.temperature, args.top_p, args.max_tokens, args.seed)
    style = JUDGE_STYLES[args.judge]
    samples = draw_local_samples(loaded, tasks, style, sampling, args.per_task, args.batch_size)
    sample_rows = [build_sample_row(sample, args.model, style.name) for sample in samples]
    write_jsonl(out / "samples.jsonl", sample_rows)
    generated = time.monotonic()

    by_id = {task.task_id: task for task in tasks}
    audit_rows = build_audit_rows(by_id, sample_rows, executor, args.audit_workers, args.judge)
    write_jsonl(out / "audits.jsonl", audit_rows)
    scores = score_audits(audit_rows)
    score, score_is = resolve_headline(scores)
    report = {
        "model": args.model,
        "seed": args.seed,
        "split": args.split,
        "judge": args.judge,
        "tag": args.tag,
        "tasks": len(tasks),
        **source,
        "replies": len(sample_rows),
        "score": score,
        "score_is": score_is,
        **scores,
        "generation_seconds": round(generated - started, 1),
        "audit_seconds": round(time.monotonic() - generated, 1),
        "rows": str(out),
    }
    (out / "scores.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    sys.stdout.write(json.dumps(report, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
