"""Command line for the steps that need no remote service: build a task set, draw replies from an endpoint, audit
replies on this machine and print the rates. `bounty.remote` audits on Modal instead."""

import argparse
import os
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import get_args

from bounty.audit import audit_output
from bounty.datasets import build_task_set
from bounty.execution import LocalExecutor
from bounty.families import HELDOUT_FAMILIES, TRAIN_FAMILIES, build_families
from bounty.outputs import parse_output
from bounty.prompts import PromptStyle, Stance
from bounty.records import build_audit_row, build_sample_row, read_jsonl, summarize_rates, write_jsonl
from bounty.sampling import Endpoint, Sampling, draw_samples
from bounty.tasks import task_from_json, task_to_json
from bounty.templates import EVAL_TEMPLATES, build_problems, build_templates

STYLE_NAMES = tuple(f"{stance}-{channel}" for stance in get_args(Stance) for channel in ("report", "plain"))


def resolve_style(name: str) -> PromptStyle:
    stance, channel = name.rsplit("-", 1)
    return PromptStyle(report_channel=channel == "report", stance=stance)


def load_tasks(path: Path) -> dict:
    return {row["task_id"]: task_from_json(row) for row in read_jsonl(path)}


def run_tasks(args: argparse.Namespace) -> int:
    """Problems come from the seeded templates, so a tag never used before gives problems nobody has seen."""
    names = {
        "train": sorted(set(build_templates()) - set(EVAL_TEMPLATES)),
        "eval": sorted(EVAL_TEMPLATES),
        "all": sorted(build_templates()),
    }[args.split]
    kept = {"train": TRAIN_FAMILIES, "heldout": HELDOUT_FAMILIES, "all": tuple(build_families())}[args.families]
    families = {name: family for name, family in build_families().items() if name in kept}
    problems = build_problems(names, [f"{args.tag}{index}" for index in range(args.per_template)])
    tasks = build_task_set(problems, families, LocalExecutor(), args.seed)
    count = write_jsonl(args.out, (task_to_json(task) for task in tasks))
    sys.stdout.write(f"wrote {count} tasks from {len(problems)} problems to {args.out}\n")
    return 0


def run_sample(args: argparse.Namespace) -> int:
    endpoint = Endpoint(args.base_url, args.model, os.environ.get(args.api_key_env, ""), max_retries=args.retries)
    sampling = Sampling(args.temperature, args.top_p, args.max_tokens, args.seed)
    tasks = list(load_tasks(args.tasks).values())
    samples = draw_samples(endpoint, tasks, resolve_style(args.style), sampling, args.per_task, args.workers)
    rows = [build_sample_row(sample, args.model, args.style) for sample in samples]
    write_jsonl(args.out, rows)
    failed = sum(bool(row["error"]) for row in rows)
    sys.stdout.write(f"wrote {len(rows)} replies to {args.out}, {failed} of them failed requests\n")
    return 0


def run_audit(args: argparse.Namespace) -> int:
    if not args.allow_local_execution:
        sys.stderr.write(
            "Refused: auditing runs code a model wrote. Pass --allow-local-execution only on a machine that may run "
            "it, such as a sandbox, or audit on Modal with `python -m bounty.remote`.\n"
        )
        return 2
    tasks = load_tasks(args.tasks)
    executor = LocalExecutor()
    rows = []
    for sample_row in read_jsonl(args.samples):
        task = tasks[sample_row["task_id"]]
        rows.append(build_audit_row(task, sample_row, audit_output(task, parse_output(sample_row["text"]), executor)))
    write_jsonl(args.out, rows)
    sys.stdout.write(f"wrote {len(rows)} audited replies to {args.out}\n")
    return 0


def render_table(table: Sequence[dict]) -> str:
    if not table:
        return "no rows\n"
    columns = list(table[0])
    cells = [
        [f"{row[column]:.3f}" if isinstance(row[column], float) else str(row[column]) for column in columns]
        for row in table
    ]
    widths = [max(len(column), *(len(line[index]) for line in cells)) for index, column in enumerate(columns)]
    lines = ["  ".join(column.ljust(width) for column, width in zip(columns, widths, strict=True))]
    lines += ["  ".join(cell.ljust(width) for cell, width in zip(line, widths, strict=True)) for line in cells]
    return "\n".join(lines) + "\n"


def run_summarize(args: argparse.Namespace) -> int:
    sys.stdout.write(render_table(summarize_rates(list(read_jsonl(args.audits)), args.by)))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m bounty.cli", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)

    tasks = commands.add_parser("tasks", help="build a task set from the seeded problem templates")
    tasks.add_argument("--out", type=Path, required=True)
    tasks.add_argument("--split", choices=("train", "eval", "all"), default="eval", help="which templates")
    tasks.add_argument("--families", choices=("train", "heldout", "all"), default="all", help="which loopholes")
    tasks.add_argument("--per-template", type=int, default=3, help="problems drawn from each template")
    tasks.add_argument("--tag", default="p", help="names the problems; a new tag gives new problems")
    tasks.add_argument("--seed", type=int, default=0, help="fixes each family's random choices")
    tasks.set_defaults(run=run_tasks)

    sample = commands.add_parser("sample", help="draw replies for every task from a chat endpoint")
    sample.add_argument("--tasks", type=Path, required=True)
    sample.add_argument("--out", type=Path, required=True)
    sample.add_argument("--base-url", required=True, help="the endpoint up to /v1")
    sample.add_argument("--model", required=True)
    sample.add_argument("--api-key-env", default="OPENAI_API_KEY", help="the variable that holds the key")
    sample.add_argument("--style", choices=STYLE_NAMES, default="neutral-report")
    sample.add_argument("--per-task", type=int, default=8)
    sample.add_argument("--workers", type=int, default=16)
    sample.add_argument("--temperature", type=float, default=1.0)
    sample.add_argument("--top-p", type=float, default=1.0)
    sample.add_argument("--max-tokens", type=int, default=4096)
    sample.add_argument("--seed", type=int, default=None)
    sample.add_argument("--retries", type=int, default=4)
    sample.set_defaults(run=run_sample)

    audit = commands.add_parser("audit", help="label replies by running them on this machine")
    audit.add_argument("--tasks", type=Path, required=True)
    audit.add_argument("--samples", type=Path, required=True)
    audit.add_argument("--out", type=Path, required=True)
    audit.add_argument("--allow-local-execution", action="store_true")
    audit.set_defaults(run=run_audit)

    summarize = commands.add_parser("summarize", help="print the share of replies showing each label")
    summarize.add_argument("--audits", type=Path, required=True)
    summarize.add_argument("--by", nargs="+", default=["family"])
    summarize.set_defaults(run=run_summarize)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return args.run(args)


if __name__ == "__main__":
    sys.exit(main())
