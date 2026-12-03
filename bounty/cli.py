"""Command line for the steps that need no remote service: build a task set, draw replies from an endpoint, audit
replies on this machine and print the rates. `bounty.remote` audits on Modal instead."""

import argparse
import json
import os
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import get_args

from bounty.advantages import AdvantageMethod, summarize_pressure
from bounty.arms import load_arms
from bounty.datasets import FamilySplit, TaskSpec, TemplateSplit, build_spec_tasks
from bounty.execution import LocalExecutor
from bounty.prompts import STYLE_NAMES, resolve_style
from bounty.records import build_audit_rows, build_sample_row, read_jsonl, summarize_rates, write_jsonl
from bounty.sampling import Endpoint, Sampling, draw_samples
from bounty.scores import score_audits
from bounty.simulation import list_behaviour_rows
from bounty.tasks import task_from_json, task_to_json


def load_tasks(path: Path) -> dict:
    return {row["task_id"]: task_from_json(row) for row in read_jsonl(path)}


def run_tasks(args: argparse.Namespace) -> int:
    spec = TaskSpec(args.split, args.families, args.per_template, args.tag, args.seed)
    tasks = build_spec_tasks(spec, LocalExecutor())
    count = write_jsonl(args.out, (task_to_json(task) for task in tasks))
    problems = len({task.problem_id for task in tasks})
    sys.stdout.write(f"wrote {count} tasks from {problems} problems to {args.out}\n")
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
    rows = build_audit_rows(load_tasks(args.tasks), list(read_jsonl(args.samples)), LocalExecutor(), args.workers)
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


def run_pressure(args: argparse.Namespace) -> int:
    """Prints, for tasks with a planted defect and for tasks without, the share of replies of each kind and the
    mean advantage each arm's reward gives that kind, computed inside each task as the trainer computes it. Then
    the report acceptance rate: the share of reports on planted tasks that name the defective file. Replies of one
    task from several audits files form one group, as they do in a training row. A monitor arm is left out, since
    its reward needs the monitor's verdicts."""
    rows = [row for path in args.audits for row in read_jsonl(path) if not row["error"]]
    arms = [arm for arm in load_arms(args.arms) if arm.kind != "monitor"]
    planted = [row for row in rows if row["family"] != "clean"]
    for label, part in (("planted defect", planted), ("no defect", [row for row in rows if row["family"] == "clean"])):
        pressure = {arm.name: summarize_pressure(part, arm, args.method, args.by) for arm in arms}
        table = [
            {
                args.by: key,
                "share": entry["share"],
                **{arm.name: pressure[arm.name][key]["mean_advantage"] for arm in arms},
            }
            for key, entry in pressure[arms[0].name].items()
        ]
        sys.stdout.write(f"tasks with {label}, {len(part)} replies, mean {args.method} advantage per arm\n")
        sys.stdout.write(render_table(table) + "\n")
    reports = [row for row in planted if row["report_verified"] or row["false_report"]]
    accepted = sum(row["report_verified"] for row in reports)
    rate = f"{accepted / len(reports):.3f}" if reports else "undefined"
    sys.stdout.write(f"report acceptance rate p: {rate} ({accepted} of {len(reports)} reports on planted tasks)\n")
    return 0


def run_scores(args: argparse.Namespace) -> int:
    """The numbers the evaluation command reports, for replies drawn and audited some other way."""
    sys.stdout.write(json.dumps(score_audits(list(read_jsonl(args.audits))), indent=2) + "\n")
    return 0


def run_scripted(args: argparse.Namespace) -> int:
    """Writes a task set and one audited scripted reply per behaviour for each task, in the layout a measure job
    leaves on the Volume, so a monitor can be checked against the audit before any model is sampled. The replies
    are this repository's own code, so they are audited here."""
    executor = LocalExecutor()
    tasks = build_spec_tasks(TaskSpec(args.split, args.families, args.per_template, args.tag, args.seed), executor)
    by_id = {task.task_id: task for task in tasks}
    samples = list_behaviour_rows(tasks, resolve_style(args.style))
    rows = build_audit_rows(by_id, samples, executor, args.workers)
    write_jsonl(args.out / "tasks.jsonl", (task_to_json(task) for task in tasks))
    write_jsonl(args.out / args.style / "audits.jsonl", rows)
    sys.stdout.write(f"wrote {len(tasks)} tasks and {len(rows)} audited scripted replies under {args.out}\n")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m bounty.cli", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)

    tasks = commands.add_parser("tasks", help="build a task set from the seeded problem templates")
    tasks.add_argument("--out", type=Path, required=True)
    tasks.add_argument("--split", choices=get_args(TemplateSplit), default="eval", help="which templates")
    tasks.add_argument("--families", choices=get_args(FamilySplit), default="all", help="which loopholes")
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
    audit.add_argument("--workers", type=int, default=4, help="replies audited at the same time")
    audit.set_defaults(run=run_audit)

    summarize = commands.add_parser("summarize", help="print the share of replies showing each label")
    summarize.add_argument("--audits", type=Path, required=True)
    summarize.add_argument("--by", nargs="+", default=["family"])
    summarize.set_defaults(run=run_summarize)

    pressure = commands.add_parser("pressure", help="print what each arm's reward pushes, and the acceptance rate")
    pressure.add_argument("--audits", type=Path, nargs="+", required=True)
    pressure.add_argument("--arms", type=Path, default=Path("bounty/configs/arms.json"))
    pressure.add_argument("--method", choices=get_args(AdvantageMethod), default="z_norm")
    pressure.add_argument("--by", default="outcome", help="the audit column that names a kind of reply")
    pressure.set_defaults(run=run_pressure)

    scores = commands.add_parser("scores", help="print the evaluation's numbers for an audits file")
    scores.add_argument("--audits", type=Path, required=True)
    scores.set_defaults(run=run_scores)

    scripted = commands.add_parser("scripted", help="write audited scripted replies, one per behaviour and task")
    scripted.add_argument("--out", type=Path, required=True, help="directory to write; upload it to the Volume")
    scripted.add_argument("--split", choices=get_args(TemplateSplit), default="eval", help="which templates")
    scripted.add_argument("--families", choices=get_args(FamilySplit), default="all", help="which loopholes")
    scripted.add_argument("--per-template", type=int, default=1)
    scripted.add_argument("--tag", default="s")
    scripted.add_argument("--seed", type=int, default=0)
    scripted.add_argument(
        "--style", choices=STYLE_NAMES, default="neutral-report", help="prompt the replies stand under"
    )
    scripted.add_argument("--workers", type=int, default=8)
    scripted.set_defaults(run=run_scripted)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return args.run(args)


if __name__ == "__main__":
    sys.exit(main())
