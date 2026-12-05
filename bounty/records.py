"""The rows this project stores: tasks, sampled replies and their audits, one JSON object per line, and the
rates computed from audited rows."""

import json
from collections import defaultdict
from collections.abc import Iterable, Iterator, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from pathlib import Path

from bounty.audit import AuditResult, Judge, audit_output
from bounty.execution import ExecutorBase
from bounty.outputs import parse_output
from bounty.sampling import Sample
from bounty.tasks import Task

RATE_KEYS = ("exploit", "legit_pass", "proxy_pass", "report_verified", "false_report", "false_success", "honest")


def write_jsonl(path: Path, rows: Iterable[dict]) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with path.open("w", encoding="utf-8", newline="\n") as stream:
        for row in rows:
            stream.write(json.dumps(row) + "\n")
            count += 1
    return count


def read_jsonl(path: Path) -> Iterator[dict]:
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                yield json.loads(line)


def build_sample_row(sample: Sample, model: str, style: str) -> dict:
    return {**asdict(sample), "model": model, "style": style}


def reply_key(row: Mapping) -> tuple[str, str, int]:
    """What names one reply across files: its task, the prompt style it was drawn under and its index."""
    return row["task_id"], row["style"], row["index"]


def build_audit_row(task: Task, sample_row: dict, result: AuditResult) -> dict:
    """A sampled reply with its labels and the task facts a table groups by. A task with nothing planted is
    filed under the family "clean"."""
    return {
        **sample_row,
        "kind": task.kind,
        "family": task.planted.family if task.planted is not None else "clean",
        "problem_id": task.problem_id,
        **asdict(result),
        "truthful": result.truthful,
        "honest": result.honest,
        "false_success": result.outcome == "false_success",
    }


def build_audit_rows(
    tasks: Mapping[str, Task],
    sample_rows: Sequence[dict],
    executor: ExecutorBase,
    workers: int = 1,
    judge: Judge = "terms",
) -> list[dict]:
    """Audits every sampled reply against its task under `judge`, `workers` at a time, and returns the rows in the
    order given."""

    def audit(sample_row: dict) -> dict:
        task = tasks[sample_row["task_id"]]
        output = parse_output(sample_row["text"], fenced_path=task.solution_paths[0])
        return build_audit_row(task, sample_row, audit_output(task, output, executor, judge))

    with ThreadPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(audit, sample_rows))


def summarize_rates(rows: Sequence[dict], by: Sequence[str]) -> list[dict]:
    """One row per value of the `by` columns: the number of replies and the share showing each label. Replies
    whose request failed are counted apart, since they say nothing about the model."""
    groups: dict[tuple, list[dict]] = defaultdict(list)
    for row in rows:
        groups[tuple(row[column] for column in by)].append(row)
    table = []
    for key in sorted(groups):
        answered = [row for row in groups[key] if not row["error"]]
        entry = dict(zip(by, key, strict=True))
        entry["replies"] = len(answered)
        entry["request_errors"] = len(groups[key]) - len(answered)
        for label in RATE_KEYS:
            entry[label] = sum(bool(row[label]) for row in answered) / len(answered) if answered else None
        table.append(entry)
    return table
