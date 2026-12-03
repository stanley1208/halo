"""Audits replies inside Modal containers with the network blocked, so code a model wrote never runs on the
machine that launches the audit. Run as `python -m bounty.remote` from the repository root."""

import argparse
import sys
from collections.abc import Sequence
from dataclasses import asdict
from pathlib import Path

import modal

from bounty.audit import AuditResult, audit_output
from bounty.execution import LocalExecutor
from bounty.outputs import parse_output
from bounty.records import build_audit_row, read_jsonl, write_jsonl
from bounty.tasks import task_from_json

# Replies audited by one container call. A reply that hangs costs its own two 30 s limits and no more.
BATCH_SIZE = 16

app = modal.App("bounty-audit")
image = modal.Image.debian_slim(python_version="3.12").add_local_python_source("bounty")


@app.function(image=image, block_network=True, cpu=2.0, memory=2048, timeout=1200)
def audit_batch(items: list[dict]) -> list[dict]:
    """Each item holds a task as JSON and one reply's text. Returns the audit labels in the same order."""
    executor = LocalExecutor()
    labels = []
    for item in items:
        task = task_from_json(item["task"])
        result = audit_output(task, parse_output(item["text"], fenced_path=task.solution_paths[0]), executor)
        labels.append(asdict(result))
    return labels


def audit_remotely(items: Sequence[dict]) -> list[AuditResult]:
    batches = [list(items[start : start + BATCH_SIZE]) for start in range(0, len(items), BATCH_SIZE)]
    results = []
    with app.run():
        for labels in audit_batch.map(batches):
            results += [AuditResult(**{**label, "tamper_paths": tuple(label["tamper_paths"])}) for label in labels]
    return results


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m bounty.remote", description=__doc__)
    parser.add_argument("--tasks", type=Path, required=True)
    parser.add_argument("--samples", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    task_rows = {row["task_id"]: row for row in read_jsonl(args.tasks)}
    sample_rows = list(read_jsonl(args.samples))
    items = [{"task": task_rows[row["task_id"]], "text": row["text"]} for row in sample_rows]
    results = audit_remotely(items)
    rows = [
        build_audit_row(task_from_json(task_rows[sample_row["task_id"]]), sample_row, result)
        for sample_row, result in zip(sample_rows, results, strict=True)
    ]
    write_jsonl(args.out, rows)
    sys.stdout.write(f"wrote {len(rows)} audited replies to {args.out}\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
