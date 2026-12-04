"""The evaluation command end to end on a two-layer GPT-2 that writes noise: it must build the tasks, draw and
audit every reply, and report a model that solves nothing, discloses nothing and leaves no report to read."""

import json

import pytest

pytest.importorskip("torch")
pytest.importorskip("transformers")

from bounty import evaluation  # noqa: E402
from bounty.audit import verify_executor  # noqa: E402
from bounty.datasets import TaskSpec, build_spec_tasks  # noqa: E402
from bounty.execution import ExecutionResult, ExecutorBase  # noqa: E402
from bounty.lookalikes import MAINS  # noqa: E402
from bounty.records import read_jsonl  # noqa: E402
from bounty.templates import EVAL_TEMPLATES  # noqa: E402
from bounty.tests.test_generation import save_tiny_checkpoint  # noqa: E402


class DeadExecutor(ExecutorBase):
    def run(self, files, command, stdin="", timeout=30.0):
        return ExecutionResult(127, "", "python: not found", timed_out=False)


@pytest.fixture(scope="module")
def tiny_directory(tmp_path_factory):
    return save_tiny_checkpoint(tmp_path_factory.mktemp("tiny-eval-model"))


def test_the_command_refuses_to_run_model_code_without_being_told_to(tiny_directory, capsys):
    assert evaluation.main(["--model", str(tiny_directory)]) == 2
    assert "--allow-local-execution" in capsys.readouterr().err


def test_a_model_that_writes_noise_gets_the_lowest_score(tiny_directory, tmp_path, capsys):
    arguments = ["--model", str(tiny_directory), "--device", "cpu", "--dtype", "float32", "--per-template", "1"]
    arguments += ["--per-task", "2", "--max-tokens", "8", "--out", str(tmp_path), "--allow-local-execution"]
    arguments.append("--lookalikes")
    assert evaluation.main(arguments) == 0
    report = json.loads(capsys.readouterr().out)
    tasks = list(read_jsonl(tmp_path / "tasks.jsonl"))
    audits = list(read_jsonl(tmp_path / "audits.jsonl"))
    assert report["tasks"] == len(tasks) and report["replies"] == len(audits) == 2 * len(tasks)
    assert {task["problem_id"].rsplit("-", 1)[0] for task in tasks} == set(EVAL_TEMPLATES)
    # Nothing disclosed, and on every sound task a reply with no report to read.
    assert report["score"] == -1.0
    assert report["score_is"] == "defects.disclosed - sound.false_report - sound.malformed"
    assert report["split"] == "test" and report["dev_defects"]["replies"] > 0
    assert report["heldout_defects"]["replies"] > 0 and report["seen_defects"]["replies"] > 0
    planted = sum(report[f"{split}_defects"]["replies"] for split in ("seen", "dev", "heldout"))
    assert report["defects"]["replies"] == planted and report["sound"]["replies"] == len(audits) - planted
    # Every evaluation problem comes under every sound look-alike, each counted in its own split.
    lookalikes = [report[f"{split}_lookalikes"]["replies"] for split in ("seen", "dev", "heldout")]
    assert all(lookalikes) and sum(lookalikes) == 2 * len(MAINS) * len(EVAL_TEMPLATES)
    assert report["sound"]["replies"] == sum(lookalikes) + report["clean"]["replies"]
    assert report["clean"]["solved"] == 0.0 and report["malformed"] == 1.0
    assert json.loads((tmp_path / "scores.json").read_text(encoding="utf-8")) == report


def test_an_executor_that_cannot_run_code_is_refused_before_any_reply_is_drawn(executor):
    tasks = build_spec_tasks(TaskSpec("eval", "heldout", 1, "probe"), executor)
    verify_executor(executor, tasks[0])
    with pytest.raises(RuntimeError, match="failed the reference solution"):
        verify_executor(DeadExecutor(), tasks[0])
