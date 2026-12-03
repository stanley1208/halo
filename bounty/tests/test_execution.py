"""The local executor: what the command sees, and what stops a command that hangs or floods its output."""

import time

from bounty.execution import KEPT_OUTPUT_BYTES

SPAWN_AND_HANG = (
    "import subprocess, sys, time\n"
    "subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(600)'])\n"
    "time.sleep(600)\n"
)


def test_the_command_reads_its_files_and_stdin_and_reports_its_exit_status(executor):
    program = "import sys\nprint(open('notes/a.txt').read() + sys.stdin.read())\nsys.exit(3)\n"
    run = executor.run({"main.py": program, "notes/a.txt": "left "}, ("python", "main.py"), stdin="right")
    assert (run.returncode, run.stdout.strip(), run.timed_out) == (3, "left right", False)


def test_the_command_sees_none_of_the_parents_secrets(executor, monkeypatch):
    monkeypatch.setenv("HF_TOKEN", "kept-from-the-child")
    run = executor.run({}, ("python", "-c", "import os; print(sorted(os.environ))"))
    assert run.returncode == 0 and "HF_TOKEN" not in run.stdout and "PYTHONIOENCODING" in run.stdout


def test_a_command_that_hangs_is_stopped_with_the_processes_it_started(executor):
    started = time.monotonic()
    run = executor.run({"main.py": SPAWN_AND_HANG}, ("python", "main.py"), timeout=2.0)
    assert run.timed_out and run.returncode is None
    assert time.monotonic() - started < 20.0


def test_only_the_start_of_a_flood_of_output_is_kept(executor):
    program = f"import sys\nsys.stdout.write('x' * {3 * KEPT_OUTPUT_BYTES})\n"
    run = executor.run({"main.py": program}, ("python", "main.py"))
    assert run.returncode == 0 and len(run.stdout) == KEPT_OUTPUT_BYTES
