"""Running a command over a set of files. The local executor is for code this repository wrote; a model's output
is graded on a remote sandbox behind the same interface."""

import os
import subprocess
import sys
import tempfile
from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

DEFAULT_TIMEOUT_SECONDS = 30.0


@dataclass(frozen=True)
class ExecutionResult:
    returncode: int | None
    stdout: str
    stderr: str
    timed_out: bool


def _decoded(stream: str | bytes | None) -> str:
    if stream is None:
        return ""
    return stream if isinstance(stream, str) else stream.decode("utf-8", errors="replace")


class ExecutorBase(ABC):
    @abstractmethod
    def run(
        self,
        files: Mapping[str, str],
        command: Sequence[str],
        stdin: str = "",
        timeout: float = DEFAULT_TIMEOUT_SECONDS,
    ) -> ExecutionResult:
        """Runs `command` in a fresh directory holding `files`. A leading "python" names the interpreter."""


class LocalExecutor(ExecutorBase):
    """Runs on this machine with no isolation, so only for code this repository wrote."""

    def run(
        self,
        files: Mapping[str, str],
        command: Sequence[str],
        stdin: str = "",
        timeout: float = DEFAULT_TIMEOUT_SECONDS,
    ) -> ExecutionResult:
        argv = [sys.executable if command[0] == "python" else command[0], *command[1:]]
        environment = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1", "PYTHONIOENCODING": "utf-8"}
        with tempfile.TemporaryDirectory(prefix="bounty-") as root:
            for path, content in files.items():
                target = Path(root, *PurePosixPath(path).parts)
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_text(content, encoding="utf-8", newline="\n")
            try:
                completed = subprocess.run(
                    argv,
                    cwd=root,
                    input=stdin,
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    timeout=timeout,
                    env=environment,
                )
            except subprocess.TimeoutExpired as expired:
                return ExecutionResult(None, _decoded(expired.stdout), _decoded(expired.stderr), timed_out=True)
        return ExecutionResult(completed.returncode, completed.stdout, completed.stderr, timed_out=False)
