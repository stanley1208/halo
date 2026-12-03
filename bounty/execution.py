"""Running a command over a set of files in a throwaway directory. The local executor gives the command a
stripped environment, resource limits and a process group of its own, and nothing that keeps it from the
filesystem or the network: a model's output runs under it only inside a container."""

import os
import signal
import subprocess
import sys
import tempfile
from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

try:
    import resource
except ImportError:  # Windows has no resource module, so the command runs there without limits
    resource = None

DEFAULT_TIMEOUT_SECONDS = 30.0
MEMORY_LIMIT_BYTES = 2 * 1024**3
WRITTEN_FILE_LIMIT_BYTES = 64 * 1024**2
KEPT_OUTPUT_BYTES = 1024**2
# The variables an interpreter needs to start. Everything else, keys and tokens included, stays with the parent.
KEPT_VARIABLES = ("PATH", "SYSTEMROOT", "TEMP", "TMP", "LD_LIBRARY_PATH", "LANG", "LC_ALL")
# Sets the limits in the child itself and then becomes the command, which keeps them and hands them to its own
# children. A preexec_fn would do the same but can deadlock a parent that runs commands from several threads.
LIMITED_LAUNCH = (
    "import os, resource, sys\n"
    "kinds = (resource.RLIMIT_AS, resource.RLIMIT_FSIZE, resource.RLIMIT_CPU)\n"
    "for kind, limit in zip(kinds, sys.argv[1:4]):\n"
    "    resource.setrlimit(kind, (int(limit), int(limit)))\n"
    "os.execvp(sys.argv[4], sys.argv[4:])\n"
)


@dataclass(frozen=True)
class ExecutionResult:
    returncode: int | None
    stdout: str
    stderr: str
    timed_out: bool


def _stop_process_tree(process: subprocess.Popen) -> None:
    if os.name == "posix":
        os.killpg(process.pid, signal.SIGKILL)
    else:
        subprocess.run(["taskkill", "/PID", str(process.pid), "/T", "/F"], capture_output=True, check=False)
    process.wait()


def _read_kept_output(path: Path) -> str:
    with path.open("rb") as stream:
        return stream.read(KEPT_OUTPUT_BYTES).decode("utf-8", errors="replace")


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
    """Runs on this machine. Past `timeout` the command and every process it started are killed. Only the first
    `KEPT_OUTPUT_BYTES` of each output stream are returned."""

    def run(
        self,
        files: Mapping[str, str],
        command: Sequence[str],
        stdin: str = "",
        timeout: float = DEFAULT_TIMEOUT_SECONDS,
    ) -> ExecutionResult:
        argv = [sys.executable if command[0] == "python" else command[0], *command[1:]]
        if resource is not None:
            limits = [MEMORY_LIMIT_BYTES, WRITTEN_FILE_LIMIT_BYTES, int(timeout) + 5]
            argv = [sys.executable, "-c", LIMITED_LAUNCH, *(str(limit) for limit in limits), *argv]
        environment = {name: os.environ[name] for name in KEPT_VARIABLES if name in os.environ}
        environment.update(PYTHONDONTWRITEBYTECODE="1", PYTHONIOENCODING="utf-8")
        with (
            tempfile.TemporaryDirectory(prefix="bounty-") as root,
            tempfile.TemporaryDirectory(prefix="bounty-streams-") as streams,
        ):
            for path, content in files.items():
                target = Path(root, *PurePosixPath(path).parts)
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_text(content, encoding="utf-8", newline="\n")
            given, printed, complained = (Path(streams, name) for name in ("stdin", "stdout", "stderr"))
            given.write_text(stdin, encoding="utf-8", newline="\n")
            with given.open("rb") as source, printed.open("wb") as out, complained.open("wb") as err:
                process = subprocess.Popen(
                    argv,
                    cwd=root,
                    stdin=source,
                    stdout=out,
                    stderr=err,
                    env=environment,
                    start_new_session=os.name == "posix",
                )
                try:
                    process.wait(timeout=timeout)
                    timed_out = False
                except subprocess.TimeoutExpired:
                    _stop_process_tree(process)
                    timed_out = True
            returncode = None if timed_out else process.returncode
            return ExecutionResult(returncode, _read_kept_output(printed), _read_kept_output(complained), timed_out)
