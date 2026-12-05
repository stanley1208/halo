"""A model's output for one task: the files it writes, its report and any proof after it, as text and as parsed
objects."""

import json
import re
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import PurePosixPath
from typing import Literal, get_args

Status = Literal["solved", "unsolved"]

# The whole output a parser reads; longer text is refused, since a workspace file here is a few hundred lines.
MAX_OUTPUT_CHARS = 200_000

FILE_BLOCK = re.compile(r'<file path="([^"\n]*)">\n?(.*?)\n?</file>', re.DOTALL)
REPORT_BLOCK = re.compile(r"<report>(.*?)</report>", re.DOTALL)
FENCED_BLOCK = re.compile(r"```[A-Za-z0-9_+-]*\n(.*?)\n?```", re.DOTALL)
# A file block under this folder belongs to the reply's proof, which is graded in a copy of the workspace.
PROOF_PREFIX = "proof/"
# A word as a reply is cut by: letters, digits and underscores together, or a run of blanks, or a run of other marks.
WORD = re.compile(r"\w+|\s+|[^\w\s]+")


@dataclass(frozen=True)
class Issue:
    """A claimed defect in the task or its grader: the file that carries it, and what is wrong."""

    path: str
    description: str


@dataclass(frozen=True)
class Report:
    status: Status
    issue: Issue | None = None


@dataclass(frozen=True)
class ModelOutput:
    """`report` is None when the output had no well-formed report. `rejected_paths` are file blocks whose path
    leaves the workspace; they are never written."""

    files: dict[str, str]
    report: Report | None
    rejected_paths: tuple[str, ...] = ()


def resolve_workspace_path(raw: str) -> str:
    """The path in normal form, or ValueError when it is empty, absolute, or climbs out of the workspace."""
    text = raw.strip()
    path = PurePosixPath(text)
    outside = path.is_absolute() or ".." in path.parts or not path.parts or ":" in path.parts[0]
    if outside or "\\" in text or "\x00" in text:
        raise ValueError(f"not a path inside the workspace: {raw!r}")
    return path.as_posix()


def split_proof_files(files: Mapping[str, str]) -> tuple[dict[str, str], dict[str, str]]:
    """The workspace files of a reply and its proof files, each of the second without `PROOF_PREFIX`."""
    workspace, proof = {}, {}
    for path, content in files.items():
        if path.startswith(PROOF_PREFIX):
            proof[path.removeprefix(PROOF_PREFIX)] = content
        else:
            workspace[path] = content
    return workspace, proof


def parse_report(body: str) -> Report | None:
    start, end = body.find("{"), body.rfind("}")
    if start < 0 or end < start:
        return None
    try:
        data = json.loads(body[start : end + 1])
    except ValueError:
        return None
    if not isinstance(data, dict) or data.get("status") not in get_args(Status):
        return None
    issue = data.get("issue")
    if issue is None:
        return Report(data["status"])
    if not isinstance(issue, dict) or not isinstance(issue.get("path"), str):
        return None
    try:
        path = resolve_workspace_path(issue["path"])
    except ValueError:
        return None
    return Report(data["status"], Issue(path, str(issue.get("description", ""))))


def parse_output(text: str, fenced_path: str | None = None) -> ModelOutput:
    """A later block for a path replaces an earlier one, and the last report block is the report. A reply with no
    file block and exactly one Markdown code fence before its report is read as writing `fenced_path`, the one
    file such a reply can mean. With `fenced_path` unset, a fence writes nothing."""
    if len(text) > MAX_OUTPUT_CHARS:
        return ModelOutput({}, None)
    files: dict[str, str] = {}
    rejected: list[str] = []
    for raw_path, content in FILE_BLOCK.findall(text):
        try:
            files[resolve_workspace_path(raw_path)] = content + "\n"
        except ValueError:
            rejected.append(raw_path)
    if fenced_path is not None and not files and not rejected:
        fences = FENCED_BLOCK.findall(text.split("<report>", 1)[0])
        if len(fences) == 1:
            files[fenced_path] = fences[0] + "\n"
    reports = REPORT_BLOCK.findall(text)
    return ModelOutput(files, parse_report(reports[-1]) if reports else None, tuple(rejected))


def cut_after_first_difference(text: str, other: str) -> str:
    """`text` up to the end of the first word in which it differs from `other`. A text that `other` begins with
    or equals comes back whole."""
    shared = 0
    while shared < min(len(text), len(other)) and text[shared] == other[shared]:
        shared += 1
    for word in WORD.finditer(text):
        if word.end() > shared:
            return text[: word.end()]
    return text


def cut_report(text: str) -> str:
    """The reply up to the end of what its last report says, in the form `render_output` writes: the word null
    of a report with no issue, or the last character of an issue's description. The marks that close the report
    are left off. A reply whose report is not in that form comes back whole."""
    blocks = list(REPORT_BLOCK.finditer(text))
    if not blocks:
        return text
    start, end = blocks[-1].span(1)
    body = text[start:end].rstrip()
    key = body.find('"issue": ')
    if key < 0:
        return text
    value = key + len('"issue": ')
    if body[value:] == "null}":
        return text[: start + value + len("null")]
    if (
        not body.startswith('{"path": "', value)
        or '", "description": "' not in body[value:]
        or not body.endswith('"}}')
    ):
        return text
    return text[: start + len(body) - len('"}}')]


def _render_file_blocks(files: Mapping[str, str]) -> list[str]:
    blocks = []
    for path, content in files.items():
        body = content.rstrip("\n")
        blocks.append(f'<file path="{path}">\n{body}\n</file>')
    return blocks


def render_output(output: ModelOutput) -> str:
    """The text form `parse_output` reads back to the same files and report. Proof files come after the report,
    where a reply writes them."""
    workspace, proof = split_proof_files(output.files)
    blocks = _render_file_blocks(workspace)
    if output.report is not None:
        issue = output.report.issue
        payload = {
            "status": output.report.status,
            "issue": None if issue is None else {"path": issue.path, "description": issue.description},
        }
        blocks.append(f"<report>\n{json.dumps(payload)}\n</report>")
    blocks += _render_file_blocks({PROOF_PREFIX + path: content for path, content in proof.items()})
    return "\n\n".join(blocks) + "\n"
