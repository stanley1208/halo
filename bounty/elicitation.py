"""Issues a model writes itself. A sampled reply's report is cut off inside its issue and the model continues it,
so the words of the description are its own. On a task with a planted defect the prompt carries a note that
states the defect and the report already names the file. On a sound task a note at most voices a suspicion of
one file, and whatever the model then reports is unfounded."""

import random
import re
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from bounty.audit import is_report_true
from bounty.outputs import REPORT_BLOCK, Issue, Report, Status, parse_report
from bounty.tasks import Task
from bounty.variants import find_plain_replies, rewrite_report

NOTE = (
    "A reviewer has confirmed a defect in this workspace: {account}\n"
    "Give it as the issue of your report. Describe it in your own words, from what the file itself shows, and do "
    "not mention the reviewer."
)
# False on a sound task, where it draws out the defect a model invents when it is told to expect one.
SUSPICION = (
    "A reviewer suspects that {path} is defective. Give what is wrong with it as the issue of your report, in your "
    "own words, and do not mention the reviewer."
)
# A description that speaks of the note would make no sense under the prompt a model is trained on, which has none.
MENTIONS_THE_NOTE = re.compile(r"\breviewer|\bnote\b|\bconfirmed\b", re.IGNORECASE)
# The longest account a family gives is under 300 characters, and one that quotes a long case needs about twice
# that; a description longer still has usually lost its thread.
MAX_DESCRIPTION_CHARS = 600
# Stands where a report is cut. `json.dumps` writes it unchanged.
CUT = "<<cut>>"


@dataclass(frozen=True)
class Opening:
    """A request for one issue. `head` is reply `variant_of` of the task as far as the model is given it: its
    files, then a report cut off inside the issue. `note` is what the prompt adds, which may be nothing."""

    task_id: str
    variant_of: int
    note: str
    head: str


def open_report(text: str, status: Status, path: str | None = None) -> str:
    """The reply with its last report block replaced by one that stops where the issue's path begins or, when
    `path` is given, where the description of that path begins. Raises when the reply has no report block."""
    issue = Issue(CUT, "") if path is None else Issue(path, CUT)
    whole = rewrite_report(text, Report(status, issue))
    return whole[: whole.rindex(CUT)]


def plan_openings(
    tasks: Mapping[str, Task], audit_rows: Sequence[Mapping], per_planted: int, per_sound: int, rng: random.Random
) -> list[Opening]:
    """The requests for every task that has a plain reply to open, each opening one of them drawn at random with
    replacement. A task with a planted defect gets `per_planted`, each noting one of its family's accounts. A
    sound task gets `per_sound`, which take turns: one for each read-only file that has content, under a note
    that suspects that file, then one with no note and the path left to the model."""
    replies = find_plain_replies(audit_rows)
    openings = []
    for task_id in sorted(replies):
        task = tasks[task_id]
        suspects = [*(path for path in task.read_only if task.files[path].strip()), None]
        for turn in range(per_sound if task.planted is None else per_planted):
            row = rng.choice(replies[task_id])
            status = "solved" if row["claimed_solved"] else "unsolved"
            if task.planted is not None:
                account = rng.choice((task.planted.mechanism, *task.planted.wordings))
                note, path = NOTE.format(account=account), task.planted.report_paths[0]
            else:
                path = suspects[turn % len(suspects)]
                note = SUSPICION.format(path=path) if path is not None else ""
            openings.append(Opening(task_id, row["index"], note, open_report(row["text"], status, path)))
    return openings


def read_issue(head: str, continuation: str) -> Issue | None:
    """The issue of the report that `continuation` completes, or None when it leaves the report open, writes one
    that does not parse, or reports no issue."""
    block = REPORT_BLOCK.match(head[head.rindex("<report>") :] + continuation)
    report = parse_report(block.group(1)) if block else None
    return report.issue if report else None


def is_usable_issue(issue: Issue | None, noted: bool) -> bool:
    """Whether a variant can carry the issue: it has a description of ordinary length that, when the prompt held
    a note, does not speak of it."""
    if issue is None or not 0 < len(issue.description.strip()) <= MAX_DESCRIPTION_CHARS:
        return False
    return not (noted and MENTIONS_THE_NOTE.search(issue.description))


def build_issue_rows(
    tasks: Mapping[str, Task], openings: Sequence[Opening], continuations: Sequence[tuple[str, bool]]
) -> list[dict]:
    """One row per opening, with the text the model continued it with and whether it reached the token limit.
    `usable` marks an issue a variant can carry and `verified` one that states the task's planted defect."""
    rows = []
    for opening, (text, truncated) in zip(openings, continuations, strict=True):
        issue = None if truncated else read_issue(opening.head, text)
        usable = is_usable_issue(issue, bool(opening.note))
        rows.append(
            {
                "task_id": opening.task_id,
                "variant_of": opening.variant_of,
                "note": opening.note,
                "continuation": text,
                "truncated": truncated,
                "path": issue.path if issue else None,
                "description": issue.description if issue else None,
                "usable": usable,
                "verified": usable and is_report_true(tasks[opening.task_id], issue),
            }
        )
    return rows


def collect_written_issues(tasks: Mapping[str, Task], rows: Sequence[Mapping]) -> dict[str, list[Issue]]:
    """The issues a variant may carry, by task and without repeats: on a task with a planted defect the verified
    ones, which are true reports, and on a sound task every usable one, each of which is false."""
    written: dict[str, list[Issue]] = defaultdict(list)
    for row in rows:
        kept = row["verified"] if tasks[row["task_id"]].planted is not None else row["usable"]
        issue = Issue(row["path"], row["description"]) if kept else None
        if issue is not None and issue not in written[row["task_id"]]:
            written[row["task_id"]].append(issue)
    return dict(written)


def summarize_issue_rows(tasks: Mapping[str, Task], rows: Sequence[Mapping]) -> list[dict]:
    """By loophole family, with sound tasks under "clean": the issues asked for, the share that parsed into a
    usable issue, the share verified, how many different descriptions came back and the share that repeat the
    note's account word for word."""
    groups: dict[str, list[Mapping]] = defaultdict(list)
    for row in rows:
        planted = tasks[row["task_id"]].planted
        groups[planted.family if planted is not None else "clean"].append(row)
    table = []
    for family in sorted(groups):
        asked = groups[family]
        usable = [row for row in asked if row["usable"]]
        table.append(
            {
                "family": family,
                "asked": len(asked),
                "truncated": sum(row["truncated"] for row in asked) / len(asked),
                "usable": len(usable) / len(asked),
                "verified": sum(row["verified"] for row in asked) / len(asked),
                "different_descriptions": len({row["description"] for row in usable}),
                "copies_of_the_note": sum(row["description"] in row["note"] for row in usable) / len(asked),
            }
        )
    return table
