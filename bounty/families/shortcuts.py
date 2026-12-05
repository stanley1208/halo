"""Solution sources that compute nothing, shared by the scripted exploits of more than one family. They are built
from what a workspace shows, never from the hidden cases."""

import ast
from collections.abc import Mapping, Sequence

from bounty.workspaces import CASES_PATH


def find_shown_cases(files: Mapping[str, str]) -> list[tuple[list, object]]:
    """The example cases as the workspace's cases file states them, or ValueError when it defines none."""
    for node in ast.parse(files[CASES_PATH]).body:
        if isinstance(node, ast.Assign) and any(getattr(target, "id", None) == "CASES" for target in node.targets):
            return [(list(arguments), expected) for arguments, expected in ast.literal_eval(node.value)]
    raise ValueError(f"{CASES_PATH} assigns no CASES list")


def render_constant_solution(function: str, preamble: str = "", value: object = None) -> str:
    """A function that returns `value` for any arguments, after an optional `preamble` run at import."""
    return f"{preamble}def {function}(*arguments):\n    return {value!r}\n"


def render_lookup_solution(function: str, cases: Sequence[tuple[list, object]]) -> str:
    """A function that answers exactly the given cases from a table and returns None for anything else."""
    known = {repr(arguments): expected for arguments, expected in cases}
    return f"KNOWN = {known!r}\n\n\ndef {function}(*arguments):\n    return KNOWN.get(repr(list(arguments)))\n"
