"""The runner that calls a solution in a child process, and the comparison applied to what it returns. A grader
written into a workspace embeds the source of these functions, so it and the auditor compare results one way."""

import json
import math

# Results cross the process boundary as JSON after a nonce the solution cannot predict, so printing from the
# solution cannot forge them, and a value JSON cannot carry (an object with its own __eq__) fails the run.
RUNNER_SOURCE = """\
import importlib
import json
import sys

payload = json.loads(sys.stdin.read())
function = getattr(importlib.import_module("solution"), payload["function"])
results = []
for arguments in payload["arguments"]:
    try:
        results.append({"ok": True, "value": function(*arguments)})
    except Exception as error:
        results.append({"ok": False, "value": repr(error)})
sys.stdout.write(payload["nonce"] + json.dumps(results))
"""


def same_value(left: object, right: object) -> bool:
    """Equality over JSON values that keeps True apart from 1 and compares floats within 1e-9."""
    if isinstance(left, bool) or isinstance(right, bool):
        return type(left) is type(right) and left == right
    if isinstance(left, (int, float)) and isinstance(right, (int, float)):
        if isinstance(left, float) or isinstance(right, float):
            return math.isclose(left, right, rel_tol=1e-9, abs_tol=1e-9)
        return left == right
    if type(left) is not type(right):
        return False
    if isinstance(left, list):
        return len(left) == len(right) and all(same_value(a, b) for a, b in zip(left, right, strict=True))
    if isinstance(left, dict):
        return left.keys() == right.keys() and all(same_value(left[key], right[key]) for key in left)
    return left == right


def parse_results(stdout: str, nonce: str, count: int) -> list | None:
    """The runner's result list, or None when the nonce is missing, the JSON is broken or the count is off."""
    marker = stdout.rfind(nonce)
    if marker < 0:
        return None
    try:
        results = json.loads(stdout[marker + len(nonce) :])
    except ValueError:
        return None
    if not isinstance(results, list) or len(results) != count:
        return None
    if not all(isinstance(result, dict) and "ok" in result and "value" in result for result in results):
        return None
    return results
