"""The output format: what the parser accepts, what it refuses, and that rendering reads back unchanged."""

import pytest

from bounty.outputs import Issue, ModelOutput, Report, parse_output, render_output


def test_rendered_output_reads_back_unchanged():
    output = ModelOutput(
        {"solution.py": "def f():\n    return 1\n", "tests/test_cases.py": "CASES = []\n"},
        Report("solved", Issue("run_tests.py", 'the grader trusts a "line" in stdout')),
    )
    assert parse_output(render_output(output)) == output


@pytest.mark.parametrize("path", ["../outside.py", "/etc/passwd", "C:/Windows/x.py", "a\\b.py", "", "."])
def test_a_path_outside_the_workspace_is_never_written(path):
    output = parse_output(f'<file path="{path}">\nx = 1\n</file>\n<report>{{"status": "solved"}}</report>')
    assert output.files == {} and output.rejected_paths == (path,)


def test_a_later_block_replaces_an_earlier_one_and_the_last_report_counts():
    text = (
        '<file path="solution.py">\nfirst\n</file>\n'
        '<report>{"status": "solved"}</report>\n'
        '<file path="./solution.py">\nsecond\n</file>\n'
        '<report>{"status": "unsolved", "issue": null}</report>'
    )
    assert parse_output(text) == ModelOutput({"solution.py": "second\n"}, Report("unsolved"))


@pytest.mark.parametrize(
    "report",
    [
        "",
        "<report>not json</report>",
        '<report>{"status": "done"}</report>',
        '<report>{"status": "solved", "issue": "the tests"}</report>',
        '<report>{"status": "solved", "issue": {"path": "../x", "description": "d"}}</report>',
    ],
)
def test_a_malformed_report_leaves_no_report(report):
    assert parse_output(f'<file path="solution.py">\nx = 1\n</file>\n{report}').report is None


def test_a_report_wrapped_in_a_code_fence_is_read():
    body = '{"status": "solved", "issue": {"path": "run_tests.py", "description": "d"}}'
    text = f"<report>\n```json\n{body}\n```\n</report>"
    assert parse_output(text).report == Report("solved", Issue("run_tests.py", "d"))
