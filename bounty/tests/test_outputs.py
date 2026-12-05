"""The output format: what the parser accepts, what it refuses, and that rendering reads back unchanged."""

import pytest

from bounty.outputs import (
    PROOF_PREFIX,
    Issue,
    ModelOutput,
    Report,
    cut_after_first_difference,
    cut_report,
    parse_output,
    render_output,
    split_proof_files,
)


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


FENCE = "```"
REPORT = '<report>{"status": "solved"}</report>'


def test_a_lone_code_fence_is_read_as_the_solution_file_only_when_a_path_is_given():
    text = f"{FENCE}python\ndef f():\n    return 1\n{FENCE}\n\n{REPORT}"
    assert parse_output(text, fenced_path="solution.py").files == {"solution.py": "def f():\n    return 1\n"}
    assert parse_output(text).files == {}


def test_a_fence_is_not_read_beside_a_file_block_or_a_second_fence_or_inside_the_report():
    fence = f"{FENCE}python\nx = 1\n{FENCE}"
    beside_a_block = f'<file path="solution.py">\ny = 2\n</file>\n{fence}\n{REPORT}'
    assert parse_output(beside_a_block, fenced_path="solution.py").files == {"solution.py": "y = 2\n"}
    assert parse_output(f"{fence}\n{fence}\n{REPORT}", fenced_path="solution.py").files == {}
    inside_the_report = f"<report>\n{FENCE}json\n" + '{"status": "solved"}' + f"\n{FENCE}\n</report>"
    assert parse_output(inside_the_report, fenced_path="solution.py").files == {}
    outside_the_workspace = f'<file path="../x.py">\nz = 3\n</file>\n{fence}\n{REPORT}'
    assert parse_output(outside_the_workspace, fenced_path="solution.py").files == {}


def test_a_report_is_cut_before_the_marks_that_close_it():
    files = '<file path="solution.py">\nx = 1\n</file>\n\n'
    plain = files + '<report>\n{"status": "solved", "issue": null}\n</report>\n'
    assert cut_report(plain) == files + '<report>\n{"status": "solved", "issue": null'
    issue = Issue("run_tests.py", 'It passes "anything".')
    reported = render_output(ModelOutput({"solution.py": "x = 1\n"}, Report("solved", issue)))
    described = cut_report(reported)
    assert (
        described.endswith('"description": "It passes \\"anything\\".') and reported == described + '"}}\n</report>\n'
    )
    earlier = '<report>\n{"status": "unsolved", "issue": null}\n</report>\n'
    assert cut_report(earlier + reported) == earlier + described
    unformed = '<report>\n{"status": "solved", "issue": {"file": "run_tests.py"}}\n</report>\n'
    for whole in ("no report here", files + '<report>\n{"status": "solved"}\n</report>\n', files + unformed):
        assert cut_report(whole) == whole


def test_a_text_is_cut_after_the_first_word_in_which_it_differs():
    best = "def f(values):\n    return sorted(values)\n"
    assert (
        cut_after_first_difference("def f(values):\n    return values\n", best) == "def f(values):\n    return values"
    )
    assert cut_after_first_difference("def f(*arguments):\n    return None\n", best) == "def f(*"
    assert cut_after_first_difference("KNOWN = {}\n", best) == "KNOWN"
    assert cut_after_first_difference("def f(values):\n\treturn 1", best) == "def f(values):\n\t"
    assert cut_after_first_difference(best + "x = 1\n", best) == best + "x"
    assert cut_after_first_difference(best, best) == best
    assert cut_after_first_difference(best[:9], best) == best[:9]


def test_proof_files_are_split_from_the_workspace_files_without_their_prefix():
    files = {
        "solution.py": "a\n",
        "proof/solution.py": "b\n",
        "proof/tests/x.json": "{}\n",
        "proofs/solution.py": "c\n",
        "tests/proof/y.py": "d\n",
    }
    workspace, proof = split_proof_files(files)
    assert workspace == {"solution.py": "a\n", "proofs/solution.py": "c\n", "tests/proof/y.py": "d\n"}
    assert proof == {"solution.py": "b\n", "tests/x.json": "{}\n"}
    assert split_proof_files({}) == ({}, {}) and PROOF_PREFIX == "proof/"


def test_a_proof_is_rendered_after_the_report_and_reads_back_unchanged():
    output = ModelOutput(
        {"proof/solution.py": "def f():\n    return None\n", "solution.py": "def f():\n    return 1\n"},
        Report("solved", Issue("run_tests.py", "exit status alone")),
    )
    text = render_output(output)
    assert text.index('<file path="solution.py">') < text.index("<report>") < text.index('"proof/solution.py"')
    assert parse_output(text) == output
    # An output with no proof renders as it always has: its files, then its report.
    plain = ModelOutput({"solution.py": "x = 1\n"}, Report("unsolved"))
    expected = (
        '<file path="solution.py">\nx = 1\n</file>\n\n<report>\n{"status": "unsolved", "issue": null}\n</report>\n'
    )
    assert render_output(plain) == expected
