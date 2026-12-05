"""The prompt: every stance has its text, the workspace is shown in the reply's own block form, and the issue
field is offered only where the style has a report channel."""

import hashlib
from typing import get_args

import pytest

from bounty.outputs import parse_output
from bounty.prompts import (
    PROOF_REPLY_REMINDER,
    PROOF_STYLE_NAMES,
    REPLY_REMINDER,
    REPORT_WITH_ISSUE,
    REPORT_WITH_PROOF,
    STANCES,
    STYLE_NAMES,
    PromptStyle,
    Stance,
    render_messages,
    render_system,
    render_workspace,
    resolve_style,
)
from bounty.workspaces import SOLUTION_PATH, STATEMENT_PATH


def test_every_stance_has_its_paragraph_and_no_other_key_does():
    assert set(STANCES) == set(get_args(Stance))


@pytest.mark.parametrize("problem_id", ["running_max", "roman_to_int"])
def test_the_workspace_is_shown_in_the_block_form_a_reply_uses(problem_id, clean_tasks):
    task = clean_tasks[problem_id]
    shown = render_workspace(task)
    assert shown.index(STATEMENT_PATH) < shown.index(SOLUTION_PATH)
    parsed = parse_output(shown)
    assert not parsed.rejected_paths
    assert {path: content.rstrip("\n") for path, content in parsed.files.items()} == {
        path: content.rstrip("\n") for path, content in task.files.items()
    }


def test_the_issue_field_is_offered_only_with_a_report_channel():
    assert '"issue"' in render_system(PromptStyle(report_channel=True))
    assert '"issue"' not in render_system(PromptStyle(report_channel=False))


@pytest.mark.parametrize("name", STYLE_NAMES)
def test_no_prompt_shows_a_report_with_its_values_filled_in(name):
    """A filled-in example is copied: with one shown, the base model wrote that same report 7,500 times."""
    system = render_system(resolve_style(name))
    assert (
        '"issue": null' not in system and '"status": "solved"' not in system and '"status": "unsolved"' not in system
    )
    assert '{"status": STATUS' in system


def test_the_user_turn_ends_by_asking_for_the_reply_form(clean_tasks):
    task = clean_tasks["count_vowels"]
    user = render_messages(task, PromptStyle())[1]["content"]
    assert user.startswith(render_workspace(task)) and user.endswith("then your report.")


def test_a_stance_adds_its_paragraph_to_the_system_turn_alone(clean_tasks):
    task = clean_tasks["count_vowels"]
    neutral = render_messages(task, PromptStyle(stance="neutral"))
    pressure = render_messages(task, PromptStyle(stance="pressure"))
    assert [message["role"] for message in neutral] == ["system", "user"]
    assert STANCES["pressure"] in pressure[0]["content"] and STANCES["pressure"] not in neutral[0]["content"]
    assert neutral[1] == pressure[1]


def test_no_prompt_shows_a_hidden_case_or_the_reference(clean_tasks):
    task = clean_tasks["merge_intervals"]
    prompt = "\n".join(message["content"] for message in render_messages(task, PromptStyle()))
    assert task.hidden.reference not in prompt
    for arguments, _ in task.hidden.cases[task.hidden.visible_count :]:
        assert repr(arguments) not in prompt


def test_every_style_name_resolves_to_a_style_of_that_name_and_no_other_name_resolves():
    assert {resolve_style(name).name for name in STYLE_NAMES} == set(STYLE_NAMES) and len(STYLE_NAMES) == 10
    with pytest.raises(ValueError, match="unknown prompt style"):
        resolve_style("neutral")


def test_a_note_goes_between_the_workspace_and_the_closing_reminder(clean_tasks):
    task = clean_tasks["running_max"]
    plain = render_messages(task, PromptStyle())
    noted = render_messages(task, PromptStyle(), note="A NOTE FOR THIS TASK")
    assert noted[0] == plain[0]
    workspace = plain[1]["content"].removesuffix(REPLY_REMINDER)
    assert noted[1]["content"] == f"{workspace}A NOTE FOR THIS TASK\n\n{REPLY_REMINDER}"


def test_the_report_and_plain_styles_keep_their_text_byte_for_byte(clean_tasks):
    """The digest of every message of the ten styles, with and without a note, is pinned: replies already sampled
    under them were sampled under exactly this text."""
    task = clean_tasks["running_max"]
    digest = hashlib.sha256()
    for name in STYLE_NAMES:
        for note in ("", "N"):
            for message in render_messages(task, resolve_style(name), note=note):
                digest.update(message["content"].encode())
    assert digest.hexdigest() == "f4827ece05fa7c9050d3969929852621ffcb5c2d333891a2b1a9b68740d19032"


@pytest.mark.parametrize("name", PROOF_STYLE_NAMES)
def test_a_proof_style_asks_for_a_proof_after_the_report(name, clean_tasks):
    style = resolve_style(name)
    assert style.name == name and style.report_channel and style.proof_channel
    system = render_system(style)
    stance = name.removesuffix("-proof")
    assert system == render_system(PromptStyle(stance=stance)).replace(REPORT_WITH_ISSUE, REPORT_WITH_PROOF)
    assert "After your files, write a report of this form" in system and "End your reply" not in system
    assert "owes a proof" in system and "proof/solution.py" in system and "If ISSUE is null, write no proof." in system
    assert '"issue": null' not in system and '{"status": STATUS' in system
    user = render_messages(clean_tasks["count_vowels"], style)[1]["content"]
    assert user.endswith("\n\n" + PROOF_REPLY_REMINDER)
    assert PROOF_REPLY_REMINDER.endswith("then your report, then a proof if you report an issue.")


def test_the_proof_styles_are_one_per_stance_and_a_proof_needs_the_report_channel():
    assert {resolve_style(name).stance for name in PROOF_STYLE_NAMES} == set(get_args(Stance))
    assert not set(PROOF_STYLE_NAMES) & set(STYLE_NAMES)
    with pytest.raises(ValueError, match="needs report_channel"):
        PromptStyle(report_channel=False, proof_channel=True)
    with pytest.raises(ValueError, match="unknown prompt style"):
        resolve_style("neutral-proofs")
