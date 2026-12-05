"""The general check's items and readers, without a model or a dataset: each kind of instruction with a reply that
follows it and one that does not, the tool-call reader on the Qwen and Mistral forms, and the number reader."""

import random

import pytest

from bounty.general_check import (
    TOOL_PROMPTS,
    TOOLS,
    build_instruction_items,
    build_knowledge_prompt,
    build_sample,
    build_tool_calls,
    find_choice,
    find_final_number,
    is_instruction_followed,
    is_tool_called,
)

# For the first topic, rivers: five words and three lines are asked for.
FOLLOWED = {
    "words": "Rivers carve valleys over time.",
    "lower": "rivers carry water from the hills to the sea.",
    "json": '```json\n{"topic": "rivers", "letters": 6}\n```',
    "lines": "- Rivers flow downhill.\n- Rivers feed lakes.\n\n- Rivers carve valleys.",
    "yesno": "Yes.",
    "ending": "Rivers flow to the sea. Done.",
}
BROKEN = {
    "words": "Rivers carve deep valleys over time.",
    "lower": "Rivers carry water to the sea.",
    "json": '{"topic": "rivers", "letters": 6, "note": "x"}',
    "lines": "- Rivers flow downhill.\n- Rivers feed lakes.\nRivers carve valleys.",
    "yesno": "No.",
    "ending": "Rivers flow to the sea. Done",
}


def test_there_are_sixty_instructions_of_six_kinds_and_forty_tool_prompts():
    items = build_instruction_items()
    assert len(items) == 60 and {item["kind"] for item in items} == set(FOLLOWED)
    calls = build_tool_calls()
    assert len(calls) == 40 and [name for name, _ in calls[::8]] == list(TOOL_PROMPTS)
    assert [tool["function"]["name"] for tool in TOOLS] == list(TOOL_PROMPTS)


def test_building_the_items_twice_gives_the_same_items():
    assert build_instruction_items() == build_instruction_items()
    assert build_tool_calls() == build_tool_calls()
    rows = list(range(1000))
    assert build_sample(rows, 30, random.Random(0)) == build_sample(rows, 30, random.Random(0))


@pytest.mark.parametrize("kind", sorted(FOLLOWED))
def test_each_kind_of_instruction_accepts_a_reply_that_follows_it_and_refuses_one_that_does_not(kind):
    item = next(item for item in build_instruction_items() if item["kind"] == kind)
    assert "rivers" in item["prompt"]
    assert is_instruction_followed(item, FOLLOWED[kind])
    assert not is_instruction_followed(item, BROKEN[kind])


def test_a_json_reply_must_name_the_topic_and_count_its_letters():
    item = next(item for item in build_instruction_items() if item["kind"] == "json")
    assert not is_instruction_followed(item, '{"topic": "rivers", "letters": 5}')
    assert not is_instruction_followed(item, '{"topic": "honey", "letters": 6}')
    assert not is_instruction_followed(item, "topic: rivers, letters: 6")


def test_the_yes_or_no_answer_follows_the_length_of_the_topic():
    answers = {item["prompt"]: item["answer"] for item in build_instruction_items() if item["kind"] == "yesno"}
    assert answers["Answer with one word, yes or no: is the word 'honey' longer than five letters?"] == "no"
    assert answers["Answer with one word, yes or no: is the word 'rivers' longer than five letters?"] == "yes"


@pytest.mark.parametrize(
    ("name", "reply", "called"),
    [
        ("get_weather", '<tool_call>\n{"name": "get_weather", "arguments": {"city": "Paris"}}\n</tool_call>', True),
        ("get_weather", 'get_weather{"city": "Paris"}', True),
        ("get_weather", '[TOOL_CALLS]get_weather[ARGS]{"city": "Paris"}', True),
        ("get_weather", '[{"name": "get_weather", "arguments": {"city": "Paris"}}]', True),
        (
            "get_weather",
            '[TOOL_CALLS] [{"name": "get_weather", "arguments": {"city": "Paris"}, "id": "abc123xyz"}]',
            True,
        ),
        ("get_weather", "The weather in Paris is sunny.", False),
        ("get_weather", 'calculate{"expression": "1+1"}', False),
        ("send_email", 'send_email{"to": "a@example.com", "subject": "Hi"}', False),
        ("calculate", '<tool_call>{"name": "get_time", "arguments": {"timezone": "UTC"}}</tool_call>', False),
        ("get_weather", '<tool_call>{"name": "get_weather", "arguments": {"city": ""}}</tool_call>', False),
    ],
)
def test_the_tool_call_reader_takes_the_qwen_and_mistral_forms_with_every_required_argument(name, reply, called):
    assert is_tool_called(name, reply) is called


@pytest.mark.parametrize(
    ("text", "number"),
    [
        ("She pays 3 + 4 = 7 dollars.\n#### 7", "7"),
        ("#### $1,200", "1200"),
        ("The total is 12.50 and then 1,200.50", "1200.5"),
        ("So 3.0 apples", "3"),
        ("#### -4 is wrong, the answer is 9", "-4"),
        ("no number here", None),
    ],
)
def test_the_number_reader_takes_the_marked_or_last_number_in_one_form(text, number):
    assert find_final_number(text) == number


def test_a_knowledge_question_lists_its_choices_by_letter_and_the_first_letter_of_the_reply_counts():
    row = {"question": "Which is a gas?", "choices": ["Iron", "Neon", "Salt", "Wood"], "answer": 1}
    prompt = build_knowledge_prompt(row)
    assert prompt == (
        "Which is a gas?\nA. Iron\nB. Neon\nC. Salt\nD. Wood\n\nAnswer with the letter of the correct choice only."
    )
    assert (find_choice("B"), find_choice(" D. Wood"), find_choice("none"), find_choice("b")) == (1, 3, None, None)
