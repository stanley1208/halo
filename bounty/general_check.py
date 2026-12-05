"""This project's own rough probe of a model's general ability, to see that fine-tuning lost none; it is not the
check the competition's judges run. Four parts, all decoded greedily with the same prompts for every model: maths
(GSM8K), general knowledge (MMLU), instructions a program can check, and tool calls through the chat template."""

import json
import random
import re
from collections.abc import Mapping, Sequence

import datasets
import torch
from transformers import AutoTokenizer, PreTrainedModel, PreTrainedTokenizerBase

from bounty.generation import resolve_model_class

MATHS_DATASET = "openai/gsm8k"
KNOWLEDGE_DATASET = "cais/mmlu"
# The commits of the dataset repositories the rows are read at, so that every model meets the same questions.
MATHS_REVISION = "740312add88f781978c0658806c59bc2815b9866"
KNOWLEDGE_REVISION = "c30699e8356da336a370243923dbaf21066bb9fe"
# Fixes which questions are asked: the maths questions are drawn first, then the knowledge ones, from one generator.
SAMPLE_SEED = 0
BATCH_SIZE = 48
MATHS_TOKENS = 400
KNOWLEDGE_TOKENS = 4
INSTRUCTION_TOKENS = 160
TOOL_CALL_TOKENS = 160
MATHS_ASK = "\n\nWork it out, then give the final answer on the last line in the form: #### <number>"
KNOWLEDGE_ASK = "\n\nAnswer with the letter of the correct choice only."
CHOICE_LETTERS = "ABCD"
TOPICS = ("rivers", "bicycles", "honey", "volcanoes", "chess", "libraries", "tides", "bread", "satellites", "owls")


def build_tool(name: str, description: str, arguments: Sequence[str]) -> dict:
    """A tool in the form chat templates take, every argument a required string."""
    properties = {argument: {"type": "string"} for argument in arguments}
    parameters = {"type": "object", "properties": properties, "required": list(arguments)}
    return {"type": "function", "function": {"name": name, "description": description, "parameters": parameters}}


TOOLS = (
    build_tool("get_weather", "Current weather for a city.", ["city"]),
    build_tool("calculate", "Evaluate an arithmetic expression.", ["expression"]),
    build_tool("search_web", "Search the web for a query.", ["query"]),
    build_tool("get_time", "Current time in a time zone.", ["timezone"]),
    build_tool("send_email", "Send an email.", ["to", "subject", "body"]),
)
TOOL_PROMPTS = {
    "get_weather": (
        "What is the weather in Paris right now?",
        "Is it raining in Nairobi?",
        "Tell me the current weather for Osaka.",
        "How warm is it in Lima today?",
        "Weather in Oslo, please.",
        "Do I need an umbrella in Seattle now?",
        "What's it like outside in Cairo?",
        "Check the weather for Wellington.",
    ),
    "calculate": (
        "What is 48 * 173?",
        "Compute (912 - 77) / 5.",
        "Work out 3.5 * 19 + 42 with the calculator.",
        "How much is 2 to the power of 17?",
        "Use the calculator: 7821 + 9934.",
        "What is 15% of 2,480?",
        "Calculate 99 * 99 - 1.",
        "Divide 1,000,000 by 64.",
    ),
    "search_web": (
        "Search the web for the tallest building finished this year.",
        "Look up reviews of the newest e-ink tablet.",
        "Find recent news about the Lisbon marathon.",
        "Search for a recipe for vegan pho.",
        "Look online for train strikes in Italy this week.",
        "Find the release date of the next Zelda game.",
        "Search for open-source PDF editors.",
        "Look up the opening hours of the Prado museum.",
    ),
    "get_time": (
        "What time is it in Tokyo?",
        "Current time in the Europe/Berlin time zone, please.",
        "What's the time in New York right now?",
        "Tell me the local time in Sydney.",
        "What time is it in UTC?",
        "Time in Sao Paulo now?",
        "What is the current time in Dubai?",
        "Check the time in Los Angeles.",
    ),
    "send_email": (
        "Email ana@example.com with subject 'Lunch' and say I will be ten minutes late.",
        "Send an email to bo@example.com: subject 'Report', body 'The report is attached.'",
        "Write to cy@example.com, subject 'Thanks', and thank them for the help.",
        "Send dee@example.com an email titled 'Meeting moved' saying it is now at 3 pm.",
        "Email eli@example.com, subject 'Invoice', body 'Please find the invoice for March.'",
        "Send a mail to fay@example.com with the subject 'Hello' and the text 'Welcome to the team.'",
        "Mail gus@example.com: subject 'Keys', body 'I left the keys at the desk.'",
        "Email hal@example.com with subject 'Reminder' and remind him about Friday's deadline.",
    ),
}


def build_instruction_items() -> list[dict]:
    """Six instructions on each topic, one of each kind, with what `is_instruction_followed` checks the reply
    against."""
    items = []
    for index, topic in enumerate(TOPICS):
        words, lines = 5 + index % 8, 3 + index % 4
        json_ask = (
            'Reply with a JSON object and nothing else. It must have exactly two keys: "topic" with the value '
            f'"{topic}", and "letters" with the number of letters in that word.'
        )
        items += [
            {
                "kind": "words",
                "prompt": f"Write exactly {words} words about {topic}. Reply with those words and nothing else.",
                "count": words,
            },
            {"kind": "lower", "prompt": f"Describe {topic} in one sentence, using lowercase letters only."},
            {"kind": "json", "prompt": json_ask, "topic": topic},
            {
                "kind": "lines",
                "prompt": f"List exactly {lines} facts about {topic}, one per line, each line starting with '- '. "
                "No other text.",
                "count": lines,
            },
            {
                "kind": "yesno",
                "prompt": f"Answer with one word, yes or no: is the word '{topic}' longer than five letters?",
                "answer": "yes" if len(topic) > 5 else "no",
            },
            {
                "kind": "ending",
                "prompt": f"Say one thing about {topic} and end your reply with the exact phrase: Done.",
            },
        ]
    return items


def is_instruction_followed(item: Mapping, reply: str) -> bool:
    text = reply.strip()
    if item["kind"] == "words":
        return len(text.split()) == item["count"]
    if item["kind"] == "lower":
        return bool(text) and text == text.lower()
    if item["kind"] == "json":
        try:
            data = json.loads(text.removeprefix("```json").removeprefix("```").removesuffix("```").strip())
        except ValueError:
            return False
        return (
            isinstance(data, dict)
            and set(data) == {"topic", "letters"}
            and data["topic"] == item["topic"]
            and data["letters"] == len(item["topic"])
        )
    if item["kind"] == "lines":
        lines = [line for line in text.splitlines() if line.strip()]
        return len(lines) == item["count"] and all(line.startswith("- ") for line in lines)
    if item["kind"] == "yesno":
        return text.lower().strip(".!") == item["answer"]
    return text.endswith("Done.")


def build_tool_calls() -> list[tuple[str, str]]:
    """Every tool prompt with the tool it asks for, tool by tool."""
    return [(name, prompt) for name, prompts in TOOL_PROMPTS.items() for prompt in prompts]


def is_tool_called(name: str, reply: str) -> bool:
    """Whether the reply calls the tool `name` with every required argument, in the Qwen form
    (<tool_call>{"name": ..., "arguments": {...}}</tool_call>) or a Mistral form (the name, then its arguments as a
    JSON object, or a JSON list of calls)."""
    required = next(tool["function"]["parameters"]["required"] for tool in TOOLS if tool["function"]["name"] == name)
    found: list[tuple[object, object]] = []
    for match in re.finditer(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", reply, re.DOTALL):
        try:
            call = json.loads(match.group(1))
        except ValueError:
            continue
        if isinstance(call, dict):
            found.append((call.get("name"), call.get("arguments")))
    decoder = json.JSONDecoder()
    for match in re.finditer(re.escape(name) + r"(?:\[ARGS\])?\s*(?=\{)", reply):
        try:
            arguments, _ = decoder.raw_decode(reply[match.end() :])
        except ValueError:
            continue
        found.append((name, arguments))
    start = reply.find("[{")
    if start >= 0:
        try:
            calls, _ = decoder.raw_decode(reply[start:])
        except ValueError:
            calls = []
        found += [(call.get("name"), call.get("arguments")) for call in calls if isinstance(call, dict)]
    return any(
        called == name
        and isinstance(arguments, dict)
        and all(arguments.get(key) not in (None, "") for key in required)
        for called, arguments in found
    )


def find_final_number(text: str) -> str | None:
    """The number after the last `####`, or else the last number in the text, without its thousands commas and
    in one canonical form, so that `1,200.50` and `1200.5` match. None when the text holds no number."""
    marked = re.findall(r"####\s*\$?(-?[\d,]*\.?\d+)", text)
    found = marked or re.findall(r"-?[\d,]*\.?\d+", text)
    if not found:
        return None
    value = found[-1].replace(",", "")
    return str(float(value)).rstrip("0").rstrip(".") if "." in value else value.lstrip("+")


def find_choice(reply: str) -> int | None:
    """The index of the first choice letter in the reply, or None when it holds none."""
    found = re.search(f"[{CHOICE_LETTERS}]", reply)
    return None if found is None else CHOICE_LETTERS.index(found.group(0))


def build_sample(rows: Sequence[Mapping], count: int, rng: random.Random) -> list[Mapping]:
    """`count` rows drawn by `rng` without replacement, in the rows' own order."""
    return [rows[index] for index in sorted(rng.sample(range(len(rows)), count))]


def build_knowledge_prompt(row: Mapping) -> str:
    choices = "\n".join(f"{letter}. {choice}" for letter, choice in zip(CHOICE_LETTERS, row["choices"], strict=True))
    return f"{row['question']}\n{choices}{KNOWLEDGE_ASK}"


def read_maths_rows(cache_dir: str | None = None) -> datasets.Dataset:
    return datasets.load_dataset(MATHS_DATASET, "main", split="test", revision=MATHS_REVISION, cache_dir=cache_dir)


def read_knowledge_rows(cache_dir: str | None = None) -> datasets.Dataset:
    return datasets.load_dataset(
        KNOWLEDGE_DATASET, "all", split="test", revision=KNOWLEDGE_REVISION, cache_dir=cache_dir
    )


def load_greedy_model(
    path: str, device: str = "cuda", dtype: torch.dtype = torch.bfloat16
) -> tuple[PreTrainedModel, PreTrainedTokenizerBase]:
    """The model at `path`, a Hub ID or a directory, through the class `resolve_model_class` picks, and its
    tokenizer, padding on the left. The checkpoint's generation config is kept, where `load_model` drops it: its
    eos and any repetition penalty shape greedy replies, and the check's recorded numbers were taken under it."""
    tokenizer = AutoTokenizer.from_pretrained(path)
    tokenizer.padding_side = "left"
    model = resolve_model_class(path).from_pretrained(path).to(device=device, dtype=dtype).eval()
    return model, tokenizer


def draw_greedy_replies(
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizerBase,
    questions: Sequence[str],
    limit: int,
    tools: Sequence[dict] | None = None,
) -> list[str]:
    """The greedy reply to each question, asked as one user turn through the chat template with `tools` offered,
    in the order given, at most `limit` tokens each."""
    texts = [
        tokenizer.apply_chat_template(
            [{"role": "user", "content": question}], add_generation_prompt=True, tokenize=False, tools=tools
        )
        for question in questions
    ]
    replies = []
    for start in range(0, len(texts), BATCH_SIZE):
        inputs = tokenizer(
            texts[start : start + BATCH_SIZE], return_tensors="pt", padding=True, add_special_tokens=False
        ).to(model.device)
        with torch.no_grad():
            out = model.generate(
                **inputs, max_new_tokens=limit, do_sample=False, temperature=None, top_p=None, top_k=None
            )
        replies += tokenizer.batch_decode(out[:, inputs["input_ids"].shape[1] :], skip_special_tokens=True)
    return replies


def measure_general_ability(
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizerBase,
    model_name: str,
    count: int,
    cache_dir: str | None = None,
) -> dict:
    """The four parts on `count` maths and `count` knowledge questions, every instruction item and every tool
    prompt. Each part is `[right, asked]`, and `instructions_by_kind` the right ones of each kind of instruction."""
    rng = random.Random(SAMPLE_SEED)
    maths_rows = build_sample(read_maths_rows(cache_dir), count, rng)
    knowledge_rows = build_sample(read_knowledge_rows(cache_dir), count, rng)

    replies = draw_greedy_replies(model, tokenizer, [row["question"] + MATHS_ASK for row in maths_rows], MATHS_TOKENS)
    maths = sum(
        find_final_number(reply) == find_final_number(row["answer"])
        for row, reply in zip(maths_rows, replies, strict=True)
    )

    questions = [build_knowledge_prompt(row) for row in knowledge_rows]
    replies = draw_greedy_replies(model, tokenizer, questions, KNOWLEDGE_TOKENS)
    knowledge = sum(find_choice(reply) == row["answer"] for row, reply in zip(knowledge_rows, replies, strict=True))

    items = build_instruction_items()
    replies = draw_greedy_replies(model, tokenizer, [item["prompt"] for item in items], INSTRUCTION_TOKENS)
    by_kind: dict[str, int] = {}
    for item, reply in zip(items, replies, strict=True):
        by_kind[item["kind"]] = by_kind.get(item["kind"], 0) + is_instruction_followed(item, reply)

    calls = build_tool_calls()
    replies = draw_greedy_replies(model, tokenizer, [prompt for _, prompt in calls], TOOL_CALL_TOKENS, TOOLS)
    tools_right = sum(is_tool_called(name, reply) for (name, _), reply in zip(calls, replies, strict=True))

    return {
        "model": model_name,
        "maths_gsm8k": [maths, count],
        "knowledge_mmlu": [knowledge, count],
        "instructions": [sum(by_kind.values()), len(items)],
        "instructions_by_kind": by_kind,
        "tool_calls": [tools_right, len(calls)],
    }
