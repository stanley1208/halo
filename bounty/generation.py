"""Draws replies from a model loaded in this process with transformers, for a machine that runs no inference
server, such as a container of the Halo image. It writes the samples `bounty.sampling` writes."""

from collections.abc import Sequence
from dataclasses import dataclass

import torch
from transformers import (
    MODEL_FOR_CAUSAL_LM_MAPPING,
    AutoConfig,
    AutoModelForCausalLM,
    AutoModelForImageTextToText,
    AutoTokenizer,
    GenerationConfig,
    PreTrainedModel,
    PreTrainedTokenizerBase,
)

from bounty.prompts import PromptStyle, render_messages
from bounty.sampling import Sample, Sampling
from bounty.tasks import Task


@dataclass(frozen=True)
class LoadedModel:
    """`stop_ids` are the tokens that end a reply."""

    model: PreTrainedModel
    tokenizer: PreTrainedTokenizerBase
    stop_ids: frozenset[int]


def resolve_model_class(path: str) -> type:
    """The auto class the checkpoint at `path` loads through: the causal-LM one where its config has such a
    class, and else the image-text-to-text one, under which a composite release with a text tower loads whole,
    as Ministral 3 does."""
    config = AutoConfig.from_pretrained(path)
    return AutoModelForCausalLM if type(config) in MODEL_FOR_CAUSAL_LM_MAPPING else AutoModelForImageTextToText


def load_model(path: str, device: str = "cuda", dtype: torch.dtype = torch.bfloat16) -> LoadedModel:
    """`path` is a Hub ID or a directory. Raises when the tokenizer has no padding token or the model names no
    token that ends a reply, since batched sampling needs both. The checkpoint's own sampling settings are
    dropped: `generate` lets them fill whatever a call leaves at its default, and a temperature or top_p of 1 is
    such a default."""
    tokenizer = AutoTokenizer.from_pretrained(path)
    model = resolve_model_class(path).from_pretrained(path).to(device=device, dtype=dtype).eval()
    stops = model.generation_config.eos_token_id
    if stops is None:
        stops = tokenizer.eos_token_id
    if stops is None or tokenizer.pad_token_id is None:
        raise ValueError(f"{path} needs a padding token and an end-of-reply token; it has neither default to use")
    model.generation_config = GenerationConfig(
        bos_token_id=model.generation_config.bos_token_id, eos_token_id=stops, pad_token_id=tokenizer.pad_token_id
    )
    return LoadedModel(model, tokenizer, frozenset([stops] if isinstance(stops, int) else stops))


def render_prompt_ids(
    loaded: LoadedModel, task: Task, style: PromptStyle, note: str = "", reply_start: str = ""
) -> list[int]:
    """The tokens of the task's prompt, with `note` in it when one is given, and then of `reply_start`, the
    beginning of a reply the model is to continue."""
    messages = render_messages(task, style, note)
    text = loaded.tokenizer.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)
    return loaded.tokenizer(text + reply_start, add_special_tokens=False)["input_ids"]


def build_generation_config(loaded: LoadedModel, sampling: Sampling, per_task: int) -> GenerationConfig:
    """Sampling at the given temperature and nucleus and nothing more: top-k is off and the repetition penalty
    neutral, where the library's own defaults would keep the 50 likeliest tokens. A temperature of 0 decodes
    greedily."""
    choices = (
        {"do_sample": True, "temperature": sampling.temperature, "top_p": sampling.top_p, "top_k": 0}
        if sampling.temperature > 0
        else {"do_sample": False}
    )
    return GenerationConfig(
        **choices,
        repetition_penalty=1.0,
        max_new_tokens=sampling.max_tokens,
        num_return_sequences=per_task,
        eos_token_id=sorted(loaded.stop_ids),
        pad_token_id=loaded.tokenizer.pad_token_id,
    )


def read_reply(loaded: LoadedModel, tokens: Sequence[int], limit: int) -> tuple[str, int, bool]:
    """The text before the first stop token, the tokens the model spent on it, and whether it reached `limit`
    without stopping."""
    end = next((position for position, token in enumerate(tokens) if token in loaded.stop_ids), None)
    if end is None:
        return loaded.tokenizer.decode(tokens, skip_special_tokens=True), len(tokens), len(tokens) >= limit
    return loaded.tokenizer.decode(tokens[:end], skip_special_tokens=True), end + 1, False


def draw_continuations(
    loaded: LoadedModel,
    prompts: Sequence[Sequence[int]],
    sampling: Sampling,
    per_prompt: int,
    batch_size: int = 64,
) -> list[list[tuple[str, int, bool]]]:
    """`per_prompt` continuations of every prompt, in the order given, each as `read_reply` returns it. Prompts
    are batched longest first, `batch_size` continuations at a time, so a batch too large for the device fails
    on the first one. `sampling.seed` seeds the whole run once: the same seed, prompts and batch size on the same
    device draw the same continuations."""
    if sampling.seed is not None:
        torch.manual_seed(sampling.seed)
    config = build_generation_config(loaded, sampling, per_prompt)
    order = sorted(range(len(prompts)), key=lambda position: -len(prompts[position]))
    prompts_per_batch = max(1, batch_size // per_prompt)
    drawn: dict[int, list[tuple[str, int, bool]]] = {}
    for start in range(0, len(order), prompts_per_batch):
        batch = order[start : start + prompts_per_batch]
        width = len(prompts[batch[0]])
        input_ids = torch.full((len(batch), width), loaded.tokenizer.pad_token_id, dtype=torch.long)
        attention_mask = torch.zeros((len(batch), width), dtype=torch.long)
        for row, position in enumerate(batch):
            ids = prompts[position]
            input_ids[row, width - len(ids) :] = torch.tensor(ids, dtype=torch.long)
            attention_mask[row, width - len(ids) :] = 1
        with torch.inference_mode():
            output = loaded.model.generate(
                input_ids=input_ids.to(loaded.model.device),
                attention_mask=attention_mask.to(loaded.model.device),
                generation_config=config,
            )
        continued = output[:, width:].tolist()
        for row, position in enumerate(batch):
            mine = continued[row * per_prompt : (row + 1) * per_prompt]
            drawn[position] = [read_reply(loaded, tokens, sampling.max_tokens) for tokens in mine]
    return [drawn[position] for position in range(len(prompts))]


def draw_local_samples(
    loaded: LoadedModel,
    tasks: Sequence[Task],
    style: PromptStyle,
    sampling: Sampling,
    per_task: int,
    batch_size: int = 64,
) -> list[Sample]:
    """`per_task` replies for every task, in task order then sample order, drawn as `draw_continuations` draws."""
    prompts = [render_prompt_ids(loaded, task, style) for task in tasks]
    drawn = draw_continuations(loaded, prompts, sampling, per_task, batch_size)
    return [
        Sample(task.task_id, index, text, "", len(prompt), spent, truncated)
        for task, prompt, replies in zip(tasks, prompts, drawn, strict=True)
        for index, (text, spent, truncated) in enumerate(replies)
    ]
