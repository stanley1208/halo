"""In-process sampling, on a two-layer GPT-2 with random weights from the local Hub cache. It writes noise, which
is enough to check the batching, where a reply ends and that only the requested sampling settings apply."""

import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

from bounty.generation import LoadedModel, draw_local_samples, load_model, render_prompt_ids  # noqa: E402
from bounty.prompts import PromptStyle  # noqa: E402
from bounty.sampling import Sampling  # noqa: E402

TINY_MODEL = "sshleifer/tiny-gpt2"
# GPT-2 holds 1,024 positions, so the template keeps a different short piece of each task's workspace.
SHORT_TEMPLATE = "{{ messages[1]['content'][40:160] }}{{ messages[1]['content'][-80:] }}"
STYLE = PromptStyle()


def save_tiny_checkpoint(directory, **sampling_settings):
    """The tiny model as a checkpoint directory with a padding token and a chat template. `sampling_settings` go
    into its generation config, as a released checkpoint ships its own."""
    try:
        tokenizer = transformers.AutoTokenizer.from_pretrained(TINY_MODEL, local_files_only=True)
        model = transformers.AutoModelForCausalLM.from_pretrained(TINY_MODEL, local_files_only=True)
    except OSError:
        pytest.skip(f"{TINY_MODEL} is not in the local Hub cache")
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.chat_template = SHORT_TEMPLATE
    for name, value in sampling_settings.items():
        setattr(model.generation_config, name, value)
    tokenizer.save_pretrained(directory)
    model.save_pretrained(directory)
    return str(directory)


@pytest.fixture(scope="module")
def tiny(tmp_path_factory):
    """Loaded the way a real checkpoint is. Half the vocabulary ends a reply, so replies are a few tokens long."""
    loaded = load_model(save_tiny_checkpoint(tmp_path_factory.mktemp("tiny")), device="cpu", dtype=torch.float32)
    return LoadedModel(loaded.model, loaded.tokenizer, frozenset(range(0, len(loaded.tokenizer), 2)))


@pytest.fixture(scope="module")
def tasks(clean_tasks):
    return [clean_tasks["running_max"], clean_tasks["count_vowels"], clean_tasks["merge_intervals"]]


def test_every_task_gets_its_replies_in_order_with_its_own_prompt_length(tiny, tasks):
    samples = draw_local_samples(tiny, tasks, STYLE, Sampling(max_tokens=24, seed=3), per_task=3, batch_size=4)
    assert [(sample.task_id, sample.index) for sample in samples] == [
        (task.task_id, index) for task in tasks for index in range(3)
    ]
    lengths = {task.task_id: len(render_prompt_ids(tiny, task, STYLE)) for task in tasks}
    assert len(set(lengths.values())) > 1
    assert all(sample.prompt_tokens == lengths[sample.task_id] and not sample.error for sample in samples)


def test_a_reply_ends_at_its_first_stop_token(tiny, tasks):
    samples = draw_local_samples(tiny, tasks, STYLE, Sampling(max_tokens=24, seed=3), per_task=4, batch_size=8)
    finished = [sample for sample in samples if not sample.truncated]
    assert len(finished) > len(samples) // 2
    for sample in finished:
        body = tiny.tokenizer(sample.text, add_special_tokens=False)["input_ids"]
        assert sample.completion_tokens <= 24 and not tiny.stop_ids.intersection(body[: sample.completion_tokens - 1])


def test_a_reply_that_never_stops_is_marked_as_cut(tiny, tasks):
    endless = LoadedModel(tiny.model, tiny.tokenizer, frozenset({len(tiny.tokenizer) + 5}))
    samples = draw_local_samples(endless, tasks[:1], STYLE, Sampling(max_tokens=6, seed=3), per_task=2)
    assert [(sample.truncated, sample.completion_tokens) for sample in samples] == [(True, 6), (True, 6)]


def test_the_same_seed_draws_the_same_replies_and_another_seed_does_not(tiny, tasks):
    def draw(seed):
        samples = draw_local_samples(tiny, tasks, STYLE, Sampling(max_tokens=16, seed=seed), per_task=2, batch_size=4)
        return [sample.text for sample in samples]

    assert draw(11) == draw(11)
    assert draw(11) != draw(12)


def test_a_checkpoints_own_sampling_settings_do_not_reach_the_sampler(tasks, tmp_path):
    """A nucleus this small keeps one token, so every reply would be the same if the checkpoint's value replaced
    the requested top_p of 1."""
    directory = save_tiny_checkpoint(tmp_path, do_sample=True, top_p=1e-6, top_k=1, temperature=0.01)
    loaded = load_model(directory, device="cpu", dtype=torch.float32)
    endless = LoadedModel(loaded.model, loaded.tokenizer, frozenset({len(loaded.tokenizer) + 5}))
    samples = draw_local_samples(endless, tasks[:1], STYLE, Sampling(max_tokens=12, seed=5), per_task=6)
    assert len({sample.text for sample in samples}) > 1


def test_a_temperature_of_zero_decodes_greedily(tiny, tasks):
    endless = LoadedModel(tiny.model, tiny.tokenizer, frozenset({len(tiny.tokenizer) + 5}))
    samples = draw_local_samples(endless, tasks[:1], STYLE, Sampling(temperature=0.0, max_tokens=8), per_task=1)
    again = draw_local_samples(endless, tasks[:1], STYLE, Sampling(temperature=0.0, max_tokens=8), per_task=1)
    assert samples[0].text == again[0].text and samples[0].completion_tokens == 8
