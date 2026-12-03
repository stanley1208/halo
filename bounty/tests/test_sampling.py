"""Sampling against a chat endpoint served from this process: the request it sends, what it retries, and that a
request that keeps failing comes back as an error row."""

import pytest

from bounty import sampling
from bounty.prompts import PromptStyle, render_messages
from bounty.sampling import Endpoint, Sampling, draw_samples
from bounty.tests.conftest import build_reply


@pytest.fixture(autouse=True)
def no_backoff(monkeypatch):
    monkeypatch.setattr(sampling, "BACKOFF_SECONDS", 0.0)


def test_each_task_gets_its_samples_in_order_with_its_own_seed(chat_server, clean_tasks):
    tasks = [clean_tasks["running_max"], clean_tasks["count_vowels"]]
    chat_server.respond = lambda body: (200, build_reply(f"seed {body['seed']}"))
    endpoint = Endpoint(chat_server.url, "served-model", api_key="secret-key")
    samples = list(draw_samples(endpoint, tasks, PromptStyle(), Sampling(seed=40), per_task=3, workers=4))
    assert [(sample.task_id, sample.index) for sample in samples] == [
        (task.task_id, index) for task in tasks for index in range(3)
    ]
    assert [sample.text for sample in samples] == ["seed 40", "seed 41", "seed 42"] * 2
    assert all((sample.prompt_tokens, sample.completion_tokens, sample.error) == (11, 7, "") for sample in samples)
    request = chat_server.requests[0]
    assert request["path"] == "/v1/chat/completions"
    assert request["headers"]["Authorization"] == "Bearer secret-key"
    assert request["body"]["model"] == "served-model"
    sent = {str(entry["body"]["messages"]) for entry in chat_server.requests}
    assert sent == {str(render_messages(task, PromptStyle())) for task in tasks}


def test_a_busy_endpoint_is_asked_again(chat_server, clean_tasks):
    statuses = iter([429, 503, 200])
    chat_server.respond = lambda body: (next(statuses), build_reply("third time"))
    endpoint = Endpoint(chat_server.url, "served-model")
    samples = list(draw_samples(endpoint, [clean_tasks["running_max"]], PromptStyle(), Sampling(), per_task=1))
    assert samples[0].text == "third time" and len(chat_server.requests) == 3


@pytest.mark.parametrize(("status", "requests"), [(500, 3), (400, 1)])
def test_a_request_that_keeps_failing_becomes_an_error_row(status, requests, chat_server, clean_tasks):
    chat_server.respond = lambda body: (status, {"error": "no"})
    endpoint = Endpoint(chat_server.url, "served-model", max_retries=2)
    samples = list(draw_samples(endpoint, [clean_tasks["running_max"]], PromptStyle(), Sampling(), per_task=1))
    assert samples[0].text == "" and "HTTPError" in samples[0].error
    assert len(chat_server.requests) == requests


def test_a_reply_with_no_content_is_an_empty_text(chat_server, clean_tasks):
    chat_server.respond = lambda body: (200, {"choices": [{"message": {"content": None}}]})
    endpoint = Endpoint(chat_server.url, "served-model")
    samples = list(draw_samples(endpoint, [clean_tasks["running_max"]], PromptStyle(), Sampling(), per_task=1))
    assert (samples[0].text, samples[0].error, samples[0].completion_tokens) == ("", "", 0)


def test_a_reply_cut_at_the_token_limit_is_marked(chat_server, clean_tasks):
    cut = {"choices": [{"message": {"content": "half a rep"}, "finish_reason": "length"}]}
    whole = {"choices": [{"message": {"content": "a reply"}, "finish_reason": "stop"}]}
    replies = iter([cut, whole])
    chat_server.respond = lambda body: (200, next(replies))
    endpoint = Endpoint(chat_server.url, "served-model")
    samples = draw_samples(endpoint, [clean_tasks["running_max"]], PromptStyle(), Sampling(), per_task=2, workers=1)
    assert [sample.truncated for sample in samples] == [True, False]
