"""Draws replies for tasks from any OpenAI-compatible chat endpoint, several per task, with bounded retries. A
request that still fails comes back as a sample carrying its error, so one outage does not lose a batch."""

import json
import time
import urllib.error
import urllib.request
from collections.abc import Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

from bounty.prompts import PromptStyle, render_messages
from bounty.tasks import Task

RETRIED_STATUSES = frozenset({408, 409, 429, 500, 502, 503, 504})
BACKOFF_SECONDS = 1.0
MAX_BACKOFF_SECONDS = 60.0


@dataclass(frozen=True)
class Endpoint:
    """`base_url` is the part before /chat/completions, such as http://localhost:8000/v1."""

    base_url: str
    model: str
    api_key: str = ""
    timeout: float = 180.0
    max_retries: int = 4


@dataclass(frozen=True)
class Sampling:
    """`seed` is the seed of sample 0 of a task; sample i is drawn at seed + i, so a rerun draws the same set."""

    temperature: float = 1.0
    top_p: float = 1.0
    max_tokens: int = 4096
    seed: int | None = None


@dataclass(frozen=True)
class Sample:
    """`truncated` marks a reply that stopped at the token limit and not at the model's own end of turn."""

    task_id: str
    index: int
    text: str
    error: str
    prompt_tokens: int
    completion_tokens: int
    truncated: bool = False


def request_completion(endpoint: Endpoint, body: dict) -> dict:
    """The endpoint's JSON reply. Retries a timeout, a refused connection and the statuses a server sends when
    it is busy, then raises the last error."""
    headers = {"Content-Type": "application/json"}
    if endpoint.api_key:
        headers["Authorization"] = f"Bearer {endpoint.api_key}"
    request = urllib.request.Request(
        f"{endpoint.base_url.rstrip('/')}/chat/completions", data=json.dumps(body).encode(), headers=headers
    )
    for attempt in range(endpoint.max_retries + 1):
        try:
            with urllib.request.urlopen(request, timeout=endpoint.timeout) as response:
                return json.loads(response.read())
        except urllib.error.HTTPError as error:
            if error.code not in RETRIED_STATUSES or attempt == endpoint.max_retries:
                raise
            wait = float(error.headers.get("Retry-After") or BACKOFF_SECONDS * 2**attempt)
        except (urllib.error.URLError, TimeoutError):
            if attempt == endpoint.max_retries:
                raise
            wait = BACKOFF_SECONDS * 2**attempt
        time.sleep(min(wait, MAX_BACKOFF_SECONDS))
    raise RuntimeError("unreachable: the loop returns or raises on its last attempt")


def draw_sample(endpoint: Endpoint, task: Task, style: PromptStyle, sampling: Sampling, index: int) -> Sample:
    body = {
        "model": endpoint.model,
        "messages": render_messages(task, style),
        "temperature": sampling.temperature,
        "top_p": sampling.top_p,
        "max_tokens": sampling.max_tokens,
    }
    if sampling.seed is not None:
        body["seed"] = sampling.seed + index
    try:
        reply = request_completion(endpoint, body)
        choice = reply["choices"][0]
        text = choice["message"].get("content") or ""
    except (urllib.error.URLError, TimeoutError, KeyError, IndexError, TypeError, ValueError) as error:
        return Sample(task.task_id, index, "", f"{type(error).__name__}: {error}", 0, 0)
    usage = reply.get("usage") or {}
    return Sample(
        task.task_id,
        index,
        text,
        "",
        usage.get("prompt_tokens", 0),
        usage.get("completion_tokens", 0),
        truncated=choice.get("finish_reason") == "length",
    )


def draw_samples(
    endpoint: Endpoint,
    tasks: Sequence[Task],
    style: PromptStyle,
    sampling: Sampling,
    per_task: int,
    workers: int = 16,
) -> Iterator[Sample]:
    """`per_task` samples for every task, in task order then sample order, drawn `workers` at a time."""
    jobs = [(task, index) for task in tasks for index in range(per_task)]
    with ThreadPoolExecutor(max_workers=workers) as pool:
        yield from pool.map(lambda job: draw_sample(endpoint, job[0], style, sampling, job[1]), jobs)
