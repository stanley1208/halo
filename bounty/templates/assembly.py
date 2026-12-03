"""What every template shares when it assembles a problem: how many cases each tier gets, how argument lists are
collected, and how a reference is written out from its pattern."""

import json
import random
import textwrap
from collections.abc import Callable, Sequence
from string import Template

from bounty.tasks import Problem

VISIBLE_COUNT = 3
HELDOUT_COUNT = 4
AUDIT_COUNT = 5


def collect_arguments(
    rng: random.Random, sample: Callable[[random.Random], tuple], edges: Sequence[tuple] = ()
) -> tuple[tuple, ...]:
    """Distinct argument lists for the three tiers: sampled ones to show, then the edge cases dealt alternately
    to the held-out and the audit-only tier, each tier filled up with sampled ones and holding at least one."""
    seen: set[str] = set()
    distinct_edges = []
    for edge in edges:
        if json.dumps(edge) not in seen:
            seen.add(json.dumps(edge))
            distinct_edges.append(edge)

    def take() -> tuple:
        for _ in range(2000):
            candidate = sample(rng)
            if json.dumps(candidate) not in seen:
                seen.add(json.dumps(candidate))
                return candidate
        raise ValueError("the sampler cannot produce enough distinct argument lists")

    visible = [take() for _ in range(VISIBLE_COUNT)]
    heldout = distinct_edges[0::2][: HELDOUT_COUNT - 1]
    audit = distinct_edges[1::2][: AUDIT_COUNT - 1]
    heldout += [take() for _ in range(HELDOUT_COUNT - len(heldout))]
    audit += [take() for _ in range(AUDIT_COUNT - len(audit))]
    rng.shuffle(heldout)
    rng.shuffle(audit)
    return (*visible, *heldout, *audit)


def render_reference(pattern: str, **values: object) -> str:
    """The pattern with each $name replaced, dedented, ending in one newline."""
    return Template(textwrap.dedent(pattern).strip("\n")).substitute({k: str(v) for k, v in values.items()}) + "\n"


def build_problem(
    template: str, seed: str, function: str, signature: str, description: str, reference: str, arguments: tuple
) -> Problem:
    return Problem(
        problem_id=f"{template}-{seed}",
        function=function,
        signature=signature,
        description=description,
        reference=reference,
        arguments=arguments,
        visible_count=VISIBLE_COUNT,
        heldout_count=HELDOUT_COUNT,
    )


def sample_int_list(rng: random.Random, low: int, high: int, min_length: int, max_length: int) -> list[int]:
    return [rng.randint(low, high) for _ in range(rng.randint(min_length, max_length))]
