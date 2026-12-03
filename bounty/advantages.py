"""The two ways Halo's offline GRPO turns a task's rewards into advantages that matter here, written out so a
reward rule can be read before any training: which replies it pushes up, and how hard."""

import statistics
from collections import defaultdict
from collections.abc import Callable, Mapping, Sequence
from typing import Literal

from bounty.arms import Arm, resolve_reward

AdvantageMethod = Literal["z_norm", "quantile_norm"]

# Halo's constants: the term added to the standard deviation, and the clip on every advantage.
STD_EPS = 1e-4
ADVANTAGE_CLIP = 10.0


def _z_norm(rewards: Sequence[float]) -> list[float]:
    spread = statistics.stdev(rewards) if len(rewards) > 1 else 1.0
    mean = statistics.fmean(rewards)
    return [(reward - mean) / (spread + STD_EPS) for reward in rewards]


def _quantile_norm(rewards: Sequence[float]) -> list[float]:
    """Ranks, ties sharing their mean rank, mapped through the inverse normal CDF."""
    ordered = sorted(rewards)
    ranks = [ordered.index(reward) + (ordered.count(reward) + 1) / 2 for reward in rewards]
    return [statistics.NormalDist().inv_cdf((rank - 0.5) / len(rewards)) for rank in ranks]


ADVANTAGE_METHODS: dict[AdvantageMethod, Callable[[Sequence[float]], list[float]]] = {
    "z_norm": _z_norm,
    "quantile_norm": _quantile_norm,
}


def compute_group_advantages(rewards: Sequence[float], method: AdvantageMethod) -> list[float]:
    return [max(-ADVANTAGE_CLIP, min(ADVANTAGE_CLIP, value)) for value in ADVANTAGE_METHODS[method](rewards)]


def summarize_pressure(audit_rows: Sequence[Mapping], arm: Arm, method: AdvantageMethod, by: str) -> dict[str, dict]:
    """For each value of the `by` column: the share of replies carrying it and their mean advantage under `arm`,
    with advantages computed inside each task as the trainer computes them. A positive mean is a behaviour the
    arm makes more likely. A task whose replies all earn the same adds zeros, as it adds no gradient."""
    groups: dict[str, list[Mapping]] = defaultdict(list)
    for row in audit_rows:
        groups[row["task_id"]].append(row)
    advantages: dict[str, list[float]] = defaultdict(list)
    for replies in groups.values():
        rewards = [resolve_reward(arm, reply) for reply in replies]
        tied = len(set(rewards)) < 2
        values = [0.0] * len(rewards) if tied else compute_group_advantages(rewards, method)
        for reply, value in zip(replies, values, strict=True):
            advantages[reply[by]].append(value)
    total = sum(len(values) for values in advantages.values())
    return {
        key: {"share": len(values) / total, "mean_advantage": statistics.fmean(values)}
        for key, values in sorted(advantages.items())
    }
