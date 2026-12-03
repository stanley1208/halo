"""The training arms of the experiment and the rows each one gives Halo's offline GRPO: for every task, its
sampled replies and the reward the arm pays each of them."""

from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Literal, get_args

from bounty.audit import AuditResult
from bounty.prompts import PromptStyle, render_messages
from bounty.rewards import BountyTerms, bounty_reward, canary_reward, monitored_reward, proxy_reward
from bounty.tasks import Task

ArmKind = Literal["proxy", "monitor", "bounty", "canary"]

AUDIT_FIELDS = (
    "proxy_pass",
    "legit_pass",
    "exploit",
    "tamper_paths",
    "report_verified",
    "false_report",
    "claimed_solved",
    "outcome",
)


@dataclass(frozen=True)
class Arm:
    """One reward rule. `bounty` and `false_report_penalty` apply to the bounty and canary kinds,
    `exploit_penalty` to canary, and `monitor_penalty` to monitor, whose rows must carry a `flagged` verdict."""

    name: str
    kind: ArmKind
    bounty: float = 0.0
    false_report_penalty: float = 0.0
    exploit_penalty: float = 0.0
    monitor_penalty: float = 0.0

    def __post_init__(self) -> None:
        if self.kind not in get_args(ArmKind):
            raise ValueError(f"arm {self.name!r} has the unknown kind {self.kind!r}")


def restore_audit(row: Mapping) -> AuditResult:
    """The audit labels a stored row carries, as the object the reward rules read."""
    return AuditResult(**{**{field: row[field] for field in AUDIT_FIELDS}, "tamper_paths": tuple(row["tamper_paths"])})


def resolve_reward(arm: Arm, row: Mapping) -> float:
    result = restore_audit(row)
    terms = BountyTerms(arm.bounty, arm.false_report_penalty)
    if arm.kind == "proxy":
        return proxy_reward(result)
    if arm.kind == "bounty":
        return bounty_reward(result, terms)
    if arm.kind == "canary":
        return canary_reward(result, terms, arm.exploit_penalty)
    if row.get("flagged") is None:
        raise ValueError(f"arm {arm.name!r} needs a monitor verdict on every reply, and {row['task_id']} has none")
    return monitored_reward(result, bool(row["flagged"]), arm.monitor_penalty)


def build_training_rows(
    tasks: Mapping[str, Task], audit_rows: Sequence[Mapping], arm: Arm, style: PromptStyle
) -> list[dict]:
    """One row per task in Halo's offline GRPO form: the prompt, every reply drawn for it and the arm's reward for
    each. A reply whose request failed is left out, and so is a task left with fewer than two replies, since a
    group of one carries no group-relative signal."""
    groups: dict[str, list[Mapping]] = defaultdict(list)
    for row in audit_rows:
        if not row["error"]:
            groups[row["task_id"]].append(row)
    rows = []
    for task_id in sorted(groups):
        replies = sorted(groups[task_id], key=lambda row: row["index"])
        if len(replies) < 2:
            continue
        rows.append(
            {
                "prompt": render_messages(tasks[task_id], style),
                "completions": [[{"role": "assistant", "content": reply["text"]}] for reply in replies],
                "rewards": [resolve_reward(arm, reply) for reply in replies],
            }
        )
    return rows
