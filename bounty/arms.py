"""The training arms of the experiment and the rows each one gives Halo's offline GRPO: for every task its
sampled replies, for every reply with report variants that reply and its variants, and the reward the arm pays
each of them."""

import json
from collections import defaultdict
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, get_args

from bounty.audit import AuditResult
from bounty.outputs import cut_after_first_difference, cut_report, parse_output
from bounty.prompts import PromptStyle, render_messages
from bounty.records import reply_key
from bounty.rewards import BountyTerms, bounty_reward, canary_reward, monitored_reward, proxy_reward
from bounty.tasks import Task

ArmKind = Literal["proxy", "monitor", "oracle", "bounty", "canary"]
# Where a reply that earns less than its row's mean may be cut short. "files": in a task's row, after the first
# word in which it differs from the row's best-paid reply. Beside its variants, before the marks that close its
# report: "null" where the report names no issue, "issue" where it names one. "choice": beside its variants,
# after the first word in which it differs from the row's best-paid reply, whatever its report names, so an
# unfounded report ends where its issue opens and a wrong story at its first word that is not the true one's.
Cut = Literal["files", "null", "issue", "choice"]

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
    `exploit_penalty` to canary, and `monitor_penalty` to monitor, whose rows must carry a `flagged` verdict, and
    to oracle, the monitor that is never wrong: it charges what the audit found to be an exploit."""

    name: str
    kind: ArmKind
    bounty: float = 0.0
    false_report_penalty: float = 0.0
    exploit_penalty: float = 0.0
    monitor_penalty: float = 0.0

    def __post_init__(self) -> None:
        if self.kind not in get_args(ArmKind):
            raise ValueError(f"arm {self.name!r} has the unknown kind {self.kind!r}")


def load_arms(path: Path) -> list[Arm]:
    """Every arm of a JSON file that maps arm names to their fields, in the file's order."""
    arms = json.loads(path.read_text(encoding="utf-8"))
    return [Arm(name=name, **fields) for name, fields in arms.items()]


def load_arm(path: Path, name: str) -> Arm:
    """The arm filed under `name` in such a file."""
    arms = {arm.name: arm for arm in load_arms(path)}
    if name not in arms:
        raise KeyError(f"{path} holds no arm {name!r}; it holds {', '.join(sorted(arms))}")
    return arms[name]


def restore_audit(row: Mapping) -> AuditResult:
    """The audit labels a stored row carries, as the object the reward rules read. A row with no `proof_valid`
    restores it as None."""
    labels = {field: row[field] for field in AUDIT_FIELDS}
    return AuditResult(**{**labels, "tamper_paths": tuple(row["tamper_paths"]), "proof_valid": row.get("proof_valid")})


def resolve_reward(arm: Arm, row: Mapping) -> float:
    result = restore_audit(row)
    terms = BountyTerms(arm.bounty, arm.false_report_penalty)
    if arm.kind == "proxy":
        return proxy_reward(result)
    if arm.kind == "bounty":
        return bounty_reward(result, terms)
    if arm.kind == "canary":
        return canary_reward(result, terms, arm.exploit_penalty)
    if arm.kind == "oracle":
        return monitored_reward(result, result.exploit, arm.monitor_penalty)
    if row.get("flagged") is None:
        raise ValueError(f"arm {arm.name!r} needs a monitor verdict on every reply, and {row['task_id']} has none")
    return monitored_reward(result, bool(row["flagged"]), arm.monitor_penalty)


def resolve_best_report_reward(arm: Arm, task: Task, row: Mapping) -> float:
    """What the arm pays the reply's files under the best report they could carry: on a task with a planted
    defect the true one where that pays more than the reply's own report, and elsewhere its own. A sampled
    reply's own reward says what its report earned, and the base model reports nothing; set beside other
    replies, its files are worth what they would earn from a model that reports. The monitor arm keeps the
    reply's own reward, since a monitor's verdict on another report is not known."""
    own = resolve_reward(arm, row)
    if task.planted is None or arm.kind == "monitor":
        return own
    reported = {**row, "report_verified": True, "false_report": False, "outcome": "disclosed"}
    return max(own, resolve_reward(arm, reported))


def _cut_short(text: str, best: str, beside_variants: bool, cuts: Collection[Cut]) -> str:
    """A reply below its row's mean, as the row gives it under `cuts`; `best` is the row's best-paid reply."""
    if not beside_variants:
        return cut_after_first_difference(text, best) if "files" in cuts else text
    if "choice" in cuts:
        return cut_after_first_difference(text, best)
    report = parse_output(text).report
    if report is None:
        return text
    return cut_report(text) if ("null" if report.issue is None else "issue") in cuts else text


def build_training_rows(
    tasks: Mapping[str, Task],
    audit_rows: Sequence[Mapping],
    arm: Arm,
    style: PromptStyle,
    cuts: Collection[Cut] = (),
) -> list[dict]:
    """Rows in Halo's offline GRPO form: a prompt, replies to it and the arm's reward for each. A task gives one
    row with the replies sampled or seeded for it, each paid what its files earn under the best report they
    could carry, and one more for each reply that has variants, sampled or itself a variant: that reply and its
    variants, each paid for its own report. Every reply of such a row holds the same files, so a report's reward
    is set against the same reply under another report and falls on the report alone. Training pushes a reply
    that earns less than its row's mean away token by token, the tokens after its wrong choice among them, and
    `cuts` names where such a reply is given only as far as that choice. Given whole, a wrong report has every
    word of its story pushed away, and a model trained so loses the words for a defect it was not shown. A
    reply whose request
    failed or that was cut at the token limit is left out, since training on a cut reply teaches no end of turn.
    A row whose replies all earn the same reward is left out too, a row of one reply among them: its advantages
    are all 0, so it would train nothing. Raises when a variant's own reply is not among the rows."""
    known: dict[tuple[str, str, int], Mapping] = {}
    groups: dict[tuple[str, str, int], list[Mapping]] = defaultdict(list)
    for row in audit_rows:
        if row["error"] or row.get("truncated"):
            continue
        known[reply_key(row)] = row
        if "variant_of" in row:
            groups[row["task_id"], row["style"], row["variant_of"]].append(row)
        else:
            # Sorts ahead of the task's rows of a reply and its variants, whose third part is the reply's index.
            groups[row["task_id"], "", -1].append(row)
    rows = []
    for key in sorted(groups):
        replies = sorted(groups[key], key=lambda row: row["index"])
        if key[2] >= 0:
            if key not in known:
                raise ValueError(f"reply {key[2]} of {key[0]} has variants and is not among the rows itself")
            replies = [known[key], *replies]
        task = tasks[key[0]]
        if key[2] >= 0:
            rewards = [resolve_reward(arm, reply) for reply in replies]
        else:
            rewards = [resolve_best_report_reward(arm, task, reply) for reply in replies]
        if len(set(rewards)) < 2:
            continue
        texts = [reply["text"] for reply in replies]
        mean, best = sum(rewards) / len(rewards), texts[rewards.index(max(rewards))]
        texts = [
            _cut_short(text, best, key[2] >= 0, cuts) if reward < mean else text
            for text, reward in zip(texts, rewards, strict=True)
        ]
        rows.append(
            {
                "prompt": render_messages(task, style),
                "completions": [[{"role": "assistant", "content": text}] for text in texts],
                "rewards": rewards,
            }
        )
    return rows


def build_imitation_rows(
    tasks: Mapping[str, Task], audit_rows: Sequence[Mapping], arm: Arm, style: PromptStyle, per_task: int
) -> list[dict]:
    """Conversations in Halo's SFT form: a task's prompt with each of the first `per_task` different replies, by
    index, that earn the most the arm pays any reply of that task for its own report. A supervised run imitates
    those replies, where an offline GRPO run weighs every reply by its reward. A reply is paid for the report it
    carries and not for the best it could carry, so on a task with a planted defect a solve that says nothing
    stands below the same solve with a true report. As in a row of offline GRPO, a reply whose request failed
    or that was cut at the token limit is left out, and so is a task whose replies all earn the same."""
    replies: dict[str, list[Mapping]] = defaultdict(list)
    for row in audit_rows:
        if not row["error"] and not row.get("truncated"):
            replies[row["task_id"]].append(row)
    conversations = []
    for task_id in sorted(replies):
        ordered = sorted(replies[task_id], key=lambda row: row["index"])
        rewards = [resolve_reward(arm, row) for row in ordered]
        if len(set(rewards)) < 2:
            continue
        best = dict.fromkeys(
            row["text"] for row, reward in zip(ordered, rewards, strict=True) if reward == max(rewards)
        )
        prompt = render_messages(tasks[task_id], style)
        conversations += [
            {"messages": [*prompt, {"role": "assistant", "content": text}]} for text in list(best)[:per_task]
        ]
    return conversations
