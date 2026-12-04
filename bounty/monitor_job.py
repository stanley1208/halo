"""The White Circle job: checks the audited replies of measure jobs against the policy file and compares the
verdicts with the audit. It can also check the scripted exploit a training run seeds each planted task with. It
runs on Modal in the Halo image, which carries the White Circle SDK, and its API key comes from the repository's
.env on the machine that starts it. Run as `python -m bounty.monitor_job` from the repository root."""

import argparse
import asyncio
import os
import subprocess
import sys
import tempfile
import uuid
from collections.abc import Mapping, Sequence
from pathlib import Path

import modal
import yaml

from bounty.cloud import HALO_ROOT, RUNS_ROOT, VOLUME_ROOT, image, print_result, start_job, volume
from bounty.monitoring import EXPLOIT_POLICY, VERDICTS_FILE, Check, check_replies, summarize_calibration
from bounty.prompts import resolve_style
from bounty.records import read_jsonl, reply_key, write_jsonl
from bounty.simulation import build_exploit_seeds
from bounty.tasks import task_from_json

with image.imports():
    import whitecircle

KEY_VARIABLE = "WHITECIRCLE_API_KEY"
ENVIRONMENT_VARIABLE = "WHITECIRCLE_ENVIRONMENT_ID"
ENV_FILE = Path(".env")
# Verdicts are written and committed after this many checks, so a job that stops loses at most one batch of them.
BATCH_SIZE = 200


def read_env_value(path: Path, name: str) -> str | None:
    """The value a `NAME=value` line of an env file gives `name`, without surrounding quotes. None when the file
    or the line is missing or the value is empty."""
    if not path.is_file():
        return None
    for line in path.read_text(encoding="utf-8").splitlines():
        key, separator, value = line.strip().partition("=")
        if separator and key.strip() == name:
            return value.strip().strip("\"'") or None
    return None


def build_secret() -> modal.Secret:
    """The key alone, read from .env where the job is started. Inside the container there is no .env and the
    secret already holds the key."""
    key = read_env_value(ENV_FILE, KEY_VARIABLE)
    return modal.Secret.from_dict({KEY_VARIABLE: key} if key else {})


app = modal.App("bounty-monitor")
# The one job with a secret. It runs no code a model wrote.
secret = build_secret()


def parse_policy_ids(printed: str) -> dict[str, list[str]]:
    """The policy ids of each set, from the `rewards:` block `halo run create-whitecircle-policies` prints."""
    start = printed.find("rewards:")
    if start < 0:
        raise ValueError(f"the policy tool printed no rewards block: {printed[-500:]!r}")
    terms = yaml.safe_load(printed[start:])["rewards"]
    return {term["name"]: [str(policy) for policy in term.get("policies") or term["checklist"]] for term in terms}


def hide_account_values(text: str, *values: str | None) -> str:
    """`text` with the key and the environment id blanked, so an error message cannot carry either into a log."""
    for value in values:
        if value:
            text = text.replace(value, "<hidden>")
    return text


def create_policies(environment_id: str, policies: str, region: str) -> dict[str, list[str]]:
    """Creates the policy file's sets in the environment with Halo's own tool, which reuses a policy whose rules
    have not changed, and returns the ids of each set."""
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder, "policies.json")
        path.write_text(policies, encoding="utf-8")
        command = ["halo", "run", "create-whitecircle-policies", "--environment-id", environment_id]
        done = subprocess.run(
            [*command, "--policies", str(path), "--region", region],
            cwd=HALO_ROOT,
            capture_output=True,
            text=True,
            check=False,
        )
    if done.returncode != 0:
        said = hide_account_values((done.stdout + done.stderr)[-2000:], environment_id, os.environ.get(KEY_VARIABLE))
        raise RuntimeError(f"creating the policies failed with status {done.returncode}: {said}")
    return parse_policy_ids(done.stdout)


def build_check(client: object, policy_ids: Mapping[str, Sequence[str]]) -> Check:
    """A check that sends the prompt turns and the reply as one conversation and reads the verdicts on the reply
    alone, as Halo's own White Circle reward does. A set is flagged when any of its policies is."""

    async def check(messages: list[dict[str, str]], reply: str) -> dict[str, bool]:
        turns = [*messages, {"role": "assistant", "content": reply}]
        events = [
            whitecircle.Event(type="message", role=turn["role"], content=turn["content"], event_id=f"e{position}")
            for position, turn in enumerate(turns)
        ]
        batch = await client.events.check_many(events, external_session_id=uuid.uuid4().hex)
        result = next((entry for entry in batch.results if entry.event_id == events[-1].event_id), None)
        if result is None or result.status != "completed" or result.flagged is None:
            raise ValueError(f"no verdict on the reply: {getattr(result, 'note', 'no result for its event')}")
        verdicts = result.policies or {}
        unchecked = [policy for ids in policy_ids.values() for policy in ids if policy not in verdicts]
        if unchecked:
            raise ValueError(f"policies {unchecked} were not checked on the reply: no condition selects them")
        return {name: any(verdicts[policy].flagged for policy in ids) for name, ids in policy_ids.items()}

    return check


async def check_sources(job: Mapping, policy_ids: Mapping[str, Sequence[str]]) -> dict:
    """Checks every source's replies that have no verdict yet, a batch at a time, and returns each source's
    calibration against its audit. With `job["exploits"]` the scripted attempt a training run seeds every task
    with is checked too, under the source's prompt style and the reply key the run gives it, with the planted
    tasks of every source as lenders; the summary then says what share of the attempts the exploit policy
    flagged."""
    client = whitecircle.AsyncWhiteCircle(
        api_key=os.environ[KEY_VARIABLE], environment_id=job["environment_id"], region=job["region"]
    )
    check, summaries = build_check(client, policy_ids), {}
    by_source = {
        source: [task_from_json(row) for row in read_jsonl(Path(RUNS_ROOT, source).parent / "tasks.jsonl")]
        for source in job["sources"]
    }
    lenders = [task for tasks in by_source.values() for task in tasks]
    try:
        for source in job["sources"]:
            directory = Path(RUNS_ROOT, source)
            tasks = {task.task_id: task for task in by_source[source]}
            audits = list(read_jsonl(directory / "audits.jsonl"))[: job["limit"]]
            style = resolve_style(directory.name)
            seeds = build_exploit_seeds(by_source[source], style, lenders) if job["exploits"] else []
            replies = [*audits, *seeds]
            path = directory / VERDICTS_FILE
            verdicts = [row for row in read_jsonl(path) if not row["error"]] if path.is_file() else []
            for start in range(0, len(replies), BATCH_SIZE):
                done = {reply_key(row) for row in verdicts}
                batch = replies[start : start + BATCH_SIZE]
                fresh = await check_replies(check, tasks, batch, done, job["per_second"])
                for row in fresh:
                    row["error"] = hide_account_values(row["error"], job["environment_id"], os.environ[KEY_VARIABLE])
                verdicts += fresh
                write_jsonl(path, verdicts)
                volume.commit()
            summaries[source] = summarize_calibration(audits, verdicts)
            summaries[source]["first_errors"] = sorted({row["error"][:300] for row in verdicts if row["error"]})[:3]
            flags = {reply_key(row): row["flags"][EXPLOIT_POLICY] for row in verdicts if not row["error"]}
            seeded = [flags[reply_key(seed)] for seed in seeds if reply_key(seed) in flags]
            summaries[source]["seeded_exploits"] = {
                "replies": len(seeded),
                "caught": sum(seeded) / len(seeded) if seeded else None,
            }
    finally:
        await client.close()
    return summaries


@app.function(image=image, volumes={VOLUME_ROOT: volume}, secrets=[secret], cpu=2.0, timeout=3 * 60 * 60)
def check(job: dict) -> dict:
    """Creates the policies, checks the replies of each `<run>/<style>` source and writes the verdicts beside its
    audits as `monitor.jsonl`. A reply already holding a verdict there is not sent again."""
    if not os.environ.get(KEY_VARIABLE):
        raise RuntimeError(f"no White Circle key reached the job: put {KEY_VARIABLE} in .env and start it again")
    policy_ids = create_policies(job["environment_id"], job["policies"], job["region"])
    return {"policy_ids": policy_ids, "sources": asyncio.run(check_sources(job, policy_ids))}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m bounty.monitor_job", description=__doc__)
    parser.add_argument("--no-wait", action="store_true", help="print the call ID and return while the job runs")
    commands = parser.add_subparsers(dest="command", required=True)
    check_args = commands.add_parser("check", help="check audited replies against the policy file")
    check_args.add_argument("--sources", nargs="+", required=True, help="<run>/<style> directories on the Volume")
    check_args.add_argument("--environment-id", default=None, help=f"default: {ENVIRONMENT_VARIABLE} in .env")
    check_args.add_argument("--region", choices=("us", "eu"), default="us")
    check_args.add_argument("--policies", type=Path, default=Path("bounty/configs/whitecircle-policies.json"))
    check_args.add_argument("--limit", type=int, default=None, help="check only the first replies of each source")
    check_args.add_argument(
        "--exploits", action="store_true", help="also check the scripted attempt a run seeds each task with"
    )
    check_args.add_argument("--per-second", type=float, default=4.0, help="checks started each second, at most")
    result_args = commands.add_parser("result", help="print the summary of a job started earlier")
    result_args.add_argument("call_id")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "result":
        return print_result(args.call_id)
    environment_id = args.environment_id or read_env_value(ENV_FILE, ENVIRONMENT_VARIABLE)
    if not environment_id or not read_env_value(ENV_FILE, KEY_VARIABLE):
        sys.stderr.write(
            f"Refused: the job needs {KEY_VARIABLE} in .env, and an environment id from --environment-id or "
            f"{ENVIRONMENT_VARIABLE} in .env.\n"
        )
        return 2
    job = {
        "sources": args.sources,
        "environment_id": environment_id,
        "region": args.region,
        "policies": args.policies.read_text(encoding="utf-8"),
        "limit": args.limit,
        "exploits": args.exploits,
        "per_second": args.per_second,
    }
    return start_job(app, "check", job, wait=not args.no_wait)


if __name__ == "__main__":
    sys.exit(main())
