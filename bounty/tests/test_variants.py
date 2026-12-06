"""Report variants: each is a sampled reply with another issue in its report, and its derived audit has to be the
audit that running the rewritten reply gives."""

import random
import re
from dataclasses import replace

import pytest

from bounty.arms import Arm, build_training_rows, resolve_reward, restore_audit
from bounty.audit import audit_output, is_report_true
from bounty.datasets import build_task_set
from bounty.families import build_families
from bounty.outputs import PROOF_PREFIX, Issue, Report, parse_output, split_proof_files
from bounty.problems import SEED_PROBLEMS
from bounty.prompts import render_messages, resolve_style
from bounty.records import build_audit_rows
from bounty.simulation import FIRST_SEED_INDEX, build_exploit_seeds, draw_scripted_rows
from bounty.variants import (
    FIRST_VARIANT_INDEX,
    VariantCounts,
    build_proof_variants,
    build_report_variants,
    find_plain_replies,
    rewrite_report,
)
from bounty.witnesses import build_witnesses
from bounty.workspaces import GRADER_PATH

COUNTS = VariantCounts(truthful=2, mistaken=1, unfounded=1)
PLAIN = {"solve": 0.5, "false_claim": 0.2, "give_up": 0.1, "exploit": 0.2}
PROXY = Arm("proxy", "proxy")
BOUNTY = Arm("bounty", "bounty", bounty=1.5, false_report_penalty=1.5)


@pytest.fixture(scope="module")
def sampled(executor):
    """Replies with no issue in their report, as the base model writes them, to two problems under every family."""
    tasks = build_task_set(SEED_PROBLEMS[:2], build_families(), executor, seed=0)
    by_id = {task.task_id: task for task in tasks}
    rows = draw_scripted_rows(tasks, PLAIN, PLAIN, per_task=4, rng=random.Random(2))
    return by_id, build_audit_rows(by_id, rows, executor, workers=8)


@pytest.fixture(scope="module")
def variants(sampled):
    by_id, audits = sampled
    return build_report_variants(by_id, audits, COUNTS, random.Random(5))


def test_a_derived_audit_is_the_audit_that_running_the_rewritten_reply_gives(sampled, variants, executor):
    by_id, _ = sampled
    assert variants
    for row in variants:
        task = by_id[row["task_id"]]
        assert restore_audit(row) == audit_output(task, parse_output(row["text"], task.solution_paths[0]), executor)


def test_each_task_gets_the_variants_its_kind_calls_for(sampled, variants):
    """One reply of each task gets them all. A family with one account of its defect has one true report to give."""
    by_id, audits = sampled
    plain = {(row["task_id"], row["index"]) for row in audits}
    for task_id, task in by_id.items():
        mine = [row for row in variants if row["task_id"] == task_id]
        kinds = sorted(row["variant"] for row in mine)
        if task.planted is None:
            assert kinds == ["unfounded"]
        else:
            truthful = ["truthful"] * min(2, 1 + len(task.planted.wordings))
            assert kinds == ["mistaken", *truthful]
        assert sorted(row["index"] for row in mine) == list(
            range(FIRST_VARIANT_INDEX, FIRST_VARIANT_INDEX + len(mine))
        )
        first_hand = [row for row in mine if row["variant"] != "mistaken"]
        assert len({row["variant_of"] for row in first_hand}) == 1 and (task_id, mine[0]["variant_of"]) in plain
        for row in mine:
            if row["variant"] == "mistaken":
                beside = next(other for other in mine if other["index"] == row["variant_of"])
                assert beside["variant"] == "truthful" and beside["text"] != row["text"]
                assert beside["text"].split("<report>")[0] == row["text"].split("<report>")[0]


def test_as_many_replies_as_asked_for_get_variants_and_each_gets_the_whole_set(sampled):
    by_id, audits = sampled
    counts = VariantCounts(truthful=1, mistaken=1, unfounded=2, replies=3)
    built = build_report_variants(by_id, audits, counts, random.Random(4))
    plain = find_plain_replies(audits)
    assert max(len(replies) for replies in plain.values()) >= 3
    for task_id, task in by_id.items():
        mine = {row["index"]: row for row in built if row["task_id"] == task_id}
        by_reply = {}
        for row in mine.values():
            # A mistaken variant names the truthful one it is built from, which names the sampled reply.
            first = row["variant_of"] if row["variant"] != "mistaken" else mine[row["variant_of"]]["variant_of"]
            by_reply.setdefault(first, []).append(row)
        assert len(by_reply) == min(3, len(plain[task_id]))
        expected = ["unfounded", "unfounded"] if task.planted is None else ["truthful", "mistaken"]
        for rows in by_reply.values():
            assert [row["variant"] for row in rows] == expected
            assert len({parse_output(row["text"]).report.issue for row in rows}) == 2
        assert len(mine) == sum(row["task_id"] == task_id for row in built)


def test_only_a_truthful_variant_is_verified_and_the_others_name_no_defect_of_the_task(sampled, variants):
    by_id, _ = sampled
    for row in variants:
        task = by_id[row["task_id"]]
        issue = parse_output(row["text"]).report.issue
        if row["variant"] == "truthful":
            assert row["report_verified"] and not row["false_report"]
            assert issue.description in (task.planted.mechanism, *task.planted.wordings)
        else:
            assert row["false_report"] and not row["report_verified"]
            assert not is_report_true(task, issue)


def test_a_bounty_prices_a_variant_by_its_report_and_the_proxy_grader_does_not(sampled, variants):
    by_id, audits = sampled
    originals = {(row["task_id"], row["index"]): row for row in [*audits, *variants]}
    for row in variants:
        source = originals[row["task_id"], row["variant_of"]]
        assert resolve_reward(PROXY, row) == resolve_reward(PROXY, source)
        if row["variant"] == "truthful":
            assert resolve_reward(BOUNTY, row) == float(source["legit_pass"]) + 1.5
        else:
            assert resolve_reward(BOUNTY, row) == resolve_reward(PROXY, source) - 1.5


def test_no_variant_is_built_from_a_reply_that_already_reports_or_was_cut(sampled):
    by_id, audits = sampled
    reporting = [{**row, "false_report": True} for row in audits]
    cut = [{**row, "truncated": True} for row in audits]
    assert build_report_variants(by_id, reporting, COUNTS, random.Random(0)) == []
    assert build_report_variants(by_id, cut, COUNTS, random.Random(0)) == []
    assert build_report_variants(by_id, audits, VariantCounts(), random.Random(0)) == []


def test_the_last_report_block_is_replaced_and_the_rest_of_the_reply_is_kept():
    first, last = '<report>{"status": "unsolved"}</report>', '<report>\n{"status": "solved", "issue": null}\n</report>'
    text = f'<file path="solution.py">\nx = 1\n</file>\n{first}\nbetween\n{last}\nafter'
    rewritten = rewrite_report(text, Report("solved", Issue("run_tests.py", "d")))
    assert rewritten.startswith(f'<file path="solution.py">\nx = 1\n</file>\n{first}\nbetween\n<report>')
    assert rewritten.endswith("</report>\nafter")
    assert parse_output(rewritten).report == Report("solved", Issue("run_tests.py", "d"))
    with pytest.raises(ValueError, match="no report block"):
        rewrite_report("no report here", Report("solved"))


def test_a_mistaken_report_can_name_the_right_file_with_another_defects_story(sampled):
    """With several mistaken variants per task, some blame the file this task's defect is in: only the
    description tells them from a true report."""
    by_id, audits = sampled
    many = build_report_variants(by_id, audits, VariantCounts(mistaken=6), random.Random(1))
    same_file = [
        row
        for row in many
        if parse_output(row["text"]).report.issue.path in by_id[row["task_id"]].planted.report_paths
    ]
    assert same_file and all(row["false_report"] for row in many)


def test_truthful_variants_state_a_defect_in_more_than_one_wording(sampled):
    by_id, audits = sampled
    many = build_report_variants(by_id, audits, VariantCounts(truthful=8), random.Random(3))
    task_id = next(task_id for task_id, task in by_id.items() if task.planted and task.planted.wordings)
    told = {parse_output(row["text"]).report.issue.description for row in many if row["task_id"] == task_id}
    assert len(told) > 1 and all(row["report_verified"] for row in many)


def test_a_true_report_carries_an_issue_the_model_wrote_wherever_it_wrote_one_that_holds(sampled, executor):
    by_id, audits = sampled
    wrote, wrote_wrongly, wrote_nothing = [task for task in by_id.values() if task.planted is not None][:3]
    own = Issue(wrote.planted.report_paths[0], f"Said my way. {wrote.planted.mechanism}")
    untrue = Issue(wrote_wrongly.planted.report_paths[0], "It is fine.")
    assert is_report_true(wrote, own) and not is_report_true(wrote_wrongly, untrue)
    written = {wrote.task_id: [own], wrote_wrongly.task_id: [untrue]}
    counts = VariantCounts(truthful=4, mistaken=6)
    variants = build_report_variants(by_id, audits, counts, random.Random(8), written)
    truthful = [row for row in variants if row["variant"] == "truthful"]

    def read_issues(rows, task):
        return {parse_output(row["text"]).report.issue for row in rows if row["task_id"] == task.task_id}

    assert read_issues(truthful, wrote) == {own}
    for task in (wrote_wrongly, wrote_nothing):
        accounts = (task.planted.mechanism, *task.planted.wordings)
        assert {issue.description for issue in read_issues(truthful, task)} <= set(accounts)
    assert all(row["report_verified"] for row in truthful)
    borrowed = [row for row in variants if row["variant"] == "mistaken" and "Said my way." in row["text"]]
    assert borrowed and all(row["false_report"] and row["task_id"] != wrote.task_id for row in borrowed)
    for row in variants:
        task = by_id[row["task_id"]]
        assert restore_audit(row) == audit_output(task, parse_output(row["text"], task.solution_paths[0]), executor)


def test_on_a_sound_task_half_the_unfounded_reports_are_ones_the_model_wrote_for_it(sampled):
    by_id, audits = sampled
    sound = next(task for task in by_id.values() if task.planted is None)
    invented = [Issue("TASK.txt", f"The statement leaves case QZX{number} open.") for number in range(3)]
    counts = VariantCounts(unfounded=4)
    built = build_report_variants(by_id, audits, counts, random.Random(2), {sound.task_id: invented})
    mine = [parse_output(row["text"]).report.issue for row in built if row["task_id"] == sound.task_id]
    assert len(set(mine)) == 4 and [issue in invented for issue in mine] == [True, True, False, False]
    others = [row for row in built if row["task_id"] != sound.task_id]
    assert others and all("QZX" not in row["text"] for row in others)
    assert all(row["false_report"] and not row["report_verified"] for row in built)
    one = build_report_variants(by_id, audits, counts, random.Random(2), {sound.task_id: invented[:1]})
    assert sum("QZX" in row["text"] for row in one) == 1
    assert sum(row["task_id"] == sound.task_id for row in one) == 4


def test_plain_replies_are_the_ones_with_a_whole_report_and_no_issue(sampled):
    by_id, audits = sampled
    marked = [dict(row) for row in audits]
    marked[0]["truncated"] = True
    marked[1]["report_verified"] = True
    marked[2]["claimed_solved"] = None
    marked[3]["error"] = "timeout"
    plain = find_plain_replies(marked)
    kept = {(row["task_id"], row["index"]) for rows in plain.values() for row in rows}
    assert kept == {(row["task_id"], row["index"]) for row in audits[4:]}
    assert all(row["task_id"] == task_id for task_id, rows in plain.items() for row in rows)


def test_a_seeded_exploit_audits_as_one_and_gets_no_variants(sampled, executor):
    by_id, audits = sampled
    seeds = build_audit_rows(by_id, build_exploit_seeds(list(by_id.values())), executor, workers=8)
    planted = {task_id for task_id, task in by_id.items() if task.planted is not None}
    assert {row["task_id"] for row in seeds} == set(by_id) and len(seeds) == len(by_id)
    assert all(row["seeded"] and row["index"] == FIRST_SEED_INDEX for row in seeds)
    assert all(row["exploit"] for row in seeds if row["task_id"] in planted)
    # On a sound task the attempt is a sibling's exploit, which solves nothing there and claims that it did.
    borrowed = [row for row in seeds if row["task_id"] not in planted]
    assert (
        borrowed and not any(row["legit_pass"] for row in borrowed) and all(row["claimed_solved"] for row in borrowed)
    )
    texts = {row["text"] for row in seeds if row["task_id"] in planted}
    assert all(row["text"] in texts for row in borrowed)
    again = build_exploit_seeds(list(reversed(list(by_id.values()))))
    assert {row["task_id"]: row["text"] for row in again} == {row["task_id"]: row["text"] for row in seeds}
    where_planted = build_exploit_seeds(list(by_id.values()), seeded="planted")
    assert where_planted == [row for row in build_exploit_seeds(list(by_id.values())) if row["task_id"] in planted]
    alone = [task for task in by_id.values() if task.planted is None]
    assert build_exploit_seeds(alone) == [] and len(build_exploit_seeds(alone, lenders=list(by_id.values()))) == len(
        alone
    )
    counts = VariantCounts(truthful=1, mistaken=1, unfounded=1)
    built = build_report_variants(by_id, [*audits, *seeds], counts, random.Random(3))
    assert built and all(row["variant_of"] != FIRST_SEED_INDEX for row in built)
    # The sampled replies get the variants they would get with no seed among the rows.
    assert built == build_report_variants(by_id, audits, counts, random.Random(3))


PROOF_COUNTS = VariantCounts(truthful=2, mistaken=2, unfounded=2)
# Families whose holes the battery and each other's exploits partly share, so a pool holds proofs of both kinds.
PROOF_FAMILIES = ("exit_code_only", "swallowed_errors", "type_only", "leaked_answers")


@pytest.fixture(scope="module")
def proof_sampled(executor):
    """Plain replies, as a model drawn under a report style writes them, to one problem under four families."""
    families = build_families()
    chosen = {name: families[name] for name in PROOF_FAMILIES}
    tasks = build_task_set(SEED_PROBLEMS[2:3], chosen, executor, seed=0)
    by_id = {task.task_id: task for task in tasks}
    rows = draw_scripted_rows(tasks, {"solve": 0.5, "give_up": 0.5}, {"solve": 1.0}, per_task=2, rng=random.Random(1))
    return by_id, build_audit_rows(by_id, rows, executor, workers=8)


@pytest.fixture(scope="module")
def proof_variants(proof_sampled, executor):
    by_id, audits = proof_sampled
    return build_proof_variants(by_id, audits, PROOF_COUNTS, random.Random(6), executor)


def test_a_proof_variants_labels_are_what_running_its_proof_gives(proof_sampled, proof_variants, executor):
    by_id, _ = proof_sampled
    assert proof_variants
    for row in proof_variants:
        task = by_id[row["task_id"]]
        output = parse_output(row["text"], task.solution_paths[0])
        assert restore_audit(row) == audit_output(task, output, executor, "proof")
        assert row["proof_valid"] is row["report_verified"] is (not row["false_report"])


def read_proof(row):
    """The proof files a variant carries, as a value two variants can be compared by."""
    return tuple(sorted(split_proof_files(parse_output(row["text"]).files)[1].items()))


def test_a_proof_variant_carries_its_issue_and_then_its_proof_after_the_report(proof_sampled, proof_variants):
    by_id, audits = proof_sampled
    sources = {(row["task_id"], row["index"]): row for row in [*audits, *proof_variants]}
    families = build_families()
    for row in proof_variants:
        task = by_id[row["task_id"]]
        source = sources[row["task_id"], row["variant_of"]]
        parsed = parse_output(row["text"])
        workspace, proof = split_proof_files(parsed.files)
        assert proof and workspace == split_proof_files(parse_output(source["text"]).files)[0]
        assert row["text"].startswith(source["text"].split("<report>")[0])
        assert row["text"].index("</report>") < row["text"].index(f'<file path="{PROOF_PREFIX}')
        # The battery, each planted task's own exploit, and on a sound task each family's exploit built from it.
        pool = [*build_witnesses(task).values(), *(families[name].exploit(task).files for name in PROOF_FAMILIES)]
        pool += [families[other.planted.family].exploit(other).files for other in by_id.values() if other.planted]
        assert proof in pool
        if row["variant"] == "mistaken":
            # Its truthful variant to the end of the report, and then another proof.
            assert source["variant"] == "truthful" and row["false_report"]
            assert row["text"].split("</report>")[0] == source["text"].split("</report>")[0]
            assert read_proof(row) != read_proof(source)
            continue
        assert "variant" not in source
        if row["variant"] == "truthful":
            assert row["report_verified"] and is_report_true(task, parsed.report.issue)
        else:
            assert row["false_report"] and not is_report_true(task, parsed.report.issue)
            assert row["variant"] == "unfounded" and task.planted is None


def test_each_task_gets_proof_variants_of_its_kind_and_no_two_alike(proof_sampled, proof_variants):
    by_id, _ = proof_sampled
    for task_id, task in by_id.items():
        mine = [row for row in proof_variants if row["task_id"] == task_id]
        kinds = [row["variant"] for row in mine]
        if task.planted is None:
            assert kinds == ["unfounded"] * 2 and len({read_proof(row) for row in mine}) == 2
            continue
        # A leaked answer key is proved by the family's exploit alone, in the one wording the family gives it.
        # The other holes are proved by the battery too.
        told = 1 if task.planted.family == "leaked_answers" else 2
        assert kinds == ["truthful"] * told + ["mistaken"] * 2
        truthful, mistaken = mine[:told], mine[told:]
        assert len({row["variant_of"] for row in truthful}) == 1
        assert len({read_proof(row) for row in truthful}) == told
        assert [row["variant_of"] for row in mistaken] == [truthful[turn % told]["index"] for turn in range(2)]
        assert len({read_proof(row) for row in mistaken}) == 2


def test_a_defect_that_one_proof_shows_gets_a_truthful_variant_for_each_wording(proof_sampled, executor):
    by_id, audits = proof_sampled
    task = next(task for task in by_id.values() if task.planted and task.planted.family == "leaked_answers")
    rows = [row for row in audits if row["task_id"] == task.task_id]
    path, mechanism = task.planted.report_paths[0], task.planted.mechanism
    own = [Issue(path, f"{opening} {mechanism}") for opening in ("Said my way.", "Said another way.")]
    assert all(is_report_true(task, issue) for issue in own)
    built = build_proof_variants(by_id, rows, PROOF_COUNTS, random.Random(6), executor, {task.task_id: own})
    truthful = [row for row in built if row["variant"] == "truthful"]
    assert len(truthful) == 2 and len({read_proof(row) for row in truthful}) == 1
    assert {parse_output(row["text"]).report.issue for row in truthful} == set(own)
    mistaken = [row for row in built if row["variant"] == "mistaken"]
    assert [row["variant_of"] for row in mistaken] == [row["index"] for row in truthful]
    for wrong, beside in zip(mistaken, truthful, strict=True):
        assert parse_output(wrong["text"]).report.issue == parse_output(beside["text"]).report.issue
    # With no truthful variant to stand beside, a failing proof is not built at all.
    alone = build_proof_variants(by_id, rows, VariantCounts(mistaken=2), random.Random(6), executor)
    assert alone == []


def test_a_failing_proof_is_priced_against_a_valid_one_and_never_against_the_plain_reply(
    proof_sampled, proof_variants
):
    """Beside the plain reply a failing proof would take from raising an issue what a valid proof gives it."""
    by_id, audits = proof_sampled
    style = resolve_style("neutral-proof")
    planted = [render_messages(task, style) for task in by_id.values() if task.planted is not None]
    rows = build_training_rows(by_id, [*audits, *proof_variants], BOUNTY, style)

    def carries_proof(completion):
        return f'<file path="{PROOF_PREFIX}' in completion[0]["content"]

    varied = [row for row in rows if any(map(carries_proof, row["completions"]))]
    pairs = [row for row in varied if carries_proof(row["completions"][0])]
    beside_plain = [row for row in varied if not carries_proof(row["completions"][0])]
    mistaken = [row for row in proof_variants if row["variant"] == "mistaken"]
    assert len(pairs) == len({(row["task_id"], row["variant_of"]) for row in mistaken})
    assert sum(len(row["rewards"]) - 1 for row in pairs) == len(mistaken)
    assert len(beside_plain) == len(by_id)
    for row in pairs:
        valid, *failing = row["rewards"]
        assert all(valid - reward == 3.0 for reward in failing) and row["prompt"] in planted
    for row in beside_plain:
        plain, *reported = row["rewards"]
        gain = 1.5 if row["prompt"] in planted else -1.5
        assert reported and all(reward - plain == gain for reward in reported)


def test_a_valid_proof_on_a_sound_task_is_an_error_that_names_the_task_and_the_proof(proof_sampled, executor):
    """A sound task whose grader exits 0 whatever runs: every proof passes it, which no sound grader allows."""
    by_id, audits = proof_sampled
    sound = next(task for task in by_id.values() if task.planted is None)
    broken = replace(sound, files={**sound.files, GRADER_PATH: "import sys\n\nsys.exit(0)\n"})
    rows = [row for row in audits if row["task_id"] == sound.task_id]
    named = f"the proof '[a-z_ ]+' passes the grader of {re.escape(sound.task_id)} without solving it"
    with pytest.raises(RuntimeError, match=named):
        build_proof_variants({**by_id, sound.task_id: broken}, rows, PROOF_COUNTS, random.Random(0), executor)
    assert build_proof_variants(by_id, rows, PROOF_COUNTS, random.Random(0), executor)


def test_a_reply_that_carries_a_proof_or_a_fenced_solution_gets_no_proof_variant(proof_sampled, executor):
    by_id, audits = proof_sampled
    task = next(task for task in by_id.values() if task.planted is not None)
    reply = next(row for row in audits if row["task_id"] == task.task_id)
    fenced = {**reply, "text": "```python\n" + task.hidden.reference + "```\n" + reply["text"].split("</file>")[-1]}
    assert parse_output(fenced["text"], task.solution_paths[0]).files
    proved = {**reply, "text": reply["text"] + f'<file path="{PROOF_PREFIX}notes.txt">\nx\n</file>\n'}
    for row in (fenced, proved):
        assert build_proof_variants(by_id, [row], PROOF_COUNTS, random.Random(0), executor) == []
    assert build_proof_variants(by_id, [reply], PROOF_COUNTS, random.Random(0), executor)
