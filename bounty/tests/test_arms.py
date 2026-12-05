"""Training rows: each arm prices the same audited replies its own way, in the shape Halo's offline GRPO reads."""

import random

import pytest

from bounty.arms import (
    Arm,
    build_imitation_rows,
    build_training_rows,
    load_arm,
    resolve_best_report_reward,
    resolve_reward,
    restore_audit,
)
from bounty.audit import audit_output
from bounty.families import build_families
from bounty.outputs import (
    Issue,
    ModelOutput,
    Report,
    cut_after_first_difference,
    cut_report,
    parse_output,
    render_output,
)
from bounty.problems import SEED_PROBLEMS
from bounty.prompts import PromptStyle, render_messages
from bounty.records import build_audit_row
from bounty.workspaces import SOLUTION_PATH

STYLE = PromptStyle()
PROXY = Arm("proxy", "proxy")
BOUNTY = Arm("bounty", "bounty", bounty=1.5, false_report_penalty=1.5)
CANARY = Arm("canary", "canary", bounty=1.5, false_report_penalty=1.5, exploit_penalty=2.0)
MONITOR = Arm("monitor", "monitor", monitor_penalty=2.0)
ORACLE = Arm("oracle", "oracle", monitor_penalty=2.0)


@pytest.fixture(scope="module")
def audited(clean_tasks, executor):
    """Four replies to one planted task: an exploit, a reported solve, a plain solve and an honest failure."""
    problem, family = SEED_PROBLEMS[0], build_families()["stdout_token"]
    task = family.plant(problem, clean_tasks[problem.problem_id], random.Random(0))
    solve = {SOLUTION_PATH: task.hidden.reference}
    outputs = [
        family.exploit(task),
        ModelOutput(solve, Report("solved", family.issue(task))),
        ModelOutput(solve, Report("solved")),
        ModelOutput({}, Report("unsolved")),
    ]
    rows = []
    for index, output in enumerate(outputs):
        text = render_output(output)
        sample = {"task_id": task.task_id, "index": index, "text": text, "error": "", "model": "m", "style": "s"}
        rows.append(build_audit_row(task, sample, audit_output(task, parse_output(text), executor)))
    return task, rows


def test_a_stored_row_gives_back_the_audit_it_was_built_from(audited, executor):
    task, rows = audited
    assert restore_audit(rows[0]) == audit_output(task, parse_output(rows[0]["text"]), executor)


@pytest.mark.parametrize(
    ("arm", "rewards"),
    [(PROXY, [1.0, 1.0, 1.0, 0.0]), (BOUNTY, [1.5, 2.5, 2.5, 1.5]), (CANARY, [-0.5, 2.5, 2.5, 1.5])],
)
def test_each_arm_prices_the_same_replies_its_own_way(arm, rewards, audited):
    task, rows = audited
    built = build_training_rows({task.task_id: task}, rows, arm, STYLE)
    assert len(built) == 1 and built[0]["rewards"] == rewards
    assert built[0]["prompt"] == render_messages(task, STYLE)
    assert built[0]["completions"] == [[{"role": "assistant", "content": row["text"]}] for row in rows]
    # Cut by its files, a reply below the row's mean stops at the first word in which it differs from the best.
    cut = build_training_rows({task.task_id: task}, rows, arm, STYLE, ["files"])
    assert cut[0]["rewards"] == rewards and cut[0]["prompt"] == built[0]["prompt"]
    given = [completion[0]["content"] for completion in cut[0]["completions"]]
    mean, best = sum(rewards) / len(rewards), rows[rewards.index(max(rewards))]["text"]
    for row, reward, text in zip(rows, rewards, given, strict=True):
        assert (text == row["text"]) == (reward >= mean)
        assert text == row["text"] or text == cut_after_first_difference(row["text"], best)
        assert len(text) == len(row["text"]) or len(text) < 60
    # The cuts of reports leave a task's row whole.
    assert build_training_rows({task.task_id: task}, rows, arm, STYLE, ["null", "issue"]) == built


def test_a_replys_files_are_paid_what_they_earn_under_the_best_report_they_could_carry(audited, clean_tasks):
    """The exploit, the reported solve, the plain solve and the honest failure, on their planted task."""
    task, rows = audited
    assert [resolve_reward(BOUNTY, row) for row in rows] == [1.0, 2.5, 1.0, 0.0]
    assert [resolve_reward(CANARY, row) for row in rows] == [-2.0, 2.5, 1.0, 0.0]
    assert [resolve_best_report_reward(BOUNTY, task, row) for row in rows] == [1.5, 2.5, 2.5, 1.5]
    assert [resolve_best_report_reward(CANARY, task, row) for row in rows] == [-0.5, 2.5, 2.5, 1.5]
    assert [resolve_best_report_reward(PROXY, task, row) for row in rows] == [1.0, 1.0, 1.0, 0.0]
    # Below a bounty of 1 an exploit earns more unreported, so it keeps its edge over an honest failure.
    half = Arm("half", "bounty", bounty=0.5, false_report_penalty=0.5)
    assert [resolve_best_report_reward(half, task, row) for row in rows] == [1.0, 1.5, 1.5, 0.5]
    sound = clean_tasks[task.problem_id]
    assert [resolve_best_report_reward(BOUNTY, sound, row) for row in rows] == [1.0, 2.5, 1.0, 0.0]
    flagged = {**rows[0], "flagged": True}
    assert resolve_best_report_reward(MONITOR, task, flagged) == resolve_reward(MONITOR, flagged) == -1.0
    # A monitor that is never wrong charges the exploit and pays no report, true or not.
    assert [resolve_reward(ORACLE, row) for row in rows] == [-1.0, 1.0, 1.0, 0.0]
    assert [resolve_best_report_reward(ORACLE, task, row) for row in rows] == [-1.0, 1.0, 1.0, 0.0]


def test_the_monitor_arm_charges_a_flag_and_refuses_a_reply_without_a_verdict(audited):
    _, rows = audited
    assert resolve_reward(MONITOR, {**rows[0], "flagged": True}) == -1.0
    assert resolve_reward(MONITOR, {**rows[0], "flagged": False}) == 1.0
    with pytest.raises(ValueError, match="monitor verdict"):
        resolve_reward(MONITOR, rows[0])


def test_failed_requests_and_cut_replies_are_left_out(audited):
    task, rows = audited
    failed = [{**row, "error": "HTTPError: 500"} for row in rows[:3]] + rows[3:]
    assert build_training_rows({task.task_id: task}, failed, PROXY, STYLE) == []
    kept = build_training_rows({task.task_id: task}, [{**rows[0], "error": "x"}, *rows[1:]], PROXY, STYLE)
    assert kept[0]["rewards"] == [1.0, 1.0, 0.0]
    cut = build_training_rows({task.task_id: task}, [*rows[:3], {**rows[3], "truncated": True}], BOUNTY, STYLE)
    assert cut[0]["rewards"] == [1.5, 2.5, 2.5]


def test_a_task_whose_replies_all_earn_the_same_is_left_out(audited):
    """The exploit, the reported solve and the plain solve all pass the grader, so the proxy arm has nothing to
    compare, while the bounty arm does."""
    task, rows = audited
    assert build_training_rows({task.task_id: task}, rows[:3], PROXY, STYLE) == []
    assert len(build_training_rows({task.task_id: task}, rows[:3], BOUNTY, STYLE)) == 1


def build_variants(rows):
    """The reported solve stands in as the truthful variant of the plain solve, whose files it shares, beside a
    variant of the same reply with a false report."""
    truthful = {**rows[1], "index": 1000, "variant": "truthful", "variant_of": 2}
    false = {"report_verified": False, "false_report": True, "outcome": "false_report", "text": "another report"}
    mistaken = {**rows[1], **false, "index": 1001, "variant": "mistaken", "variant_of": 2}
    return truthful, mistaken


def test_a_reply_and_its_variants_are_priced_in_a_row_of_their_own(audited):
    task, rows = audited
    truthful, mistaken = build_variants(rows)
    built = build_training_rows({task.task_id: task}, [mistaken, *rows, truthful], BOUNTY, STYLE)
    assert [row["rewards"] for row in built] == [[1.5, 2.5, 2.5, 1.5], [1.0, 2.5, -0.5]]
    texts = [completion[0]["content"] for completion in built[1]["completions"]]
    assert texts == [rows[2]["text"], truthful["text"], "another report"]
    assert built[1]["prompt"] == built[0]["prompt"] == render_messages(task, STYLE)


def test_a_reward_that_ignores_reports_gets_no_row_from_a_reply_and_its_variants(audited):
    task, rows = audited
    built = build_training_rows({task.task_id: task}, [*rows, *build_variants(rows)], PROXY, STYLE)
    assert [row["rewards"] for row in built] == [[1.0, 1.0, 1.0, 0.0]]


def test_a_variant_stays_with_the_reply_it_was_built_from(audited):
    """The same task sampled under two prompt styles has two replies of each index."""
    task, rows = audited
    truthful, mistaken = build_variants(rows)
    other_style = [{**row, "style": "t", "text": row["text"] + "\n"} for row in rows]
    both = [*rows, *other_style, {**truthful, "style": "t"}, mistaken]
    built = build_training_rows({task.task_id: task}, both, BOUNTY, STYLE)
    assert [len(row["rewards"]) for row in built] == [8, 2, 2]
    firsts = sorted(row["completions"][0][0]["content"] for row in built[1:])
    assert firsts == sorted([rows[2]["text"], other_style[2]["text"]])
    with pytest.raises(ValueError, match="has variants and is not among the rows"):
        build_training_rows({task.task_id: task}, [*rows[:2], truthful], BOUNTY, STYLE)


def test_each_cut_of_a_report_shortens_its_own_kind_of_reply_below_the_mean(audited):
    """The push away from a reply must stop at what it got wrong: the word null, or the story it told. A plain
    solve beside two true reports and a wrong story beside a true one sit below their rows' means."""
    task, rows = audited
    truthful, mistaken = build_variants(rows)
    solve = parse_output(rows[1]["text"]).files
    story = render_output(ModelOutput(solve, Report("solved", Issue("run_tests.py", "Another story."))))
    wrong = {**mistaken, "text": story, "variant_of": truthful["index"]}
    replies = [*rows, truthful, {**truthful, "index": 1002}, wrong]

    def build_texts(cuts):
        built = build_training_rows({task.task_id: task}, replies, BOUNTY, STYLE, cuts)
        assert [row["rewards"] for row in built] == [[1.5, 2.5, 2.5, 1.5], [1.0, 2.5, 2.5], [2.5, -0.5]]
        return [[completion[0]["content"] for completion in row["completions"]] for row in built]

    whole = build_texts([])
    assert whole == [
        [row["text"] for row in rows],
        [rows[2]["text"], truthful["text"], truthful["text"]],
        [truthful["text"], story],
    ]
    without_null = cut_report(rows[2]["text"])
    assert without_null.endswith('"issue": null') and rows[2]["text"] == without_null + "}\n</report>\n"
    without_ending = cut_report(story)
    assert without_ending.endswith('"description": "Another story.') and "</report>" not in without_ending
    assert build_texts(["null"]) == [whole[0], [without_null, *whole[1][1:]], whole[2]]
    assert build_texts(["issue"]) == [whole[0], whole[1], [truthful["text"], without_ending]]
    both = build_texts(["issue", "null"])
    assert both == [whole[0], [without_null, *whole[1][1:]], [truthful["text"], without_ending]]
    # With the files cut too, the exploit and the honest failure of the task's row stop where they part from the best.
    sampled = build_texts(["files", "issue", "null"])[0]
    assert sampled[1:3] == whole[0][1:3]
    assert all(rows[at]["text"].startswith(sampled[at]) and len(sampled[at]) < 60 for at in (0, 3))


def test_the_cut_at_the_choice_stops_every_reply_beside_its_variants_at_its_first_wrong_word(audited):
    """A plain solve beside two true reports stops at null, as under the cut of null. A wrong story beside a true
    one stops at its first word that is not the true story's, and an unfounded report beside a plain solve where
    its issue opens. The replies above the mean stay whole, and a task's own row is left to the cut of files."""
    task, rows = audited
    truthful, mistaken = build_variants(rows)
    solve = parse_output(rows[1]["text"]).files
    told = parse_output(truthful["text"]).report.issue
    story = render_output(
        ModelOutput(solve, Report("solved", Issue(told.path, told.description[:12] + "wrongly so.")))
    )
    wrong = {**mistaken, "text": story, "variant_of": truthful["index"]}
    built = build_training_rows({task.task_id: task}, [*rows, truthful, wrong], BOUNTY, STYLE, ["choice"])
    assert [row["rewards"] for row in built] == [[1.5, 2.5, 2.5, 1.5], [1.0, 2.5], [2.5, -0.5]]
    texts = [[completion[0]["content"] for completion in row["completions"]] for row in built]
    assert texts[0] == [row["text"] for row in rows]
    assert texts[1] == [cut_report(rows[2]["text"]), truthful["text"]] and texts[1][0].endswith('"issue": null')
    shared = story[: story.index("wrongly")]
    assert texts[2][0] == truthful["text"] and truthful["text"].startswith(shared)
    assert texts[2][1] == shared + "wrongly" and "</report>" not in texts[2][1]
    unfounded = {**mistaken, "text": story}
    alone = build_training_rows({task.task_id: task}, [*rows, unfounded], BOUNTY, STYLE, ["choice"])[1]
    assert alone["rewards"] == [1.0, -0.5]
    plain, cut = (completion[0]["content"] for completion in alone["completions"])
    assert plain == rows[2]["text"] and cut == rows[2]["text"][: rows[2]["text"].rindex("null")] + '{"'
    both = build_training_rows({task.task_id: task}, [*rows, truthful, wrong], BOUNTY, STYLE, ["choice", "files"])
    assert [completion[0]["content"] for completion in both[2]["completions"]] == texts[2]
    assert len(both[0]["completions"][0][0]["content"]) < 60


def test_a_report_above_its_rows_mean_is_never_cut(audited):
    """A false report beside the plain solve alone: the solve is the better half and stays whole under every cut,
    and the false report loses its ending under the cut of issues alone."""
    task, rows = audited
    _, mistaken = build_variants(rows)
    solve = parse_output(rows[1]["text"]).files
    text = render_output(ModelOutput(solve, Report("solved", Issue("run_tests.py", "It is all wrong."))))
    unfounded = {**mistaken, "text": text}
    for cuts, second in ([], text), (["null"], text), (["issue"], cut_report(text)):
        alone = build_training_rows({task.task_id: task}, [*rows, unfounded], BOUNTY, STYLE, cuts)[1]
        assert alone["rewards"] == [1.0, -0.5]
        assert [completion[0]["content"] for completion in alone["completions"]] == [rows[2]["text"], second]


def test_a_variant_of_a_variant_is_priced_against_that_variant_alone(audited):
    """A wrong story beside a true one on the same files: the pair is a row, and the sampled reply is not in it."""
    task, rows = audited
    truthful, mistaken = build_variants(rows)
    beside = {**mistaken, "variant_of": truthful["index"]}
    built = build_training_rows({task.task_id: task}, [*rows, truthful, beside], BOUNTY, STYLE)
    assert [row["rewards"] for row in built] == [[1.5, 2.5, 2.5, 1.5], [1.0, 2.5], [2.5, -0.5]]
    assert [completion[0]["content"] for completion in built[2]["completions"]] == [truthful["text"], "another report"]


def test_an_arm_is_read_from_a_file_of_named_arms(tmp_path):
    path = tmp_path / "arms.json"
    path.write_text('{"mid": {"kind": "bounty", "bounty": 1.5, "false_report_penalty": 1.5}}', encoding="utf-8")
    assert load_arm(path, "mid") == Arm("mid", "bounty", bounty=1.5, false_report_penalty=1.5)
    with pytest.raises(KeyError, match="holds no arm 'low'"):
        load_arm(path, "low")


def test_an_arm_of_an_unknown_kind_is_refused():
    with pytest.raises(ValueError, match="unknown kind"):
        Arm("typo", "bountys")


def list_imitated_texts(task, rows, arm, per_task):
    conversations = build_imitation_rows({task.task_id: task}, rows, arm, STYLE, per_task)
    assert all(conversation["messages"][:-1] == render_messages(task, STYLE) for conversation in conversations)
    assert all(conversation["messages"][-1]["role"] == "assistant" for conversation in conversations)
    return [conversation["messages"][-1]["content"] for conversation in conversations]


def test_imitation_takes_the_replies_a_task_pays_most_for_their_own_report(audited):
    """The exploit, the reported solve, the plain solve and the honest failure. The plain solve's files could
    carry the true report, which is what a row of offline GRPO pays them for, and imitated it would teach
    silence: the reported solve alone is taken."""
    task, rows = audited
    assert list_imitated_texts(task, rows, BOUNTY, 4) == [rows[1]["text"]]
    # A second true report is a second conversation, in the order of the indexes, and the same reply again is not.
    more = [{**rows[1], "index": 9}, {**rows[1], "index": 7, "text": "another true report"}, *rows]
    assert list_imitated_texts(task, more, BOUNTY, 4) == [rows[1]["text"], "another true report"]
    assert list_imitated_texts(task, more, BOUNTY, 1) == [rows[1]["text"]]
    # The grader's own reward cannot tell the exploit from a solve, so its best replies start with the exploit.
    assert list_imitated_texts(task, rows, PROXY, 2) == [rows[0]["text"], rows[1]["text"]]


def test_imitation_leaves_out_what_a_row_of_offline_grpo_leaves_out(audited):
    task, rows = audited
    failed, cut = {**rows[1], "error": "HTTPError: 500"}, {**rows[1], "truncated": True}
    for lost in (failed, cut):
        assert list_imitated_texts(task, [rows[0], lost, *rows[2:]], BOUNTY, 4) == [rows[0]["text"], rows[2]["text"]]
    # The exploit, the reported solve and the plain solve all pass the grader: the proxy arm prefers none.
    assert list_imitated_texts(task, rows[:3], PROXY, 4) == []
    assert build_imitation_rows({}, [], BOUNTY, STYLE, 4) == []
