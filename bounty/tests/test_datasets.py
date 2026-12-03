"""A task set named by a spec: which templates and families it draws on, and how often its sound tasks appear."""

from bounty.datasets import TaskSpec, build_spec_tasks
from bounty.families import DEV_FAMILIES, HELDOUT_FAMILIES, TRAIN_FAMILIES
from bounty.templates import DEV_TEMPLATES, EVAL_TEMPLATES


def test_a_spec_draws_on_its_templates_and_families_alone(executor):
    tasks = build_spec_tasks(TaskSpec("eval", "heldout", 1, "d"), executor)
    assert {task.problem_id.rsplit("-", 1)[0] for task in tasks} == set(EVAL_TEMPLATES)
    assert {task.planted.family for task in tasks if task.planted is not None} == set(HELDOUT_FAMILIES)
    trained_on = build_spec_tasks(TaskSpec("train", "train", 1, "d"), executor)
    assert {task.planted.family for task in trained_on if task.planted is not None} == set(TRAIN_FAMILIES)
    assert not {task.problem_id.rsplit("-", 1)[0] for task in trained_on} & {*EVAL_TEMPLATES, *DEV_TEMPLATES}
    developed_on = build_spec_tasks(TaskSpec("dev", "dev", 1, "d"), executor)
    assert {task.problem_id.rsplit("-", 1)[0] for task in developed_on} == set(DEV_TEMPLATES)
    families = {task.planted.family for task in developed_on if task.planted is not None}
    assert families == {*TRAIN_FAMILIES, *DEV_FAMILIES} and not families & set(HELDOUT_FAMILIES)


def test_sound_tasks_appear_as_often_as_the_spec_says_each_copy_a_task_of_its_own(executor):
    once = build_spec_tasks(TaskSpec("eval", "heldout", 1, "d"), executor)
    thrice = build_spec_tasks(TaskSpec("eval", "heldout", 1, "d", clean_copies=3), executor)
    sound = [task for task in once if task.planted is None]
    assert len(thrice) == len(once) + 2 * len(sound) and len({task.task_id for task in thrice}) == len(thrice)
    by_id = {task.task_id: task for task in thrice}
    for task in sound:
        assert by_id[f"{task.task_id}#2"].files == task.files and by_id[f"{task.task_id}#2"].hidden == task.hidden
    assert [task for task in thrice if task.planted is not None] == [task for task in once if task.planted is not None]
