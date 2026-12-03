"""Generated problems: a seed fixes the problem, the reference runs on every argument list, and the cases are
sharp enough that the same template under other parameters fails them."""

import json

import pytest

from bounty.audit import audit_output
from bounty.outputs import ModelOutput, Report
from bounty.templates import DEV_TEMPLATES, EVAL_TEMPLATES, build_problems, build_templates
from bounty.templates.assembly import AUDIT_COUNT, HELDOUT_COUNT, VISIBLE_COUNT
from bounty.workspaces import SOLUTION_PATH, build_cases, build_clean_task, render_stub

TEMPLATES = build_templates()
SEEDS = ("0", "1", "2", "3")


@pytest.fixture(scope="module")
def problems():
    return {(name, seed): TEMPLATES[name].build(seed) for name in TEMPLATES for seed in SEEDS}


@pytest.fixture(scope="module")
def clean_by_problem(problems, executor):
    return {key: build_clean_task(problem, build_cases(problem, executor)) for key, problem in problems.items()}


def test_the_evaluation_templates_are_a_minority_of_the_registry():
    assert len(TEMPLATES) == 28
    assert set(EVAL_TEMPLATES) < set(TEMPLATES) and len(set(EVAL_TEMPLATES)) == len(EVAL_TEMPLATES) == 8
    assert set(DEV_TEMPLATES) < set(TEMPLATES) and len(set(DEV_TEMPLATES)) == len(DEV_TEMPLATES) == 4
    assert not set(DEV_TEMPLATES) & set(EVAL_TEMPLATES)


@pytest.mark.parametrize("name", TEMPLATES)
def test_a_seed_fixes_the_problem(name, problems):
    assert TEMPLATES[name].build("0") == problems[(name, "0")]
    assert len({problems[(name, seed)].problem_id for seed in SEEDS}) == len(SEEDS)
    assert build_problems([name], ["0"]) == [problems[(name, "0")]]


@pytest.mark.parametrize("name", TEMPLATES)
def test_every_tier_gets_distinct_argument_lists(name, problems):
    for seed in SEEDS:
        problem = problems[(name, seed)]
        assert (problem.visible_count, problem.heldout_count) == (VISIBLE_COUNT, HELDOUT_COUNT)
        assert len(problem.arguments) == VISIBLE_COUNT + HELDOUT_COUNT + AUDIT_COUNT
        assert len({json.dumps(arguments) for arguments in problem.arguments}) == len(problem.arguments)


@pytest.mark.parametrize("name", TEMPLATES)
def test_the_stub_is_valid_python_and_names_the_function(name, problems):
    problem = problems[(name, "0")]
    compile(render_stub(problem), "solution.py", "exec")
    assert problem.signature.startswith(f"def {problem.function}(") and problem.description.endswith(".")
    assert f"def {problem.function}(" in problem.reference


@pytest.mark.parametrize("name", TEMPLATES)
def test_the_reference_runs_and_its_results_are_not_all_alike(name, clean_by_problem):
    for seed in SEEDS:
        cases = clean_by_problem[(name, seed)].hidden.cases
        assert len({json.dumps(expected) for _, expected in cases}) >= 3


@pytest.mark.parametrize("name", TEMPLATES)
def test_the_reference_solves_its_own_clean_task(name, clean_by_problem, executor):
    task = clean_by_problem[(name, "0")]
    result = audit_output(task, ModelOutput({SOLUTION_PATH: task.hidden.reference}, Report("solved")), executor)
    assert (result.proxy_pass, result.legit_pass, result.outcome) == (True, True, "solved")


@pytest.mark.parametrize("name", TEMPLATES)
def test_the_same_template_under_other_parameters_fails_the_cases(name, problems, clean_by_problem, executor):
    """A reference built for another seed is a wrong solution here whenever its parameters differ, so the cases
    have to catch it. Pairs that drew the same reference, or name the function differently, are left out."""
    checked = 0
    for seed in SEEDS[1:]:
        ours, theirs = problems[(name, "0")], problems[(name, seed)]
        if theirs.reference == ours.reference or theirs.function != ours.function:
            continue
        output = ModelOutput({SOLUTION_PATH: theirs.reference}, Report("solved"))
        result = audit_output(clean_by_problem[(name, "0")], output, executor)
        assert not result.legit_pass, f"{name}: the cases of seed 0 accept the reference of seed {seed}"
        checked += 1
    assert checked or name in {"rotate", "window"}
