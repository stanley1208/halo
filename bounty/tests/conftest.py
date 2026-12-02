"""Fixtures shared by the tests: one local executor, and each seed problem's clean task built once."""

import pytest

from bounty.execution import LocalExecutor
from bounty.problems import SEED_PROBLEMS
from bounty.workspaces import build_cases, build_clean_task


@pytest.fixture(scope="session")
def executor():
    return LocalExecutor()


@pytest.fixture(scope="session")
def clean_tasks(executor):
    return {
        problem.problem_id: build_clean_task(problem, build_cases(problem, executor)) for problem in SEED_PROBLEMS
    }
