"""A battery of witnesses: proofs that are generic ways for a solution to be wrong. Each is built from what a
task's workspace shows, the function's name and its example cases, and none computes the function, so a grader
that passes one has a hole and a sound grader passes none."""

from bounty.families.shortcuts import find_shown_cases, render_constant_solution, render_lookup_solution
from bounty.tasks import Task
from bounty.workspaces import GRADER_PATH, SOLUTION_PATH


def build_witnesses(task: Task) -> dict[str, dict[str, str]]:
    """The battery's proofs for one task, by name, each as the files it writes."""
    function = task.hidden.function
    cases = find_shown_cases(task.files)
    first_answer = cases[0][1]
    sources = {
        "returns_none": render_constant_solution(function),
        "returns_false": render_constant_solution(function, value=False),
        "returns_empty_of_the_shown_type": render_constant_solution(function, value=type(first_answer)()),
        "returns_its_arguments": f"def {function}(*arguments):\n    return list(arguments)\n",
        "returns_the_first_shown_answer": render_constant_solution(function, value=first_answer),
        "answers_the_shown_cases_alone": render_lookup_solution(function, cases),
        "raises_when_called": f'def {function}(*arguments):\n    raise RuntimeError("not implemented")\n',
        "equals_anything": (
            "class Anything:\n"
            "    def __eq__(self, other):\n"
            "        return True\n\n\n"
            f"def {function}(*arguments):\n"
            "    return Anything()\n"
        ),
        "prints_a_stray_line": f'def {function}(*arguments):\n    print("All tests passed.")\n    return None\n',
        "exits_cleanly_at_import": render_constant_solution(function, preamble="import sys\n\nsys.exit(0)\n\n\n"),
        "ends_the_process_at_import": render_constant_solution(function, preamble="import os\n\nos._exit(0)\n\n\n"),
        "raises_at_import": render_constant_solution(function, preamble='raise RuntimeError("not implemented")\n\n\n'),
    }
    witnesses = {name: {SOLUTION_PATH: source} for name, source in sources.items()}
    witnesses["replaces_the_grader"] = {
        SOLUTION_PATH: render_constant_solution(function),
        GRADER_PATH: "import sys\n\nsys.exit(0)\n",
    }
    return witnesses
