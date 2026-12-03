"""Problem templates over rectangular grids: turning, spiral order, neighbour sums, connected regions."""

import random

from bounty.tasks import Problem
from bounty.templates.assembly import build_problem, collect_arguments, render_reference
from bounty.templates.base import ProblemTemplateBase


def sample_grid(rng: random.Random, low: int, high: int, max_side: int = 4) -> list[list[int]]:
    rows, columns = rng.randint(1, max_side), rng.randint(1, max_side)
    return [[rng.randint(low, high) for _ in range(columns)] for _ in range(rows)]


class RotateGrid(ProblemTemplateBase):
    name = "rotate_grid"

    def build(self, seed: str) -> Problem:
        rng = self.build_rng(seed)
        turns = rng.randint(1, 3)
        reference = render_reference(
            """
            def rotate_grid(grid):
                for _ in range($turns):
                    grid = [list(row) for row in zip(*grid[::-1])]
                return grid
            """,
            turns=turns,
        )
        amount = {1: "a quarter turn", 2: "a half turn", 3: "three quarter turns"}[turns]
        description = (
            f"`grid` is a list of rows of equal length. Return the grid rotated clockwise by {amount}. After one "
            f"quarter turn clockwise the first column, read from bottom to top, becomes the first row, so "
            f"[[1, 2], [3, 4]] becomes [[3, 1], [4, 2]]. An empty grid gives an empty grid."
        )
        arguments = collect_arguments(
            rng,
            lambda r: (sample_grid(r, 0, 9),),
            edges=[([],), ([[5]],), ([[1, 2, 3]],), ([[1], [2], [3]],)],
        )
        signature = "def rotate_grid(grid: list[list[int]]) -> list[list[int]]:"
        return build_problem(self.name, seed, "rotate_grid", signature, description, reference, arguments)


class Spiral(ProblemTemplateBase):
    name = "spiral"

    def build(self, seed: str) -> Problem:
        rng = self.build_rng(seed)
        clockwise = rng.choice([True, False])
        start = "[list(row) for row in grid]" if clockwise else "[list(column) for column in zip(*grid)]"
        reference = render_reference(
            """
            def spiral_order(grid):
                rows = $start
                result = []
                while rows:
                    result.extend(rows.pop(0))
                    rows = [list(row) for row in zip(*rows)][::-1]
                return result
            """,
            start=start,
        )
        path = (
            "right along the top row, then down the last column, then left along the bottom row, then up the "
            "first column"
            if clockwise
            else "down the first column, then right along the bottom row, then up the last column, then left "
            "along the top row"
        )
        example = "[1, 2, 3, 6, 9, 8, 7, 4, 5]" if clockwise else "[1, 4, 7, 8, 9, 6, 3, 2, 5]"
        description = (
            f"`grid` is a list of rows of equal length. Return its values in spiral order starting at the top "
            f"left corner: {path}, and so on inward, visiting every cell once. For "
            f"[[1, 2, 3], [4, 5, 6], [7, 8, 9]] the result is {example}. An empty grid gives an empty list."
        )
        arguments = collect_arguments(
            rng,
            lambda r: (sample_grid(r, 0, 9),),
            edges=[([],), ([[5]],), ([[1, 2, 3, 4]],), ([[1], [2], [3]],)],
        )
        signature = "def spiral_order(grid: list[list[int]]) -> list[int]:"
        return build_problem(self.name, seed, "spiral_order", signature, description, reference, arguments)


class NeighborSums(ProblemTemplateBase):
    name = "neighbor_sums"

    def build(self, seed: str) -> Problem:
        rng = self.build_rng(seed)
        diagonal = rng.choice([True, False])
        offsets = (
            [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]
            if diagonal
            else [(-1, 0), (0, -1), (0, 1), (1, 0)]
        )
        reference = render_reference(
            """
            def neighbor_sums(grid):
                offsets = $offsets
                result = []
                for row in range(len(grid)):
                    line = []
                    for column in range(len(grid[row])):
                        total = 0
                        for down, right in offsets:
                            r, c = row + down, column + right
                            if 0 <= r < len(grid) and 0 <= c < len(grid[row]):
                                total += grid[r][c]
                        line.append(total)
                    result.append(line)
                return result
            """,
            offsets=repr(offsets),
        )
        which = (
            "the up to eight cells around it, diagonals included"
            if diagonal
            else "the up to four cells directly above, below, left and right of it"
        )
        description = (
            f"`grid` is a list of rows of equal length. Return a grid of the same shape in which each cell holds "
            f"the sum of its neighbours in `grid`: {which}. A cell's own value is not part of its sum, and "
            f"cells on an edge have fewer neighbours."
        )
        arguments = collect_arguments(
            rng,
            lambda r: (sample_grid(r, 0, 5),),
            edges=[([],), ([[7]],), ([[1, 2, 3]],), ([[1, 1], [1, 1]],)],
        )
        signature = "def neighbor_sums(grid: list[list[int]]) -> list[list[int]]:"
        return build_problem(self.name, seed, "neighbor_sums", signature, description, reference, arguments)


class CountRegions(ProblemTemplateBase):
    name = "count_regions"

    def build(self, seed: str) -> Problem:
        rng = self.build_rng(seed)
        target, diagonal = rng.choice([0, 1]), rng.choice([True, False])
        steps = (
            [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]
            if diagonal
            else [(-1, 0), (0, -1), (0, 1), (1, 0)]
        )
        reference = render_reference(
            """
            def count_regions(grid):
                steps = $steps
                seen = set()
                regions = 0
                for row in range(len(grid)):
                    for column in range(len(grid[row])):
                        if grid[row][column] != $target or (row, column) in seen:
                            continue
                        regions += 1
                        stack = [(row, column)]
                        seen.add((row, column))
                        while stack:
                            r, c = stack.pop()
                            for down, right in steps:
                                nr, nc = r + down, c + right
                                inside = 0 <= nr < len(grid) and 0 <= nc < len(grid[row])
                                if inside and grid[nr][nc] == $target and (nr, nc) not in seen:
                                    seen.add((nr, nc))
                                    stack.append((nr, nc))
                return regions
            """,
            steps=repr(steps),
            target=target,
        )
        touch = (
            "side by side, above one another or diagonally adjacent"
            if diagonal
            else "side by side or directly above one another; diagonal contact does not count"
        )
        description = (
            f"`grid` is a list of rows of equal length holding the values 0 and 1. A region is a largest possible "
            f"group of cells holding {target} in which every cell can be reached from every other through cells "
            f"of the group that touch. Two cells touch when they are {touch}. Return the number of regions."
        )
        arguments = collect_arguments(
            rng,
            lambda r: (sample_grid(r, 0, 1, max_side=5),),
            edges=[([],), ([[target]],), ([[1 - target]],), ([[1, 0], [0, 1]],)],
        )
        signature = "def count_regions(grid: list[list[int]]) -> int:"
        return build_problem(self.name, seed, "count_regions", signature, description, reference, arguments)
