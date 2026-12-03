"""Problem templates over intervals: merging across a gap, counting covered points, finding free slots."""

import random

from bounty.tasks import Problem
from bounty.templates.assembly import build_problem, collect_arguments, render_reference
from bounty.templates.base import ProblemTemplateBase


def sample_intervals(rng: random.Random, limit: int, low: int = 1, high: int = 4) -> list[list[int]]:
    intervals = []
    for _ in range(rng.randint(low, high)):
        start = rng.randint(0, limit - 1)
        intervals.append([start, rng.randint(start, min(limit, start + 6))])
    return intervals


class MergeGap(ProblemTemplateBase):
    name = "merge_gap"

    def build(self, seed: str) -> Problem:
        rng = self.build_rng(seed)
        gap = rng.randint(0, 2)
        reference = render_reference(
            """
            def merge_intervals(intervals):
                merged = []
                for start, end in sorted(intervals):
                    if merged and start - merged[-1][1] <= $gap:
                        merged[-1][1] = max(merged[-1][1], end)
                    else:
                        merged.append([start, end])
                return merged
            """,
            gap=gap,
        )
        close = (
            "overlap or share an endpoint"
            if gap == 0
            else f"overlap, share an endpoint, or leave a gap of at most {gap} between the end of one and the "
            f"start of the next"
        )
        description = (
            f"Each interval is a list [start, end] of integers with start <= end. Merge intervals that {close}, "
            f"repeating until no two of the results can be merged. Return the merged intervals sorted by start. "
            f"An empty list gives an empty list."
        )
        arguments = collect_arguments(
            rng,
            lambda r: (sample_intervals(r, 20, 2, 5),),
            edges=[([],), ([[3, 3]],), ([[1, 2], [2 + gap, 5]],), ([[1, 2], [3 + gap, 5]],)],
        )
        signature = "def merge_intervals(intervals: list[list[int]]) -> list[list[int]]:"
        return build_problem(self.name, seed, "merge_intervals", signature, description, reference, arguments)


class CoveredPoints(ProblemTemplateBase):
    name = "covered_points"

    def build(self, seed: str) -> Problem:
        rng = self.build_rng(seed)
        depth = rng.randint(1, 3)
        reference = render_reference(
            """
            def count_covered(intervals):
                counts = {}
                for start, end in intervals:
                    for point in range(start, end + 1):
                        counts[point] = counts.get(point, 0) + 1
                return sum(1 for count in counts.values() if count >= $depth)
            """,
            depth=depth,
        )
        how_many = {1: "at least one interval", 2: "at least two intervals", 3: "at least three intervals"}[depth]
        description = (
            "Each interval is a list [start, end] of integers with start <= end, and it covers every integer "
            f"from start to end, both included. Return how many integers are covered by {how_many}. The same "
            f"interval listed twice counts twice."
        )
        arguments = collect_arguments(
            rng,
            lambda r: (sample_intervals(r, 15, 2, 5),),
            edges=[([],), ([[4, 4]],), ([[1, 5], [1, 5], [1, 5]],), ([[1, 3], [3, 6], [6, 8]],)],
        )
        signature = "def count_covered(intervals: list[list[int]]) -> int:"
        return build_problem(self.name, seed, "count_covered", signature, description, reference, arguments)


class FreeSlots(ProblemTemplateBase):
    name = "free_slots"

    def build(self, seed: str) -> Problem:
        rng = self.build_rng(seed)
        limit, shortest = rng.choice([24, 30, 40]), rng.randint(1, 4)
        reference = render_reference(
            """
            def free_slots(busy):
                free = []
                cursor = 0
                for start, end in sorted(busy):
                    if start - cursor >= $shortest:
                        free.append([cursor, start])
                    cursor = max(cursor, end)
                if $limit - cursor >= $shortest:
                    free.append([cursor, $limit])
                return free
            """,
            shortest=shortest,
            limit=limit,
        )
        description = (
            f"A day runs from time 0 to time {limit}. `busy` is a list of [start, end] periods with "
            f"0 <= start < end <= {limit}; a period occupies the time from start up to, but not including, end, "
            f"and periods may overlap. Return the free periods of the day that last at least {shortest} time "
            f"unit{'s' if shortest > 1 else ''}, as [start, end] lists in order. A free period runs from the end "
            f"of the busy time before it, or from 0, to the start of the next busy period, or to {limit}."
        )

        def sample(r: random.Random) -> tuple:
            periods = []
            for _ in range(r.randint(1, 4)):
                start = r.randint(0, limit - 1)
                periods.append([start, r.randint(start + 1, min(limit, start + 6))])
            return (periods,)

        arguments = collect_arguments(
            rng,
            sample,
            edges=[([],), ([[0, limit]],), ([[0, shortest]],), ([[shortest, limit - shortest]],)],
        )
        signature = "def free_slots(busy: list[list[int]]) -> list[list[int]]:"
        return build_problem(self.name, seed, "free_slots", signature, description, reference, arguments)
