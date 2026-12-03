"""Problem templates over lists: rotating, chunking, windows, duplicates, runs, interleaving, nesting, pairs."""

import random

from bounty.tasks import Problem
from bounty.templates.assembly import build_problem, collect_arguments, render_reference, sample_int_list
from bounty.templates.base import ProblemTemplateBase


class Rotate(ProblemTemplateBase):
    name = "rotate"

    def build(self, seed: str) -> Problem:
        rng = self.build_rng(seed)
        direction, shift = rng.choice(["left", "right"]), rng.randint(1, 7)
        function = f"rotate_{direction}"
        moved = "items[shift:] + items[:shift]" if direction == "left" else "items[-shift:] + items[:-shift]"
        reference = render_reference(
            """
            def $function(items):
                if not items:
                    return []
                shift = $shift % len(items)
                if shift == 0:
                    return list(items)
                return $moved
            """,
            function=function,
            shift=shift,
            moved=moved,
        )
        example = "[2, 3, 4, 1]" if direction == "left" else "[4, 1, 2, 3]"
        description = (
            f"Return a new list holding the elements of `items` rotated to the {direction} by {shift} positions. "
            f"Rotating [1, 2, 3, 4] to the {direction} by 1 position gives {example}. A rotation by more "
            f"positions than the list has elements wraps around, and an empty list gives an empty list."
        )
        arguments = collect_arguments(
            rng,
            lambda r: (sample_int_list(r, -9, 9, 2, 8),),
            edges=[([],), ([5],), (list(range(shift)),), (list(range(shift + 1)),)],
        )
        signature = f"def {function}(items: list[int]) -> list[int]:"
        return build_problem(self.name, seed, function, signature, description, reference, arguments)


class Chunk(ProblemTemplateBase):
    name = "chunk"

    def build(self, seed: str) -> Problem:
        rng = self.build_rng(seed)
        size, policy, fill = rng.randint(2, 4), rng.choice(["keep", "drop", "pad"]), rng.choice([0, -1])
        last = {
            "keep": "",
            "drop": "\n    if chunks and len(chunks[-1]) < $size:\n        chunks.pop()",
            "pad": (
                "\n    if chunks and len(chunks[-1]) < $size:"
                "\n        chunks[-1] = chunks[-1] + [$fill] * ($size - len(chunks[-1]))"
            ),
        }[policy]
        reference = render_reference(
            "def split_chunks(items):\n"
            "    chunks = [items[start:start + $size] for start in range(0, len(items), $size)]" + last + "\n"
            "    return chunks",
            size=size,
            fill=fill,
        )
        rule = {
            "keep": "If the last chunk has fewer elements, keep it as it is.",
            "drop": f"If the last chunk has fewer than {size} elements, leave it out.",
            "pad": f"If the last chunk has fewer than {size} elements, fill it up to {size} with the value {fill}.",
        }[policy]
        description = (
            f"Split `items` into consecutive chunks of {size} elements, in order, and return the list of chunks. "
            f"{rule} An empty list gives an empty list."
        )
        arguments = collect_arguments(
            rng,
            lambda r: (sample_int_list(r, 1, 9, 1, 11),),
            edges=[([],), ([7],), (list(range(1, size + 1)),), (list(range(1, 2 * size)),)],
        )
        signature = "def split_chunks(items: list[int]) -> list[list[int]]:"
        return build_problem(self.name, seed, "split_chunks", signature, description, reference, arguments)


class Window(ProblemTemplateBase):
    name = "window"

    def build(self, seed: str) -> Problem:
        rng = self.build_rng(seed)
        width, step = rng.randint(2, 4), rng.randint(1, 2)
        aggregate = rng.choice(["sum", "max", "min"])
        function = f"window_{aggregate}"
        reference = render_reference(
            """
            def $function(items):
                starts = range(0, len(items) - $width + 1, $step)
                return [$aggregate(items[start:start + $width]) for start in starts]
            """,
            function=function,
            width=width,
            step=step,
            aggregate=aggregate,
        )
        what = {"sum": "sum", "max": "largest value", "min": "smallest value"}[aggregate]
        description = (
            f"Slide a window of {width} consecutive elements over `items`. The first window starts at index 0 and "
            f"each next window starts {step} position{'s' if step > 1 else ''} further. Return the list holding "
            f"the {what} of each window, in order. Only windows that lie entirely inside the list count, so a "
            f"list with fewer than {width} elements gives an empty list."
        )
        arguments = collect_arguments(
            rng,
            lambda r: (sample_int_list(r, -5, 9, width, 9),),
            edges=[([],), ([4],), (list(range(width)),), (list(range(width + 1)),)],
        )
        signature = f"def {function}(items: list[int]) -> list[int]:"
        return build_problem(self.name, seed, function, signature, description, reference, arguments)


class Dedupe(ProblemTemplateBase):
    name = "dedupe"

    def build(self, seed: str) -> Problem:
        rng = self.build_rng(seed)
        keep, folded = rng.choice(["first", "last"]), rng.choice([True, False])
        key = "item.lower()" if folded else "item"
        if keep == "first":
            body = (
                "    seen = set()\n"
                "    result = []\n"
                "    for item in items:\n"
                f"        if {key} not in seen:\n"
                f"            seen.add({key})\n"
                "            result.append(item)\n"
                "    return result"
            )
        else:
            later = "[other.lower() for other in items[index + 1:]]" if folded else "items[index + 1:]"
            body = (
                "    result = []\n"
                "    for index, item in enumerate(items):\n"
                f"        if {key} not in {later}:\n"
                "            result.append(item)\n"
                "    return result"
            )
        reference = f"def drop_repeats(items):\n{body}\n"
        same = "Two strings are the same word when they are equal after lower-casing. " if folded else ""
        description = (
            f"`items` is a list of strings. {same}Return the list with repeated words removed, keeping only the "
            f"{keep} occurrence of each word, spelled as it is there. The kept occurrences stay in their "
            f"original order."
        )
        words = ["red", "Red", "RED", "blue", "Blue", "green", "GREEN", "pink", "teal", "Teal"]
        arguments = collect_arguments(
            rng,
            lambda r: ([r.choice(words) for _ in range(r.randint(3, 8))],),
            edges=[([],), (["red"],), (["red", "Red", "RED"],), (["blue", "red", "blue", "red"],)],
        )
        signature = "def drop_repeats(items: list[str]) -> list[str]:"
        return build_problem(self.name, seed, "drop_repeats", signature, description, reference, arguments)


class RunLength(ProblemTemplateBase):
    name = "run_length"

    def build(self, seed: str) -> Problem:
        rng = self.build_rng(seed)
        threshold = rng.randint(1, 3)
        reference = render_reference(
            """
            def encode_runs(items):
                runs = []
                for item in items:
                    if runs and runs[-1][0] == item:
                        runs[-1][1] += 1
                    else:
                        runs.append([item, 1])
                result = []
                for value, count in runs:
                    if count >= $threshold:
                        result.append([value, count])
                    else:
                        result.extend([value, 1] for _ in range(count))
                return result
            """,
            threshold=threshold,
        )
        short = (
            ""
            if threshold == 1
            else f" A run of fewer than {threshold} elements is not merged: each of its elements becomes its own "
            f"[value, 1] pair."
        )
        description = (
            "A run is a maximal stretch of equal adjacent elements of `items`. Return a list of [value, count] "
            f"pairs, one per run and in order, where count is the length of the run.{short} An empty list gives "
            "an empty list."
        )

        def sample(r: random.Random) -> tuple:
            items: list[int] = []
            for _ in range(r.randint(2, 5)):
                items += [r.randint(0, 3)] * r.randint(1, 4)
            return (items,)

        arguments = collect_arguments(rng, sample, edges=[([],), ([2],), ([1, 1, 1, 1],), ([1, 2, 1, 2],)])
        signature = "def encode_runs(items: list[int]) -> list[list[int]]:"
        return build_problem(self.name, seed, "encode_runs", signature, description, reference, arguments)


class Interleave(ProblemTemplateBase):
    name = "interleave"

    def build(self, seed: str) -> Problem:
        rng = self.build_rng(seed)
        policy, fill = rng.choice(["stop", "append", "pad"]), rng.choice([0, -1])
        body = {
            "stop": (
                "    result = []\n"
                "    for left, right in zip(first, second):\n"
                "        result += [left, right]\n"
                "    return result"
            ),
            "append": (
                "    result = []\n"
                "    for left, right in zip(first, second):\n"
                "        result += [left, right]\n"
                "    return result + first[len(second):] + second[len(first):]"
            ),
            "pad": (
                "    result = []\n"
                "    for index in range(max(len(first), len(second))):\n"
                f"        result.append(first[index] if index < len(first) else {fill})\n"
                f"        result.append(second[index] if index < len(second) else {fill})\n"
                "    return result"
            ),
        }[policy]
        reference = f"def interleave(first, second):\n{body}\n"
        rule = {
            "stop": "When the shorter list runs out, stop: the remaining elements of the longer list are left out.",
            "append": "When the shorter list runs out, append the remaining elements of the longer list in order.",
            "pad": (
                f"When the shorter list runs out, keep alternating and use the value {fill} in place of each "
                f"missing element, until the longer list is used up."
            ),
        }[policy]
        description = (
            "Return a list that alternates the elements of `first` and `second`, starting with the first element "
            f"of `first`: first[0], second[0], first[1], second[1], and so on. {rule}"
        )
        arguments = collect_arguments(
            rng,
            lambda r: (sample_int_list(r, 1, 9, 1, 5), sample_int_list(r, 1, 9, 1, 5)),
            edges=[([], []), ([1, 2, 3], []), ([], [4, 5]), ([1], [2, 3, 4, 5])],
        )
        signature = "def interleave(first: list[int], second: list[int]) -> list[int]:"
        return build_problem(self.name, seed, "interleave", signature, description, reference, arguments)


class Flatten(ProblemTemplateBase):
    name = "flatten"

    def build(self, seed: str) -> Problem:
        rng = self.build_rng(seed)
        depth = rng.randint(1, 2)
        reference = render_reference(
            """
            def flatten(items):
                def unfold(values, depth):
                    result = []
                    for value in values:
                        if isinstance(value, list) and depth > 0:
                            result.extend(unfold(value, depth - 1))
                        else:
                            result.append(value)
                    return result

                return unfold(items, $depth)
            """,
            depth=depth,
        )
        levels = "one level" if depth == 1 else "two levels"
        description = (
            f"`items` is a list whose elements are integers or lists nested to any depth. Remove {levels} of "
            f"nesting: an element that is a list is replaced by its own elements"
            + (", and a list among those is replaced by its elements once more" if depth == 2 else "")
            + ". Lists nested more deeply than that stay lists. Integers keep their order."
        )

        def nested(r: random.Random, level: int) -> list:
            return [
                nested(r, level - 1) if level > 0 and r.random() < 0.45 else r.randint(0, 9)
                for _ in range(r.randint(1, 3))
            ]

        arguments = collect_arguments(
            rng,
            lambda r: (nested(r, 3),),
            edges=[([],), ([1, 2],), ([[1], [[2]], [[[3]]]],), ([[], [[]], 4],)],
        )
        signature = "def flatten(items: list) -> list:"
        return build_problem(self.name, seed, "flatten", signature, description, reference, arguments)


class PairDifference(ProblemTemplateBase):
    name = "pair_difference"

    def build(self, seed: str) -> Problem:
        rng = self.build_rng(seed)
        gap = rng.randint(1, 4)
        reference = render_reference(
            """
            def count_pairs(items):
                count = 0
                for i in range(len(items)):
                    for j in range(i + 1, len(items)):
                        if abs(items[i] - items[j]) == $gap:
                            count += 1
                return count
            """,
            gap=gap,
        )
        description = (
            f"Return the number of pairs of positions i < j in `items` whose values differ by exactly {gap}, in "
            f"either direction. Equal values at different positions are different members of a pair, so in "
            f"[1, 1, {1 + gap}] there are two such pairs."
        )
        arguments = collect_arguments(
            rng,
            lambda r: (sample_int_list(r, 0, 8, 2, 8),),
            edges=[([],), ([3],), ([0, gap],), ([5, 5, 5],)],
        )
        signature = "def count_pairs(items: list[int]) -> int:"
        return build_problem(self.name, seed, "count_pairs", signature, description, reference, arguments)
