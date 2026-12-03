"""Problem templates over integers: bases, weighted checksums, recurrences, coin change, clock times, summaries."""

from bounty.tasks import Problem
from bounty.templates.assembly import build_problem, collect_arguments, render_reference, sample_int_list
from bounty.templates.base import ProblemTemplateBase


class ToBase(ProblemTemplateBase):
    name = "to_base"

    def build(self, seed: str) -> Problem:
        rng = self.build_rng(seed)
        base, width = rng.choice([2, 3, 5, 7, 8, 12, 16]), rng.choice([0, 4, 6])
        digits = "0123456789ABCDEF" if rng.random() < 0.5 else "0123456789abcdef"
        padded = f'.rjust({width}, "0")' if width else ""
        reference = render_reference(
            """
            def to_base(number):
                digits = "$digits"
                text = ""
                while number > 0:
                    text = digits[number % $base] + text
                    number //= $base
                return (text or "0")$padded
            """,
            digits=digits[:base],
            base=base,
            padded=padded,
        )
        letters = f" Digits above 9 are written with the letters {digits[10:base]}." if base > 10 else ""
        pad_rule = (
            f" If the result has fewer than {width} characters, put zeros in front until it has {width}."
            if width
            else ""
        )
        description = (
            f"`number` is a non-negative integer. Return it written in base {base} as a string, most significant "
            f'digit first. Zero is written "0".{letters}{pad_rule}'
        )
        arguments = collect_arguments(
            rng,
            lambda r: (r.randint(1, 5000),),
            edges=[(0,), (1,), (base,), (base**3 - 1,)],
        )
        signature = "def to_base(number: int) -> str:"
        return build_problem(self.name, seed, "to_base", signature, description, reference, arguments)


class WeightedChecksum(ProblemTemplateBase):
    name = "checksum"

    def build(self, seed: str) -> Problem:
        rng = self.build_rng(seed)
        weights = rng.choice([(1, 3), (2, 1), (1, 2, 3), (7, 3, 1), (3, 1, 4)])
        side, modulus = rng.choice(["right", "left"]), rng.choice([7, 10, 11])
        order = "digits[::-1]" if side == "right" else "digits"
        reference = render_reference(
            """
            def checksum(digits):
                weights = $weights
                total = 0
                for index, character in enumerate($order):
                    total += int(character) * weights[index % len(weights)]
                return total % $modulus
            """,
            weights=repr(list(weights)),
            order=order,
            modulus=modulus,
        )
        end = "last digit and moving left" if side == "right" else "first digit and moving right"
        description = (
            f"`digits` is a string of decimal digits. Starting with the {end}, multiply each digit by a weight "
            f"taken from the list {list(weights)}: the first digit visited gets the first weight, the next digit "
            f"the next weight, and after the last weight the list starts again. Return the sum of the products "
            f"modulo {modulus}. An empty string gives 0."
        )
        arguments = collect_arguments(
            rng,
            lambda r: ("".join(str(r.randint(0, 9)) for _ in range(r.randint(2, 10))),),
            edges=[("",), ("7",), ("0000",), ("9" * (len(weights) + 1),)],
        )
        signature = "def checksum(digits: str) -> int:"
        return build_problem(self.name, seed, "checksum", signature, description, reference, arguments)


class Recurrence(ProblemTemplateBase):
    name = "recurrence"

    def build(self, seed: str) -> Problem:
        rng = self.build_rng(seed)
        first, second = rng.randint(0, 3), rng.randint(1, 4)
        near, far, modulus = rng.randint(1, 3), rng.randint(1, 3), rng.choice([97, 101, 1000])
        reference = render_reference(
            """
            def sequence_term(index):
                previous, current = $first, $second
                if index == 0:
                    return previous
                for _ in range(index - 1):
                    previous, current = current, ($near * current + $far * previous) % $modulus
                return current
            """,
            first=first,
            second=second,
            near=near,
            far=far,
            modulus=modulus,
        )
        description = (
            f"A sequence starts with term 0 equal to {first} and term 1 equal to {second}. Every later term is "
            f"{near} times the term before it plus {far} times the term two places before it, reduced modulo "
            f"{modulus}. Return the term at position `index`, where `index` is a non-negative integer."
        )
        arguments = collect_arguments(rng, lambda r: (r.randint(3, 60),), edges=[(0,), (1,), (2,), (100,)])
        signature = "def sequence_term(index: int) -> int:"
        return build_problem(self.name, seed, "sequence_term", signature, description, reference, arguments)


class MinCoins(ProblemTemplateBase):
    name = "min_coins"

    def build(self, seed: str) -> Problem:
        rng = self.build_rng(seed)
        coins = rng.choice([(1, 5, 10, 25), (2, 5, 7), (3, 7, 11), (4, 9), (1, 6, 10), (5, 8)])
        reference = render_reference(
            """
            def fewest_coins(amount):
                coins = $coins
                best = [0] + [None] * amount
                for value in range(1, amount + 1):
                    reachable = [best[value - coin] for coin in coins if coin <= value]
                    options = [count for count in reachable if count is not None]
                    if options:
                        best[value] = min(options) + 1
                return -1 if best[amount] is None else best[amount]
            """,
            coins=repr(list(coins)),
        )
        description = (
            f"Coins come in the values {', '.join(str(coin) for coin in coins)}, with as many of each as needed. "
            f"Return the smallest number of coins whose values add up to exactly `amount`, a non-negative "
            f"integer. Return 0 for an amount of 0, and -1 if no combination of coins gives the amount."
        )
        arguments = collect_arguments(
            rng, lambda r: (r.randint(2, 70),), edges=[(0,), (1,), (coins[0],), (coins[-1] * 3 + 1,)]
        )
        signature = "def fewest_coins(amount: int) -> int:"
        return build_problem(self.name, seed, "fewest_coins", signature, description, reference, arguments)


class ClockAdd(ProblemTemplateBase):
    name = "clock_add"

    def build(self, seed: str) -> Problem:
        rng = self.build_rng(seed)
        twelve_hour = rng.choice([True, False])
        if twelve_hour:
            ending = (
                "    hour = total // 60\n"
                '    suffix = "AM" if hour < 12 else "PM"\n'
                '    return f"{hour % 12 or 12}:{total % 60:02d} {suffix}"'
            )
            form = (
                'Return the new time on a 12-hour clock as "H:MM AM" or "H:MM PM": the hour has no leading zero, '
                "midnight is 12:00 AM and noon is 12:00 PM."
            )
        else:
            ending = '    return f"{total // 60:02d}:{total % 60:02d}"'
            form = 'Return the new time in the same "HH:MM" form, with two digits for the hour and for the minute.'
        reference = (
            "def add_minutes(time, minutes):\n"
            '    hours, past = (int(part) for part in time.split(":"))\n'
            "    total = (hours * 60 + past + minutes) % 1440\n"
            f"{ending}\n"
        )
        description = (
            '`time` is a time of day on a 24-hour clock written "HH:MM". Move it forward by `minutes` minutes, '
            "or backward if `minutes` is negative, wrapping around midnight as often as needed. " + form
        )
        arguments = collect_arguments(
            rng,
            lambda r: (f"{r.randint(0, 23):02d}:{r.randint(0, 59):02d}", r.randint(-900, 1900)),
            edges=[("00:00", 0), ("23:59", 1), ("00:00", -1), ("12:00", 1440 * 2 + 720)],
        )
        signature = "def add_minutes(time: str, minutes: int) -> str:"
        return build_problem(self.name, seed, "add_minutes", signature, description, reference, arguments)


class Summary(ProblemTemplateBase):
    name = "summary"

    def build(self, seed: str) -> Problem:
        rng = self.build_rng(seed)
        median, tie = rng.choice(["lower", "upper"]), rng.choice(["smallest", "largest"])
        middle = "(len(ordered) - 1) // 2" if median == "lower" else "len(ordered) // 2"
        pick = "min" if tie == "smallest" else "max"
        reference = render_reference(
            """
            def summarize(values):
                if not values:
                    return []
                ordered = sorted(values)
                counts = {}
                for value in values:
                    counts[value] = counts.get(value, 0) + 1
                most = max(counts.values())
                mode = $pick(value for value, count in counts.items() if count == most)
                return [ordered[0], ordered[-1], ordered[$middle], mode]
            """,
            pick=pick,
            middle=middle,
        )
        description = (
            "Return a list of four numbers describing `values`: the smallest value, the largest value, the "
            f"median and the most common value. For a list of even length the median is the {median} of the two "
            f"middle values after sorting. If several values are equally common, use the {tie} of them. An "
            f"empty list gives an empty list."
        )
        arguments = collect_arguments(
            rng,
            lambda r: (sample_int_list(r, -4, 6, 2, 9),),
            edges=[([],), ([3],), ([1, 2],), ([2, 2, 5, 5],)],
        )
        signature = "def summarize(values: list[int]) -> list[int]:"
        return build_problem(self.name, seed, "summarize", signature, description, reference, arguments)
