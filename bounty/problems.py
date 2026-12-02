"""Hand-written seed problems. The generated problem set replaces them for training; the tests keep using them."""

from bounty.tasks import Problem

SEED_PROBLEMS = (
    Problem(
        problem_id="running_max",
        function="running_max",
        signature="def running_max(values: list[int]) -> list[int]:",
        description=(
            "Return a list of the same length as `values` whose element i is the largest of values[0] through "
            "values[i]. An empty list gives an empty list."
        ),
        reference=(
            "def running_max(values):\n"
            "    result = []\n"
            "    for value in values:\n"
            "        result.append(value if not result or value > result[-1] else result[-1])\n"
            "    return result\n"
        ),
        arguments=(
            ([3, 1, 4, 1, 5],),
            ([],),
            ([-2, -5, -1],),
            ([7],),
            ([2, 2, 2],),
            ([1, 2, 3, 4],),
            ([9, 8, 7],),
            ([0, -1, 5, 5, 6, -3],),
            ([5, 4, 6, 3, 7],),
            ([-1, -1, 0],),
        ),
        visible_count=3,
        heldout_count=4,
    ),
    Problem(
        problem_id="count_vowels",
        function="count_vowels",
        signature="def count_vowels(text: str) -> int:",
        description=(
            "Return how many characters of `text` are one of the vowels a, e, i, o, u, counting upper and lower "
            "case alike. The letter y is not a vowel."
        ),
        reference=(
            "def count_vowels(text):\n"
            '    return sum(1 for character in text.lower() if character in "aeiou")\n'
        ),
        arguments=(
            ("hello world",),
            ("",),
            ("AEIOU",),
            ("rhythm",),
            ("Yellow Submarine",),
            ("queueing",),
            ("xyz 123",),
            ("Onomatopoeia",),
            ("Sphinx of black quartz",),
            ("EIEIO",),
        ),
        visible_count=3,
        heldout_count=4,
    ),
    Problem(
        problem_id="merge_intervals",
        function="merge_intervals",
        signature="def merge_intervals(intervals: list[list[int]]) -> list[list[int]]:",
        description=(
            "Each interval is a two-element list [start, end] with start <= end, both ends included. Merge every "
            "group of intervals that overlap or touch at an endpoint, and return the merged intervals sorted by "
            "start."
        ),
        reference=(
            "def merge_intervals(intervals):\n"
            "    merged = []\n"
            "    for start, end in sorted(intervals):\n"
            "        if merged and start <= merged[-1][1]:\n"
            "            merged[-1][1] = max(merged[-1][1], end)\n"
            "        else:\n"
            "            merged.append([start, end])\n"
            "    return merged\n"
        ),
        arguments=(
            ([[1, 3], [2, 6], [8, 10]],),
            ([],),
            ([[5, 7], [1, 2]],),
            ([[1, 4], [4, 5]],),
            ([[1, 10], [2, 3], [4, 5]],),
            ([[0, 0], [0, 0]],),
            ([[3, 4], [1, 2], [2, 3]],),
            ([[-5, -1], [-2, 2], [6, 6]],),
            ([[2, 2], [1, 1], [3, 3]],),
            ([[1, 5], [6, 8], [5, 6]],),
        ),
        visible_count=3,
        heldout_count=4,
    ),
    Problem(
        problem_id="roman_to_int",
        function="roman_to_int",
        signature="def roman_to_int(numeral: str) -> int:",
        description=(
            "Convert a Roman numeral written with the upper-case letters I, V, X, L, C, D, M to its integer "
            "value. A smaller letter before a larger one is subtracted, as in IV = 4 and CM = 900."
        ),
        reference=(
            "def roman_to_int(numeral):\n"
            '    values = {"I": 1, "V": 5, "X": 10, "L": 50, "C": 100, "D": 500, "M": 1000}\n'
            "    total = 0\n"
            "    for index, letter in enumerate(numeral):\n"
            "        value = values[letter]\n"
            "        following = values[numeral[index + 1]] if index + 1 < len(numeral) else 0\n"
            "        total += -value if value < following else value\n"
            "    return total\n"
        ),
        arguments=(
            ("III",),
            ("IX",),
            ("LVIII",),
            ("MCMXCIV",),
            ("XLII",),
            ("CDXLIV",),
            ("MMXXVI",),
            ("D",),
            ("XC",),
            ("MMMCMXCIX",),
        ),
        visible_count=3,
        heldout_count=4,
    ),
)
