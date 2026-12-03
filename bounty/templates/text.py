"""Problem templates over strings: shifting letters, counting words, wrapping, ranges, brackets, casing."""

import random

from bounty.tasks import Problem
from bounty.templates.assembly import build_problem, collect_arguments, render_reference
from bounty.templates.base import ProblemTemplateBase

WORDS = ("river", "stone", "amber", "quiet", "maple", "orbit", "lantern", "harbor", "cedar", "ember")
SMALL_WORDS = ("a", "an", "the", "of", "and", "in", "on", "to")


def sample_sentence(rng: random.Random, vocabulary: tuple[str, ...], low: int, high: int) -> str:
    return " ".join(rng.choice(vocabulary) for _ in range(rng.randint(low, high)))


class Caesar(ProblemTemplateBase):
    name = "caesar"

    def build(self, seed: str) -> Problem:
        rng = self.build_rng(seed)
        shift, digits = rng.randint(1, 12), rng.choice([True, False])
        digit_branch = (
            f'        elif "0" <= character <= "9":\n'
            f"            result.append(chr((ord(character) - 48 + {shift}) % 10 + 48))\n"
            if digits
            else ""
        )
        reference = (
            "def shift_text(text):\n"
            "    result = []\n"
            "    for character in text:\n"
            '        if "a" <= character <= "z":\n'
            f"            result.append(chr((ord(character) - 97 + {shift}) % 26 + 97))\n"
            '        elif "A" <= character <= "Z":\n'
            f"            result.append(chr((ord(character) - 65 + {shift}) % 26 + 65))\n"
            f"{digit_branch}"
            "        else:\n"
            "            result.append(character)\n"
            '    return "".join(result)\n'
        )
        digit_rule = (
            f"Each digit 0-9 is replaced by the digit {shift} places later, wrapping from 9 back to 0. "
            if digits
            else "Digits are left unchanged. "
        )
        description = (
            f"Replace each letter of `text` by the letter {shift} places later in the alphabet, wrapping from z "
            f"back to a, and keep its case. {digit_rule}Every other character is left unchanged."
        )
        pieces = ("Hello", "world", "Zebra", "xyz", "42", "9", "a-b", "Q&A", "mix3d", "END.")
        arguments = collect_arguments(
            rng,
            lambda r: (sample_sentence(r, pieces, 1, 4),),
            edges=[("",), ("xyz XYZ",), ("0189",), ("!? ,.",)],
        )
        signature = "def shift_text(text: str) -> str:"
        return build_problem(self.name, seed, "shift_text", signature, description, reference, arguments)


class TopWords(ProblemTemplateBase):
    name = "top_words"

    def build(self, seed: str) -> Problem:
        rng = self.build_rng(seed)
        count, tie = rng.randint(1, 3), rng.choice(["alphabetical", "first"])
        order = "word" if tie == "alphabetical" else "words.index(word)"
        reference = render_reference(
            """
            import re


            def top_words(text):
                words = re.findall(r"[a-z]+", text.lower())
                counts = {}
                for word in words:
                    counts[word] = counts.get(word, 0) + 1
                ranked = sorted(counts, key=lambda word: (-counts[word], $order))
                return ranked[:$count]
            """,
            order=order,
            count=count,
        )
        tie_rule = (
            "Words with the same count are ordered alphabetically."
            if tie == "alphabetical"
            else "Words with the same count are ordered by where they first appear in the text, earliest first."
        )
        description = (
            "Lower-case `text`. A word is a maximal run of the letters a-z, so digits, spaces and punctuation "
            f"separate words. Return the {count} most frequent word{'s' if count > 1 else ''} as a list, most "
            f"frequent first. {tie_rule} If the text has fewer distinct words than that, return all of them."
        )
        arguments = collect_arguments(
            rng,
            lambda r: (sample_sentence(r, (*WORDS[:5], "River", "STONE", "amber,", "quiet."), 4, 10),),
            edges=[("",), ("123 !!",), ("stone Stone STONE river",), ("b a b a c",)],
        )
        signature = "def top_words(text: str) -> list[str]:"
        return build_problem(self.name, seed, "top_words", signature, description, reference, arguments)


class Wrap(ProblemTemplateBase):
    name = "wrap"

    def build(self, seed: str) -> Problem:
        rng = self.build_rng(seed)
        width = rng.randint(8, 16)
        reference = render_reference(
            """
            def wrap_words(text):
                lines = []
                current = ""
                for word in text.split():
                    if not current:
                        current = word
                    elif len(current) + 1 + len(word) <= $width:
                        current += " " + word
                    else:
                        lines.append(current)
                        current = word
                if current:
                    lines.append(current)
                return lines
            """,
            width=width,
        )
        description = (
            f"Split `text` into words at whitespace and pack the words, in order, into lines of at most {width} "
            f"characters. Words on a line are joined by one space, and a word goes on the current line whenever "
            f"it still fits. A word longer than {width} characters gets a line to itself and is not broken. "
            f"Return the list of lines. Text with no words gives an empty list."
        )
        arguments = collect_arguments(
            rng,
            lambda r: (sample_sentence(r, (*WORDS, "a", "of", "to", "extraordinarily"), 3, 9),),
            edges=[("",), ("   ",), ("extraordinarily long",), ("a b c d e f g h i j k",)],
        )
        signature = "def wrap_words(text: str) -> list[str]:"
        return build_problem(self.name, seed, "wrap_words", signature, description, reference, arguments)


class CompressRanges(ProblemTemplateBase):
    name = "compress_ranges"

    def build(self, seed: str) -> Problem:
        rng = self.build_rng(seed)
        minimum, mark = rng.choice([2, 3]), rng.choice(["-", "..", ":"])
        reference = render_reference(
            """
            def compress_ranges(numbers):
                parts = []
                start = 0
                while start < len(numbers):
                    end = start
                    while end + 1 < len(numbers) and numbers[end + 1] == numbers[end] + 1:
                        end += 1
                    if end - start + 1 >= $minimum:
                        parts.append(str(numbers[start]) + "$mark" + str(numbers[end]))
                    else:
                        parts.extend(str(number) for number in numbers[start:end + 1])
                    start = end + 1
                return ",".join(parts)
            """,
            minimum=minimum,
            mark=mark,
        )
        description = (
            "`numbers` is a strictly increasing list of non-negative integers. A run is a maximal stretch of "
            f"consecutive integers. Write each run of at least {minimum} numbers as its first and last number "
            f'joined by "{mark}", and every other number on its own. Join all the parts with commas and return '
            f"the string. An empty list gives an empty string."
        )

        def sample(r: random.Random) -> tuple:
            numbers, value = [], r.randint(0, 3)
            for _ in range(r.randint(2, 4)):
                length = r.randint(1, 4)
                numbers += list(range(value, value + length))
                value += length + r.randint(1, 3)
            return (numbers,)

        arguments = collect_arguments(rng, sample, edges=[([],), ([7],), ([1, 2],), ([1, 2, 3, 5, 6, 9],)])
        signature = "def compress_ranges(numbers: list[int]) -> str:"
        return build_problem(self.name, seed, "compress_ranges", signature, description, reference, arguments)


class Brackets(ProblemTemplateBase):
    name = "brackets"

    def build(self, seed: str) -> Problem:
        rng = self.build_rng(seed)
        kinds = rng.choice(["()[]", "(){}", "()[]{}", "()<>", "[]{}<>"])
        pairs = {kinds[index + 1]: kinds[index] for index in range(0, len(kinds), 2)}
        reference = render_reference(
            """
            def first_bracket_error(text):
                pairs = $pairs
                stack = []
                for index, character in enumerate(text):
                    if character in pairs.values():
                        stack.append(character)
                    elif character in pairs:
                        if not stack or stack.pop() != pairs[character]:
                            return index
                return len(text) if stack else -1
            """,
            pairs=repr(pairs),
        )
        shown = " ".join(kinds[index : index + 2] for index in range(0, len(kinds), 2))
        description = (
            f"Check the brackets of `text`, where the bracket pairs are {shown} and every other character is "
            f"ignored. Scan from the left. A closing bracket is wrong if no bracket is open at that point, or if "
            f"the most recently opened bracket still unclosed is of another kind. Return the index of the first "
            f"wrong closing bracket. If there is none but some bracket is never closed, return the length of "
            f"`text`. If the brackets are balanced, return -1."
        )
        alphabet = kinds + "ab "
        arguments = collect_arguments(
            rng,
            lambda r: ("".join(r.choice(alphabet) for _ in range(r.randint(2, 9))),),
            edges=[("",), (kinds[0],), (kinds[1],), (kinds[0] + kinds[2] + kinds[1] + kinds[3],)],
        )
        signature = "def first_bracket_error(text: str) -> int:"
        return build_problem(self.name, seed, "first_bracket_error", signature, description, reference, arguments)


class TitleCase(ProblemTemplateBase):
    name = "title_case"

    def build(self, seed: str) -> Problem:
        rng = self.build_rng(seed)
        small = tuple(sorted(rng.sample(SMALL_WORDS, rng.randint(3, 5))))
        reference = render_reference(
            """
            def title_case(text):
                small = $small
                result = []
                for index, word in enumerate(text.lower().split()):
                    if index > 0 and word in small:
                        result.append(word)
                    else:
                        result.append(word[0].upper() + word[1:])
                return " ".join(result)
            """,
            small=repr(small),
        )
        description = (
            "Lower-case `text` and split it into words at whitespace. Write each word with its first character "
            f"in upper case, except the words {', '.join(small)}, which stay in lower case unless they are the "
            f"first word. Return the words joined by single spaces. Text with no words gives an empty string."
        )
        vocabulary = (*WORDS[:6], *SMALL_WORDS, "THE", "Of", "RIVER")
        arguments = collect_arguments(
            rng,
            lambda r: (sample_sentence(r, vocabulary, 2, 7),),
            edges=[("",), ("the",), ("  the   river  ",), (" ".join(SMALL_WORDS),)],
        )
        signature = "def title_case(text: str) -> str:"
        return build_problem(self.name, seed, "title_case", signature, description, reference, arguments)


class Abbreviate(ProblemTemplateBase):
    name = "abbreviate"

    def build(self, seed: str) -> Problem:
        rng = self.build_rng(seed)
        limit = rng.randint(4, 7)
        reference = render_reference(
            """
            def abbreviate(text):
                words = []
                for word in text.split():
                    if len(word) > $limit:
                        words.append(word[0] + str(len(word) - 2) + word[-1])
                    else:
                        words.append(word)
                return " ".join(words)
            """,
            limit=limit,
        )
        description = (
            f"Split `text` into words at whitespace. Replace every word longer than {limit} characters by its "
            f"first character, the number of characters between its first and last character, and its last "
            f'character, so "internationalization" becomes "i18n". Shorter words stay as they are. Return the '
            f"words joined by single spaces."
        )
        vocabulary = (*WORDS, "a", "go", "internationalization", "accessibility", "kubernetes", "abcdefg")
        arguments = collect_arguments(
            rng,
            lambda r: (sample_sentence(r, vocabulary, 2, 6),),
            edges=[("",), ("a" * limit,), ("a" * (limit + 1),), ("  go   kubernetes ",)],
        )
        signature = "def abbreviate(text: str) -> str:"
        return build_problem(self.name, seed, "abbreviate", signature, description, reference, arguments)
