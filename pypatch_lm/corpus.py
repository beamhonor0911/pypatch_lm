"""Synthetic Python bug-repair corpus and PyTorch dataset utilities."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import torch
from torch.utils.data import Dataset

from pypatch_lm.py_tokenizer import PythonLexemeTokenizer, SEP_TOKEN


@dataclass(frozen=True)
class BugSample:
    """One labeled Python code-repair example."""

    sample_id: str
    category: str
    buggy_code: str
    description: str
    error_trace: str
    tests: str
    fixed_code: str


def build_synthetic_corpus() -> list[BugSample]:
    """Return a deterministic curated set of Python bug-repair tasks."""
    return [
        BugSample(
            sample_id="sum_range_off_by_one",
            category="off_by_one",
            buggy_code="def sum_to_n(n):\n    total = 0\n    for i in range(n):\n        total += i\n    return total",
            description="Include n in the cumulative sum from 1 to n.",
            error_trace="AssertionError: expected 15 for sum_to_n(5), got 10",
            tests="assert sum_to_n(5) == 15\nassert sum_to_n(1) == 1\nassert sum_to_n(0) == 0",
            fixed_code="def sum_to_n(n):\n    total = 0\n    for i in range(1, n + 1):\n        total += i\n    return total",
        ),
        BugSample(
            sample_id="safe_divide_zero",
            category="validation",
            buggy_code="def safe_divide(a, b):\n    return a / b",
            description="Return None when divisor b is zero.",
            error_trace="ZeroDivisionError: division by zero",
            tests="assert safe_divide(10, 2) == 5\nassert safe_divide(5, 0) is None",
            fixed_code="def safe_divide(a, b):\n    if b == 0:\n        return None\n    return a / b",
        ),
        BugSample(
            sample_id="max_item_negative",
            category="edge_case",
            buggy_code="def find_max(nums):\n    best = 0\n    for n in nums:\n        if n > best:\n            best = n\n    return best",
            description="Handle lists containing only negative numbers.",
            error_trace="AssertionError: find_max([-4, -2, -9]) returned 0 instead of -2",
            tests="assert find_max([-4, -2, -9]) == -2\nassert find_max([1, 7, 3]) == 7",
            fixed_code="def find_max(nums):\n    best = nums[0]\n    for n in nums[1:]:\n        if n > best:\n            best = n\n    return best",
        ),
        BugSample(
            sample_id="is_even_operator",
            category="operator",
            buggy_code="def is_even(n):\n    return n % 2 == 1",
            description="Fix parity check for even integers.",
            error_trace="AssertionError: is_even(4) returned False",
            tests="assert is_even(4) is True\nassert is_even(7) is False\nassert is_even(0) is True",
            fixed_code="def is_even(n):\n    return n % 2 == 0",
        ),
        BugSample(
            sample_id="factorial_base_case",
            category="recursion",
            buggy_code="def factorial(n):\n    return n * factorial(n - 1)",
            description="Add base case for n <= 1 to prevent infinite recursion.",
            error_trace="RecursionError: maximum recursion depth exceeded",
            tests="assert factorial(0) == 1\nassert factorial(1) == 1\nassert factorial(5) == 120",
            fixed_code="def factorial(n):\n    if n <= 1:\n        return 1\n    return n * factorial(n - 1)",
        ),
        BugSample(
            sample_id="mutable_default_list",
            category="state_mutation",
            buggy_code="def append_tag(tag, tags=[]):\n    tags.append(tag)\n    return tags",
            description="Avoid sharing a mutable default list across calls.",
            error_trace="AssertionError: second call retained items from first call",
            tests="assert append_tag('a') == ['a']\nassert append_tag('b') == ['b']",
            fixed_code="def append_tag(tag, tags=None):\n    if tags is None:\n        tags = []\n    tags.append(tag)\n    return tags",
        ),
        BugSample(
            sample_id="average_empty_list",
            category="edge_case",
            buggy_code="def average(values):\n    return sum(values) / len(values)",
            description="Return 0.0 when input list is empty.",
            error_trace="ZeroDivisionError: division by zero on []",
            tests="assert average([2, 4, 6]) == 4.0\nassert average([]) == 0.0",
            fixed_code="def average(values):\n    if not values:\n        return 0.0\n    return sum(values) / len(values)",
        ),
        BugSample(
            sample_id="palindrome_case_insensitive",
            category="string_ops",
            buggy_code="def is_palindrome(text):\n    return text == text[::-1]",
            description="Compare normalized lowercase text when checking palindromes.",
            error_trace="AssertionError: is_palindrome('Racecar') returned False",
            tests="assert is_palindrome('Racecar') is True\nassert is_palindrome('hello') is False",
            fixed_code="def is_palindrome(text):\n    clean = text.lower()\n    return clean == clean[::-1]",
        ),
        BugSample(
            sample_id="clamp_bounds_order",
            category="control_flow",
            buggy_code="def clamp(val, low, high):\n    if val < low:\n        return high\n    if val > high:\n        return low\n    return val",
            description="Return the violated bound instead of the opposite bound.",
            error_trace="AssertionError: clamp(-5, 0, 10) returned 10",
            tests="assert clamp(-5, 0, 10) == 0\nassert clamp(15, 0, 10) == 10\nassert clamp(4, 0, 10) == 4",
            fixed_code="def clamp(val, low, high):\n    if val < low:\n        return low\n    if val > high:\n        return high\n    return val",
        ),
        BugSample(
            sample_id="count_vowels_uppercase",
            category="string_ops",
            buggy_code="def count_vowels(text):\n    return sum(1 for ch in text if ch in 'aeiou')",
            description="Count both uppercase and lowercase vowels.",
            error_trace="AssertionError: count_vowels('AEIOU') returned 0",
            tests="assert count_vowels('AEIOU') == 5\nassert count_vowels('Python') == 1",
            fixed_code="def count_vowels(text):\n    return sum(1 for ch in text.lower() if ch in 'aeiou')",
        ),
        BugSample(
            sample_id="unique_preserve_order",
            category="control_flow",
            buggy_code="def unique_items(items):\n    return list(set(items))",
            description="Preserve original insertion order while deduplicating items.",
            error_trace="AssertionError: order lost in unique_items([3, 1, 3, 2])",
            tests="assert unique_items([3, 1, 3, 2]) == [3, 1, 2]\nassert unique_items([]) == []",
            fixed_code="def unique_items(items):\n    seen = set()\n    result = []\n    for item in items:\n        if item not in seen:\n            seen.add(item)\n            result.append(item)\n    return result",
        ),
        BugSample(
            sample_id="binary_search_mid",
            category="off_by_one",
            buggy_code="def binary_search(arr, target):\n    lo = 0\n    hi = len(arr)\n    while lo <= hi:\n        mid = (lo + hi) // 2\n        if arr[mid] == target:\n            return mid\n        if arr[mid] < target:\n            lo = mid + 1\n        else:\n            hi = mid - 1\n    return -1",
            description="Initialize hi to len(arr) - 1 to avoid IndexError.",
            error_trace="IndexError: list index out of range",
            tests="assert binary_search([1, 3, 5, 7], 5) == 2\nassert binary_search([1, 3, 5], 9) == -1",
            fixed_code="def binary_search(arr, target):\n    lo = 0\n    hi = len(arr) - 1\n    while lo <= hi:\n        mid = (lo + hi) // 2\n        if arr[mid] == target:\n            return mid\n        if arr[mid] < target:\n            lo = mid + 1\n        else:\n            hi = mid - 1\n    return -1",
        ),
        BugSample(
            sample_id="dict_get_default",
            category="edge_case",
            buggy_code="def get_count(counts, key):\n    return counts[key]",
            description="Return 0 when key is missing from dictionary.",
            error_trace="KeyError: 'missing'",
            tests="assert get_count({'a': 2}, 'a') == 2\nassert get_count({'a': 2}, 'b') == 0",
            fixed_code="def get_count(counts, key):\n    return counts.get(key, 0)",
        ),
        BugSample(
            sample_id="fib_zero_index",
            category="recursion",
            buggy_code="def fib(n):\n    if n == 1:\n        return 1\n    return fib(n - 1) + fib(n - 2)",
            description="Handle fib(0) == 0 base case.",
            error_trace="RecursionError: maximum recursion depth exceeded on fib(0)",
            tests="assert fib(0) == 0\nassert fib(1) == 1\nassert fib(6) == 8",
            fixed_code="def fib(n):\n    if n <= 1:\n        return n\n    return fib(n - 1) + fib(n - 2)",
        ),
        BugSample(
            sample_id="celsius_to_fahrenheit",
            category="operator",
            buggy_code="def c_to_f(c):\n    return c * 9 / 5 - 32",
            description="Add 32 instead of subtracting 32 in conversion formula.",
            error_trace="AssertionError: c_to_f(0) returned -32",
            tests="assert c_to_f(0) == 32\nassert c_to_f(100) == 212",
            fixed_code="def c_to_f(c):\n    return c * 9 / 5 + 32",
        ),
        BugSample(
            sample_id="reverse_words_join",
            category="string_ops",
            buggy_code="def reverse_words(sentence):\n    words = sentence.split()\n    return ''.join(reversed(words))",
            description="Join reversed words with single spaces.",
            error_trace="AssertionError: missing spaces between reversed words",
            tests="assert reverse_words('hello world') == 'world hello'\nassert reverse_words('a b c') == 'c b a'",
            fixed_code="def reverse_words(sentence):\n    words = sentence.split()\n    return ' '.join(reversed(words))",
        ),
        BugSample(
            sample_id="flatten_one_level",
            category="control_flow",
            buggy_code="def flatten(nested):\n    out = []\n    for sub in nested:\n        out.append(sub)\n    return out",
            description="Extend output with each sublist instead of appending sublists.",
            error_trace="AssertionError: output remained nested",
            tests="assert flatten([[1, 2], [3], []]) == [1, 2, 3]\nassert flatten([]) == []",
            fixed_code="def flatten(nested):\n    out = []\n    for sub in nested:\n        out.extend(sub)\n    return out",
        ),
        BugSample(
            sample_id="positive_filter",
            category="operator",
            buggy_code="def keep_positive(nums):\n    return [x for x in nums if x >= 0]",
            description="Exclude zero so only strictly positive integers are kept.",
            error_trace="AssertionError: zero was not excluded",
            tests="assert keep_positive([-1, 0, 2, 5]) == [2, 5]\nassert keep_positive([0, -3]) == []",
            fixed_code="def keep_positive(nums):\n    return [x for x in nums if x > 0]",
        ),
        BugSample(
            sample_id="square_all_return",
            category="control_flow",
            buggy_code="def square_all(nums):\n    res = [x * x for x in nums]",
            description="Return the computed list of squared numbers.",
            error_trace="AssertionError: function returned None",
            tests="assert square_all([2, 3]) == [4, 9]\nassert square_all([]) == []",
            fixed_code="def square_all(nums):\n    res = [x * x for x in nums]\n    return res",
        ),
        BugSample(
            sample_id="min_two_values",
            category="operator",
            buggy_code="def min_pair(a, b):\n    return a if a > b else b",
            description="Return the smaller value instead of the larger value.",
            error_trace="AssertionError: min_pair(3, 9) returned 9",
            tests="assert min_pair(3, 9) == 3\nassert min_pair(-1, -5) == -5",
            fixed_code="def min_pair(a, b):\n    return a if a < b else b",
        ),
    ]


def format_prompt(
    buggy_code: str,
    description: str = "",
    error_trace: str = "",
    tests: str = "",
) -> str:
    """Format a structured repair prompt ending with the patch marker."""
    sections = [
        f"# BUGGY\n{buggy_code.strip()}",
        f"# NOTE\n{description.strip()}" if description.strip() else "# NOTE\nFix bug.",
        f"# ERROR\n{error_trace.strip()}" if error_trace.strip() else "# ERROR\nNone",
        f"# TESTS\n{tests.strip()}" if tests.strip() else "# TESTS\nNone",
        "# PATCH",
    ]
    return "\n".join(sections)


def format_training_record(sample: BugSample) -> str:
    """Format a full prompt + target repair sequence separated by SEP_TOKEN."""
    prompt = format_prompt(
        buggy_code=sample.buggy_code,
        description=sample.description,
        error_trace=sample.error_trace,
        tests=sample.tests,
    )
    return f"{prompt}\n{sample.fixed_code.strip()}"


def extract_patch_code(decoded_text: str) -> str:
    """Extract the repaired Python body following the # PATCH marker."""
    marker = "# PATCH"
    if marker in decoded_text:
        return decoded_text.split(marker, maxsplit=1)[1].strip()
    return decoded_text.strip()


def split_dataset(
    samples: Sequence[BugSample],
    val_fraction: float = 0.2,
) -> tuple[list[BugSample], list[BugSample]]:
    """Deterministically split samples into train and validation subsets."""
    if not samples:
        return [], []
    val_count = max(1, int(round(len(samples) * val_fraction)))
    if len(samples) <= 1:
        return list(samples), list(samples)
    val_count = min(val_count, len(samples) - 1)
    train_items = list(samples[:-val_count])
    val_items = list(samples[-val_count:])
    return train_items, val_items


class RepairSequenceDataset(Dataset):
    """Padded next-token dataset over formatted Python repair records."""

    def __init__(
        self,
        samples: Sequence[BugSample],
        tokenizer: PythonLexemeTokenizer,
        context_length: int,
    ) -> None:
        self.tokenizer = tokenizer
        self.context_length = context_length
        self.sequences: list[torch.Tensor] = []

        for sample in samples:
            prompt_text = format_prompt(
                sample.buggy_code,
                sample.description,
                sample.error_trace,
                sample.tests,
            )
            prompt_ids = tokenizer.encode(prompt_text, add_bos=True, add_eos=False)
            target_ids = tokenizer.encode(sample.fixed_code, add_bos=False, add_eos=True)
            combined = prompt_ids + [tokenizer.sep_id] + target_ids

            # Keep up to context_length + 1 tokens so (inputs, targets) align cleanly.
            max_len = context_length + 1
            if len(combined) > max_len:
                combined = combined[-max_len:]

            pad_needed = max_len - len(combined)
            padded = combined + [tokenizer.pad_id] * pad_needed
            self.sequences.append(torch.tensor(padded, dtype=torch.long))

    def __len__(self) -> int:
        return len(self.sequences)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        seq = self.sequences[idx]
        return seq[:-1], seq[1:]


def extract_target_after_sep(
    token_ids: Sequence[int],
    tokenizer: PythonLexemeTokenizer,
) -> str:
    """Decode only the generated target segment after SEP_TOKEN if present."""
    ids = list(token_ids)
    if tokenizer.sep_id in ids:
        sep_idx = ids.index(tokenizer.sep_id)
        ids = ids[sep_idx + 1 :]
    return tokenizer.decode(ids, stop_at_eos=True)
