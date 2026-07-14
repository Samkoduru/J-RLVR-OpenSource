"""Fitting-corpus and coding-problem loaders for the coding domain.

Two independent things live here:
1. Prompts used to *fit* the Jacobian lens (Phase 1) -- generic-ish coding
   instructions, not tied to any specific problem's tests.
2. The hand-written coding problems used by the demo/reward verifier (Phase 3) --
   each with its own unit tests and an `expected_concepts` list.
"""

from __future__ import annotations

import json
import logging
import random
from pathlib import Path
from typing import Any

from j_rlvr.types import CodingProblem

logger = logging.getLogger(__name__)

MIN_FITTING_PROMPTS = 100
RECOMMENDED_FITTING_PROMPTS = 1000

# Templated, procedurally-generated coding prompts requiring zero network access.
# Used as the default fitting corpus so `fitting.py` is usable fully offline, and
# as the fallback when a real dataset is unreachable.
_SYNTHETIC_TASKS = [
    "compute the sum of a list of integers",
    "reverse a string",
    "check if a number is prime",
    "find the maximum value in a list",
    "count vowels in a string",
    "compute the factorial of a number",
    "check if a string is a palindrome",
    "find the nth Fibonacci number",
    "remove duplicates from a list",
    "sort a list of integers",
    "find the greatest common divisor of two numbers",
    "convert a string to uppercase",
    "count the occurrences of a word in a list",
    "merge two sorted lists",
    "flatten a nested list",
    "check if two strings are anagrams",
    "compute the average of a list of numbers",
    "find all pairs in a list that sum to a target value",
    "binary search a sorted list",
    "compute the running total of a list",
]
_SYNTHETIC_TEMPLATES = [
    "Write a Python function that {task}.",
    "Implement a function in Python to {task}.",
    "Write Python code to {task}. Include a short docstring.",
    "How would you {task} in Python? Write the function.",
]


def synthetic_fallback_prompts(n: int = 100, seed: int = 0) -> list[str]:
    """Procedurally generate `n` templated coding prompts with zero network
    dependency, so the fitting engine has a usable corpus offline. This is the
    default fitting corpus, and the fallback when a real dataset is unreachable.
    """
    rng = random.Random(seed)
    prompts = []
    for _ in range(n):
        task = rng.choice(_SYNTHETIC_TASKS)
        template = rng.choice(_SYNTHETIC_TEMPLATES)
        prompts.append(template.format(task=task))
    return prompts


def load_coding_fitting_prompts(
    tokenizer: Any,
    n_prompts: int = RECOMMENDED_FITTING_PROMPTS,
    max_tokens: int = 128,
    dataset_name: str = "sahil2801/CodeAlpaca-20k",
    split: str = "train",
    seed: int = 0,
) -> list[str]:
    """Pull a real coding-instruction dataset (via `datasets`) and apply the
    tokenizer's chat template to each example, truncated to `max_tokens`. Falls
    back to `synthetic_fallback_prompts` (with a warning, not a failure) if the
    dataset can't be loaded/reached or yields too few usable prompts.
    """
    try:
        import datasets

        ds = datasets.load_dataset(dataset_name, split=split)
        ds = ds.shuffle(seed=seed)
    except Exception as exc:  # noqa: BLE001 -- any load failure -> offline fallback
        logger.warning(
            "Could not load fitting dataset %r (%s); falling back to synthetic prompts.",
            dataset_name,
            exc,
        )
        return synthetic_fallback_prompts(n_prompts, seed=seed)

    prompts: list[str] = []
    for example in ds:
        instruction = example.get("instruction") or example.get("prompt")
        if not instruction:
            continue
        messages = [{"role": "user", "content": instruction}]
        try:
            text = tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
        except Exception:  # noqa: BLE001 -- tokenizer without a chat template
            text = instruction
        token_ids = tokenizer(text, truncation=True, max_length=max_tokens)["input_ids"]
        prompts.append(tokenizer.decode(token_ids, skip_special_tokens=False))
        if len(prompts) >= n_prompts:
            break

    if len(prompts) < MIN_FITTING_PROMPTS:
        logger.warning(
            "Dataset %r yielded only %d usable prompts (< %d minimum); "
            "topping up with synthetic prompts.",
            dataset_name,
            len(prompts),
            MIN_FITTING_PROMPTS,
        )
        prompts.extend(synthetic_fallback_prompts(n_prompts - len(prompts), seed=seed + 1))
    return prompts


def load_coding_problems(path: str | Path) -> list[CodingProblem]:
    """Parse a JSONL file of hand-written coding problems (see
    `examples/data/coding_problems.jsonl`) into `CodingProblem` records.

    Each line must be a JSON object with keys: id, prompt, test_code, and
    optionally reference_solution, expected_concepts.
    """
    problems = []
    with open(path, encoding="utf-8") as f:
        for line_num, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            record = json.loads(line)
            try:
                problems.append(
                    CodingProblem(
                        id=record["id"],
                        prompt=record["prompt"],
                        test_code=record["test_code"],
                        reference_solution=record.get("reference_solution"),
                        expected_concepts=record.get("expected_concepts", []),
                    )
                )
            except KeyError as exc:
                raise ValueError(f"{path}:{line_num}: missing required field {exc}") from exc
    return problems
