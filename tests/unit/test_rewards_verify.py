from __future__ import annotations

from j_rlvr.rewards import extract_code_block, r_verify

PASSING_TEST_CODE = "def test_add():\n    assert add(2, 3) == 5\n"


def _completion_with_code(body: str) -> str:
    return f"Here is my solution:\n```python\n{body}\n```\n"


def test_extract_code_block_basic():
    text = _completion_with_code("def add(a, b):\n    return a + b")
    code = extract_code_block(text)
    assert code is not None
    assert "def add" in code


def test_extract_code_block_no_fence_returns_none():
    assert extract_code_block("just plain text, no code fence") is None


def test_r_verify_passing_solution():
    completion = _completion_with_code("def add(a, b):\n    return a + b")
    scores = r_verify(
        prompts=["write add"], completions=[completion], test_code=[PASSING_TEST_CODE]
    )
    assert scores == [1.0]


def test_r_verify_failing_solution():
    completion = _completion_with_code("def add(a, b):\n    return a - b")  # wrong
    scores = r_verify(
        prompts=["write add"], completions=[completion], test_code=[PASSING_TEST_CODE]
    )
    assert scores == [0.0]


def test_r_verify_no_code_block_scores_zero():
    scores = r_verify(
        prompts=["write add"],
        completions=["I refuse to write code."],
        test_code=[PASSING_TEST_CODE],
    )
    assert scores == [0.0]


def test_r_verify_requires_test_code_kwarg():
    try:
        r_verify(prompts=["p"], completions=["c"])
        raise AssertionError("expected ValueError")
    except ValueError as exc:
        assert "test_code" in str(exc)
