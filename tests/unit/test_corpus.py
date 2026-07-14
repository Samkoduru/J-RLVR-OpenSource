from __future__ import annotations

import json

from j_rlvr import corpus


def test_synthetic_fallback_prompts_count_and_determinism():
    prompts_a = corpus.synthetic_fallback_prompts(n=50, seed=1)
    prompts_b = corpus.synthetic_fallback_prompts(n=50, seed=1)
    assert len(prompts_a) == 50
    assert prompts_a == prompts_b  # deterministic given the same seed
    assert all(isinstance(p, str) and p for p in prompts_a)


def test_synthetic_fallback_prompts_seed_changes_output():
    prompts_a = corpus.synthetic_fallback_prompts(n=20, seed=1)
    prompts_b = corpus.synthetic_fallback_prompts(n=20, seed=2)
    assert prompts_a != prompts_b


def test_load_coding_problems(tmp_path):
    path = tmp_path / "problems.jsonl"
    records = [
        {
            "id": "p1",
            "prompt": "Write a function.",
            "test_code": "def test_x():\n    assert True\n",
            "expected_concepts": ["loop"],
        },
        {
            "id": "p2",
            "prompt": "Write another function.",
            "test_code": "def test_y():\n    assert True\n",
        },
    ]
    with open(path, "w") as f:
        for record in records:
            f.write(json.dumps(record) + "\n")

    problems = corpus.load_coding_problems(path)
    assert len(problems) == 2
    assert problems[0].id == "p1"
    assert problems[0].expected_concepts == ["loop"]
    assert problems[1].expected_concepts == []  # defaults to empty list


def test_load_coding_problems_missing_field_raises(tmp_path):
    path = tmp_path / "bad.jsonl"
    path.write_text(json.dumps({"id": "p1", "prompt": "x"}) + "\n")
    try:
        corpus.load_coding_problems(path)
        raise AssertionError("expected ValueError")
    except ValueError as exc:
        assert "test_code" in str(exc)


def test_real_coding_problems_file_parses():
    """The actual hand-written problem set used by the demo must parse cleanly."""
    repo_root = __import__("pathlib").Path(__file__).resolve().parent.parent.parent
    problems_path = repo_root / "examples" / "data" / "coding_problems.jsonl"
    problems = corpus.load_coding_problems(problems_path)
    assert len(problems) >= 15
    for problem in problems:
        assert problem.test_code.strip()
        assert problem.prompt.strip()
