from __future__ import annotations

from pathlib import Path

from j_rlvr import corpus
from j_rlvr.sandbox import run_python_sandboxed

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
PROBLEMS_PATH = REPO_ROOT / "examples" / "data" / "biology_problems.jsonl"


def test_biology_problems_file_parses():
    problems = corpus.load_coding_problems(PROBLEMS_PATH)
    assert len(problems) >= 12
    for problem in problems:
        assert problem.prompt.strip()
        assert problem.test_code.strip()


def test_biology_reference_solutions_pass_their_own_tests():
    problems = corpus.load_coding_problems(PROBLEMS_PATH)
    for problem in problems:
        assert problem.reference_solution, f"{problem.id} missing reference_solution"
        combined = f"{problem.reference_solution}\n\n{problem.test_code}\n"
        result = run_python_sandboxed(combined)
        assert result.ok, f"{problem.id}: sandbox error: {result.reason}"
        assert result.passed, (
            f"{problem.id}: reference solution failed its own test_code:\n"
            f"{result.stdout}\n{result.stderr}"
        )
