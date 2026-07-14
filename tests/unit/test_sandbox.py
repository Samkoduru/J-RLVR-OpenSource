from __future__ import annotations

from j_rlvr.sandbox import run_python_sandboxed

PASSING_CODE = """
def add(a, b):
    return a + b

def test_add():
    assert add(2, 3) == 5
"""

FAILING_CODE = """
def add(a, b):
    return a - b

def test_add():
    assert add(2, 3) == 5
"""

DISALLOWED_IMPORT_CODE = """
import os

def test_x():
    os.system("echo hi")
"""

INFINITE_LOOP_CODE = """
def test_hang():
    while True:
        pass
"""


def test_passing_code():
    result = run_python_sandboxed(PASSING_CODE)
    assert result.ok
    assert result.passed is True
    assert result.reason is None


def test_failing_code():
    result = run_python_sandboxed(FAILING_CODE)
    assert result.ok
    assert result.passed is False
    assert result.reason == "tests_failed"


def test_disallowed_import_rejected_statically():
    result = run_python_sandboxed(DISALLOWED_IMPORT_CODE)
    assert result.ok is False
    assert result.passed is False
    assert "disallowed import" in result.reason


def test_syntax_error_rejected_statically():
    result = run_python_sandboxed("def broken(:\n")
    assert result.ok is False
    assert "syntax error" in result.reason


def test_infinite_loop_times_out():
    result = run_python_sandboxed(INFINITE_LOOP_CODE, timeout_s=1.0)
    assert result.reason == "timeout"
    assert result.passed is False
