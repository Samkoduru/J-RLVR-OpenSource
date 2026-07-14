"""Best-effort sandboxing for executing untrusted LLM-generated Python code
against unit tests, used by `rewards.r_verify`.

This is best-effort process isolation suitable for a trusted single-user
local/research setting -- it is NOT a multi-tenant-safe container sandbox.
Container/nsjail/gVisor hardening is a documented follow-up before running this
against less-trusted models or on shared infrastructure.
"""

from __future__ import annotations

import ast
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from j_rlvr.types import SandboxResult

DEFAULT_ALLOWED_IMPORTS = frozenset(
    {
        "math",
        "itertools",
        "re",
        "collections",
        "typing",
        "dataclasses",
        "functools",
        "string",
        "json",
        "heapq",
        "bisect",
    }
)

_DENIED_NAMES = frozenset(
    {
        "os",
        "sys",
        "subprocess",
        "socket",
        "shutil",
        "eval",
        "exec",
        "__import__",
        "open",
        "compile",
        "input",
        "exit",
        "quit",
    }
)

DEFAULT_TIMEOUT_S = 5.0
DEFAULT_MEMORY_LIMIT_MB = 256


def _decode(value: str | bytes | None) -> str:
    """`subprocess.TimeoutExpired.stdout/.stderr` are typed as `str | bytes |
    None` regardless of whether `text=True` was passed to `subprocess.run` --
    normalize to `str` for `SandboxResult`."""
    if value is None:
        return ""
    if isinstance(value, bytes):
        return value.decode(errors="replace")
    return value


def _check_ast(code: str, allowed_imports: frozenset[str]) -> str | None:
    """Return a rejection reason string, or None if `code` passes static checks.

    This is defense-in-depth, not the primary security boundary -- a determined
    adversary can bypass AST-level denylists (e.g. via string obfuscation). The
    subprocess resource limits and timeout in `run_python_sandboxed` are the
    primary control for the "flaky/expensive/hanging generated code" threat model
    this module targets.
    """
    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        return f"syntax error: {exc}"

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".")[0]
                if root not in allowed_imports:
                    return f"disallowed import: {alias.name}"
        elif isinstance(node, ast.ImportFrom):
            root = (node.module or "").split(".")[0]
            if root not in allowed_imports:
                return f"disallowed import: {node.module}"
        elif isinstance(node, ast.Name) and node.id in _DENIED_NAMES:
            return f"disallowed name: {node.id}"
        elif isinstance(node, ast.Attribute) and node.attr in _DENIED_NAMES:
            return f"disallowed attribute access: {node.attr}"
    return None


def _resource_limit_preexec(memory_limit_mb: int):
    """Return a preexec_fn setting RLIMIT_AS/RLIMIT_NPROC/RLIMIT_FSIZE on POSIX.

    Returns None on non-POSIX platforms (Windows falls back to the timeout + AST
    denylist only -- documented limitation).
    """
    try:
        import resource
    except ImportError:
        return None

    def limiter() -> None:
        # Each limit is applied independently and best-effort: some platforms
        # (notably macOS) reject RLIMIT_AS with "current limit exceeds maximum
        # limit" for reasons unrelated to the requested value, and a single
        # failing setrlimit call must not prevent the others (or the whole
        # subprocess launch) from proceeding -- see module docstring.
        mem_bytes = memory_limit_mb * 1024 * 1024
        for limit_kind, value in (
            (resource.RLIMIT_AS, (mem_bytes, mem_bytes)),
            (resource.RLIMIT_NPROC, (0, 0)),
            (resource.RLIMIT_FSIZE, (10 * 1024 * 1024, 10 * 1024 * 1024)),
        ):
            try:
                resource.setrlimit(limit_kind, value)
            except (ValueError, OSError):
                pass

    return limiter


def _sandbox_env() -> dict[str, str]:
    """Environment for the sandboxed pytest subprocess.

    Sets `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1` so the verifier's behavior/latency
    never depends on whatever third-party pytest plugins happen to be
    installed in the current environment via setuptools entry points (e.g.
    packages pulled in by optional extras like `observability`). Observed in
    practice: with some dependency sets installed, pytest's default plugin
    autoload picked up a plugin that attempted slow network I/O, occasionally
    taking 10+ seconds to exit and spuriously tripping `timeout_s` on
    otherwise-instant tests. This is defense-in-depth for reliability, not
    security -- see the module docstring for the actual security boundary.
    """
    return {**os.environ, "PYTEST_DISABLE_PLUGIN_AUTOLOAD": "1"}


def run_python_sandboxed(
    code: str,
    timeout_s: float = DEFAULT_TIMEOUT_S,
    memory_limit_mb: int = DEFAULT_MEMORY_LIMIT_MB,
    allowed_imports: frozenset[str] = DEFAULT_ALLOWED_IMPORTS,
) -> SandboxResult:
    """Run `code` (expected to contain both a candidate solution and its pytest
    test functions, concatenated) in an isolated subprocess via pytest, gated by
    a static AST denylist, a wall-clock timeout, and (on POSIX) resource limits.

    Best-effort single-user process isolation -- not a multi-tenant-safe sandbox.
    See module docstring.
    """
    reason = _check_ast(code, allowed_imports)
    if reason is not None:
        return SandboxResult(
            ok=False, passed=False, stdout="", stderr="", exit_code=None, reason=reason
        )

    tmp_dir = tempfile.mkdtemp(prefix="j_rlvr_sandbox_")
    try:
        test_file = Path(tmp_dir) / "test_generated.py"
        test_file.write_text(code, encoding="utf-8")

        cmd = [
            sys.executable,
            "-I",  # isolated mode: ignore env vars and user site-packages
            "-m",
            "pytest",
            str(test_file),
            "-q",
            "--no-header",
            "-p",
            "no:cacheprovider",
        ]
        try:
            proc = subprocess.run(
                cmd,
                cwd=tmp_dir,
                capture_output=True,
                text=True,
                timeout=timeout_s,
                preexec_fn=_resource_limit_preexec(memory_limit_mb),
                env=_sandbox_env(),
            )
        except subprocess.TimeoutExpired as exc:
            return SandboxResult(
                ok=True,
                passed=False,
                stdout=_decode(exc.stdout),
                stderr=_decode(exc.stderr),
                exit_code=None,
                reason="timeout",
            )
        except Exception as exc:  # noqa: BLE001 -- surface any launch failure as a crash, not a hang
            return SandboxResult(
                ok=False,
                passed=None,
                stdout="",
                stderr=str(exc),
                exit_code=None,
                reason="sandbox_error",
            )

        return SandboxResult(
            ok=True,
            passed=(proc.returncode == 0),
            stdout=proc.stdout,
            stderr=proc.stderr,
            exit_code=proc.returncode,
            reason=None if proc.returncode == 0 else "tests_failed",
        )
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)
