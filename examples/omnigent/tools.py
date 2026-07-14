"""Self-contained demo tool callables for `examples/omnigent/agent.yaml`.

Deliberately independent of `examples/coding_demo.py`'s internal API, so this
Omnigent example is runnable standalone. Confined to a workspace directory and
not hardened for untrusted multi-tenant use -- see `j_rlvr/sandbox.py` for the
more careful isolation pattern used by the actual reward verifier.
"""

from __future__ import annotations

import json
import logging
import subprocess
import sys
from collections import deque
from pathlib import Path

logger = logging.getLogger(__name__)

WORKSPACE_ROOT = Path("./runs/omnigent_workspace").resolve()


def _resolve_in_workspace(path: str) -> Path:
    WORKSPACE_ROOT.mkdir(parents=True, exist_ok=True)
    resolved = (WORKSPACE_ROOT / path).resolve()
    if resolved != WORKSPACE_ROOT and WORKSPACE_ROOT not in resolved.parents:
        raise ValueError(f"Path {path!r} escapes the agent workspace root {WORKSPACE_ROOT}")
    return resolved


def run_tests(path: str) -> dict:
    """Run pytest against a file/directory within the agent's workspace."""
    target = _resolve_in_workspace(path)
    result = subprocess.run(
        [sys.executable, "-m", "pytest", str(target), "-q"],
        capture_output=True,
        text=True,
        timeout=30,
    )
    return {"passed": result.returncode == 0, "stdout": result.stdout, "stderr": result.stderr}


def read_file(path: str) -> str:
    return _resolve_in_workspace(path).read_text(encoding="utf-8")


def write_file(path: str, content: str) -> None:
    target = _resolve_in_workspace(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(content, encoding="utf-8")


def read_workspace_trace(
    trace_path: str = "./runs/latest/monitor_trace_full.jsonl",
    last_n: int = 5,
) -> list[dict]:
    """Reads the last `last_n` JSON records (oldest first, most-recent last)
    of the FULL per-layer/per-position J-Space trace written by
    `rewards.make_r_penalty(..., full_trace_path=...)`.

    Returns `[]` if the file is missing/empty (never raises -- mirrors
    `policies.py`'s fail-open philosophy, but surfaced here as a tool result
    the agent can reason about itself, rather than a silent policy
    allow/block). Skips and logs a warning for any malformed line rather than
    crashing the whole read.

    Deliberately NOT confined to `WORKSPACE_ROOT` (unlike `run_tests`/
    `read_file`/`write_file`) -- trace files live under `./runs/...`, outside
    the agent's sandboxed workspace, by the same convention already used by
    `policies.py`'s `monitor_trace_path`. See README.md's "Full J-Space trace
    access for the Omnigent agent" section for the tradeoffs this entails.
    """
    path = Path(trace_path)
    if not path.exists():
        return []

    records: deque[dict] = deque(maxlen=max(last_n, 0))
    try:
        with open(path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    records.append(json.loads(line))
                except json.JSONDecodeError:
                    logger.warning("Skipping malformed trace line in %s", path)
    except OSError:
        logger.warning("Could not read workspace trace at %s", path, exc_info=True)
        return []

    return list(records)
