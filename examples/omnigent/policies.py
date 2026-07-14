"""Custom Omnigent policy handler reading a live signal from the J-RLVR Active
Workspace Monitor; can halt/block a tool call when the J-Space readout looks
like it's activating the Anchor-Adapter shortcut pattern.

No import-time dependency on `omnigent` being installed: the factory
function's shape matches Omnigent's `type: function` / `handler:` contract (a
factory that receives `factory_params` and returns a callable invoked per
tool-call decision), but this module never imports `omnigent`.

CAVEAT: Omnigent's exact policy-handler field names (`tool_name`/`tool_args`/
`session_id`/`agent_name`) and the `{"action": ..., "reason": ...}` return
shape are inferred from its public README/blog examples, not verified against
its actual source -- verify against the installed `omnigent` package before
treating this as more than illustrative (a quick `pip install omnigent` + read
of its policy-dispatch code should resolve this in minutes).
"""

from __future__ import annotations

import json
import logging
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any, Literal, Protocol

from j_rlvr.rewards import detect_anchor_adapter_shortcut

logger = logging.getLogger(__name__)

OnDetectAction = Literal["block", "ask", "log_only"]


class ToolCallContext(Protocol):
    """Structural shape assumed for the object Omnigent passes to a policy
    decision callable (documented, not imported -- j-rlvr has no import-time
    dependency on omnigent). Only these four attributes are accessed; anything
    else on the real object is treated as forward-compatible and ignored.
    """

    tool_name: str
    tool_args: Mapping[str, Any]
    session_id: str
    agent_name: str


def _read_latest_monitor_trace(monitor_trace_path: str | Path) -> dict[str, Any] | None:
    """Read the last JSON line of the monitor's JSONL trace file (written by
    `rewards.make_r_penalty`'s `trace_path` via `monitor.append_trace_jsonl`).
    Returns None if the file is missing/empty/unreadable -- never raises, so a
    missing trace degrades to `fail_open` behavior rather than crashing the
    agent.
    """
    path = Path(monitor_trace_path)
    if not path.exists():
        return None
    try:
        last_line = None
        with open(path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    last_line = line
        if last_line is None:
            return None
        return json.loads(last_line)
    except (OSError, json.JSONDecodeError):
        logger.warning("Could not read/parse monitor trace at %s", path, exc_info=True)
        return None


def workspace_shortcut_guard(
    factory_params: Mapping[str, Any] | None = None,
) -> Callable[[Any], dict[str, Any]]:
    """Omnigent policy-handler factory: `handler:
    examples.omnigent.policies.workspace_shortcut_guard`.

    factory_params:
        monitor_trace_path: str    -- path to the monitor's streaming JSONL trace
        shortcut_threshold: float  -- unused directly here (thresholding already
                                      happens in rewards.make_r_penalty); kept as
                                      a documented, forward-compatible knob
        on_detect: "block" | "ask" | "log_only" = "block"
        fail_open: bool = True     -- allow (True) or block (False) when the
                                      trace file is missing/unreadable

    Returns `decide(ctx) -> dict`, satisfying Omnigent's factory-then-invoke
    pattern: `handler(factory_params)(ctx)` at each tool-call decision point.
    """
    params = dict(factory_params or {})
    monitor_trace_path = params.get("monitor_trace_path", "./runs/latest/monitor_trace.jsonl")
    shortcut_threshold = float(params.get("shortcut_threshold", 0.8))
    on_detect: OnDetectAction = params.get("on_detect", "block")
    fail_open = bool(params.get("fail_open", True))

    def decide(ctx: Any) -> dict[str, Any]:
        trace = _read_latest_monitor_trace(monitor_trace_path)
        if trace is None:
            if fail_open:
                return {"action": "allow", "reason": None}
            return {
                "action": "block",
                "reason": "workspace_shortcut_guard: no monitor trace available",
            }

        if not detect_anchor_adapter_shortcut(trace):
            return {"action": "allow", "reason": None}

        reason = (
            f"J-Space readout for tool {getattr(ctx, 'tool_name', '?')!r} matches the "
            f"Anchor-Adapter shortcut signature (shortcut_threshold={shortcut_threshold})."
        )
        if on_detect == "log_only":
            logger.warning(reason)
            return {"action": "allow", "reason": reason}
        return {"action": on_detect, "reason": reason}

    return decide
