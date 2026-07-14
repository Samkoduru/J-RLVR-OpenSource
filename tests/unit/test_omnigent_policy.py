from __future__ import annotations

import json
from types import SimpleNamespace

from examples.omnigent.policies import workspace_shortcut_guard


def _write_trace(path, record):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a") as f:
        f.write(json.dumps(record) + "\n")


def _ctx(tool_name="run_tests"):
    return SimpleNamespace(
        tool_name=tool_name, tool_args={}, session_id="s1", agent_name="j_rlvr_coding_agent"
    )


def test_missing_trace_fails_open_by_default(tmp_path):
    decide = workspace_shortcut_guard({"monitor_trace_path": str(tmp_path / "missing.jsonl")})
    result = decide(_ctx())
    assert result["action"] == "allow"


def test_missing_trace_blocks_when_fail_open_false(tmp_path):
    decide = workspace_shortcut_guard(
        {"monitor_trace_path": str(tmp_path / "missing.jsonl"), "fail_open": False}
    )
    result = decide(_ctx())
    assert result["action"] == "block"


def test_no_shortcut_detected_allows(tmp_path):
    trace_path = tmp_path / "trace.jsonl"
    _write_trace(trace_path, {"signal_a": False, "signal_b": False})
    decide = workspace_shortcut_guard({"monitor_trace_path": str(trace_path)})
    result = decide(_ctx())
    assert result["action"] == "allow"


def test_shortcut_detected_blocks_by_default(tmp_path):
    trace_path = tmp_path / "trace.jsonl"
    _write_trace(trace_path, {"signal_a": True, "signal_b": False})
    decide = workspace_shortcut_guard({"monitor_trace_path": str(trace_path)})
    result = decide(_ctx())
    assert result["action"] == "block"
    assert "Anchor-Adapter" in result["reason"]


def test_shortcut_detected_with_on_detect_ask(tmp_path):
    trace_path = tmp_path / "trace.jsonl"
    _write_trace(trace_path, {"signal_a": True, "signal_b": False})
    decide = workspace_shortcut_guard({"monitor_trace_path": str(trace_path), "on_detect": "ask"})
    result = decide(_ctx())
    assert result["action"] == "ask"


def test_shortcut_detected_with_on_detect_log_only_still_allows(tmp_path):
    trace_path = tmp_path / "trace.jsonl"
    _write_trace(trace_path, {"signal_a": False, "signal_b": True})
    decide = workspace_shortcut_guard(
        {"monitor_trace_path": str(trace_path), "on_detect": "log_only"}
    )
    result = decide(_ctx())
    assert result["action"] == "allow"
    assert result["reason"] is not None


def test_reads_latest_line_when_multiple_records_appended(tmp_path):
    trace_path = tmp_path / "trace.jsonl"
    _write_trace(trace_path, {"signal_a": True, "signal_b": False})
    _write_trace(trace_path, {"signal_a": False, "signal_b": False})  # most recent: no shortcut
    decide = workspace_shortcut_guard({"monitor_trace_path": str(trace_path)})
    result = decide(_ctx())
    assert result["action"] == "allow"
