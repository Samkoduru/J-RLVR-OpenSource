from __future__ import annotations

import json

from examples.omnigent.tools import read_workspace_trace


def _write_records(path, records):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a") as f:
        for record in records:
            f.write(json.dumps(record) + "\n")


def test_missing_file_returns_empty_list(tmp_path):
    assert read_workspace_trace(trace_path=str(tmp_path / "missing.jsonl")) == []


def test_returns_last_n_records_in_order(tmp_path):
    path = tmp_path / "trace.jsonl"
    _write_records(path, [{"i": i} for i in range(10)])
    result = read_workspace_trace(trace_path=str(path), last_n=3)
    assert [r["i"] for r in result] == [7, 8, 9]


def test_returns_all_records_if_fewer_than_last_n(tmp_path):
    path = tmp_path / "trace.jsonl"
    _write_records(path, [{"i": 0}, {"i": 1}])
    result = read_workspace_trace(trace_path=str(path), last_n=10)
    assert [r["i"] for r in result] == [0, 1]


def test_skips_malformed_lines(tmp_path, caplog):
    path = tmp_path / "trace.jsonl"
    path.write_text('{"i": 0}\nnot json\n{"i": 1}\n')
    result = read_workspace_trace(trace_path=str(path), last_n=10)
    assert [r["i"] for r in result] == [0, 1]
    assert "malformed" in caplog.text.lower()


def test_empty_file_returns_empty_list(tmp_path):
    path = tmp_path / "trace.jsonl"
    path.write_text("")
    assert read_workspace_trace(trace_path=str(path)) == []
