from __future__ import annotations

import json

from j_rlvr.rewards import make_r_penalty

SUMMARIZED_SCHEMA_KEYS = {
    "prompt_index",
    "anchor_layer",
    "top1_token",
    "top1_prob",
    "signal_a",
    "signal_b",
    "concepts_found_fraction",
    "penalty",
}


def _read_jsonl(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def test_summarized_trace_schema_unchanged(tmp_path, tiny_model_and_tokenizer, fake_lens):
    model, tokenizer = tiny_model_and_tokenizer
    trace_path = tmp_path / "summary.jsonl"

    r_penalty = make_r_penalty(
        model,
        tokenizer,
        fake_lens,
        monitor_layers=[1, 2],
        trace_path=str(trace_path),
    )
    r_penalty(prompts=["write a function"], completions=[" that adds numbers"])

    records = _read_jsonl(trace_path)
    assert len(records) == 1
    # Byte-for-byte-key regression guard: detect_anchor_adapter_shortcut /
    # workspace_shortcut_guard must keep working against this exact key set.
    assert set(records[0].keys()) == SUMMARIZED_SCHEMA_KEYS


def test_full_trace_schema_extends_summarized(tmp_path, tiny_model_and_tokenizer, fake_lens):
    model, tokenizer = tiny_model_and_tokenizer
    summary_path = tmp_path / "summary.jsonl"
    full_path = tmp_path / "full.jsonl"

    r_penalty = make_r_penalty(
        model,
        tokenizer,
        fake_lens,
        monitor_layers=[1, 2],
        trace_path=str(summary_path),
        full_trace_path=str(full_path),
    )
    r_penalty(prompts=["write a function"], completions=[" that adds numbers"])

    full_records = _read_jsonl(full_path)
    assert len(full_records) == 1
    record = full_records[0]

    assert SUMMARIZED_SCHEMA_KEYS.issubset(record.keys())
    assert record["completion_index"] == 0
    assert "created_at_utc" in record
    assert set(record["layer_distributions"].keys()) == {"1", "2"}
    for layer_key in ("1", "2"):
        for position_entry in record["layer_distributions"][layer_key]:
            assert set(position_entry.keys()) == {"position", "top_tokens", "entropy", "top1_prob"}


def test_full_trace_path_optional_no_file_written(tmp_path, tiny_model_and_tokenizer, fake_lens):
    model, tokenizer = tiny_model_and_tokenizer
    full_path = tmp_path / "full.jsonl"

    r_penalty = make_r_penalty(model, tokenizer, fake_lens, monitor_layers=[1, 2])
    r_penalty(prompts=["write a function"], completions=[" that adds numbers"])

    assert not full_path.exists()
