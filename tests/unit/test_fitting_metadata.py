"""Tests for fitting.py's metadata/provenance logic -- deliberately does NOT
exercise fit_jacobian_lens itself (requires a real GPU + jlens + model
download; see tests/integration/test_fitting_qwen_gpu.py).
"""

from __future__ import annotations

import json

import pytest

from j_rlvr import fitting


def test_meta_path():
    assert str(fitting._meta_path("artifacts/lens/lens.pt")) == "artifacts/lens/lens.pt.meta.json"


def test_corpus_hash_deterministic_and_order_sensitive():
    h1 = fitting._corpus_hash(["a", "b", "c"])
    h2 = fitting._corpus_hash(["a", "b", "c"])
    h3 = fitting._corpus_hash(["c", "b", "a"])
    assert h1 == h2
    assert h1 != h3


def test_library_versions_reports_all_keys():
    versions = fitting._library_versions()
    assert set(versions.keys()) == {"torch", "transformers", "jlens"}


def test_load_lens_missing_meta_raises_file_not_found(tmp_path):
    checkpoint_path = tmp_path / "lens.pt"
    checkpoint_path.write_bytes(b"not a real lens")
    with pytest.raises(FileNotFoundError):
        fitting.load_lens(checkpoint_path, expected_model_name="Qwen/Qwen2.5-1.5B-Instruct")


def test_load_lens_model_mismatch_raises(tmp_path):
    checkpoint_path = tmp_path / "lens.pt"
    checkpoint_path.write_bytes(b"not a real lens")
    meta_path = tmp_path / "lens.pt.meta.json"
    meta_path.write_text(json.dumps({"model_name": "some/other-model", "num_prompts": 100}))

    with pytest.raises(fitting.LensModelMismatchError):
        fitting.load_lens(checkpoint_path, expected_model_name="Qwen/Qwen2.5-1.5B-Instruct")


def test_merge_shards_rejects_mismatched_models(tmp_path):
    for name, model_name in [("shard0", "model-a"), ("shard1", "model-b")]:
        checkpoint_path = tmp_path / f"{name}.pt"
        checkpoint_path.write_bytes(b"stub")
        meta_path = tmp_path / f"{name}.pt.meta.json"
        meta_path.write_text(json.dumps({"model_name": model_name, "num_prompts": 100}))

    with pytest.raises(fitting.LensModelMismatchError):
        fitting.merge_shards(
            [tmp_path / "shard0.pt", tmp_path / "shard1.pt"],
            tmp_path / "merged.pt",
        )
