from __future__ import annotations

from j_rlvr import provenance


def dummy_reward_a():
    return 1.0


def dummy_reward_b():
    return 2.0


def test_hash_source_deterministic():
    assert provenance.hash_source(dummy_reward_a) == provenance.hash_source(dummy_reward_a)


def test_hash_source_differs_for_different_bodies():
    assert provenance.hash_source(dummy_reward_a) != provenance.hash_source(dummy_reward_b)


def test_canonical_json_hash_is_key_order_independent():
    h1 = provenance.canonical_json_hash({"a": 1, "b": 2})
    h2 = provenance.canonical_json_hash({"b": 2, "a": 1})
    assert h1 == h2


def test_canonical_json_hash_differs_for_different_values():
    h1 = provenance.canonical_json_hash({"a": 1})
    h2 = provenance.canonical_json_hash({"a": 2})
    assert h1 != h2


def test_build_and_write_and_load_manifest_roundtrip(tmp_path):
    record = provenance.build_manifest(
        run_id="test-run-1",
        reward_funcs=[dummy_reward_a, dummy_reward_b],
        lens_fitting_config={"layers": [1, 2, 3]},
        jlens_version="0.1.0",
        extra={"base_model": "Qwen/Qwen2.5-1.5B-Instruct"},
    )
    output_path = provenance.write_manifest(record, tmp_path / "manifest.json")
    assert output_path.exists()

    loaded = provenance.load_manifest(output_path)
    assert loaded.run_id == "test-run-1"
    assert loaded.reward_function_hashes == record.reward_function_hashes
    assert loaded.lens_fitting_config == {"layers": [1, 2, 3]}
    assert loaded.extra["base_model"] == "Qwen/Qwen2.5-1.5B-Instruct"


def test_verify_reward_functions_unchanged_detects_edit():
    manifest = provenance.build_manifest(
        run_id="run", reward_funcs=[dummy_reward_a], lens_fitting_config={"x": 1}
    )

    def dummy_reward_a_edited():
        return 999.0  # different body

    dummy_reward_a_edited.__qualname__ = dummy_reward_a.__qualname__
    dummy_reward_a_edited.__name__ = dummy_reward_a.__name__

    changed = provenance.verify_reward_functions_unchanged(manifest, [dummy_reward_a_edited])
    assert changed == [dummy_reward_a.__qualname__]


def test_verify_reward_functions_unchanged_empty_when_identical():
    manifest = provenance.build_manifest(
        run_id="run", reward_funcs=[dummy_reward_a], lens_fitting_config={"x": 1}
    )
    changed = provenance.verify_reward_functions_unchanged(manifest, [dummy_reward_a])
    assert changed == []


def test_get_git_commit_never_raises(tmp_path):
    # tmp_path is not a git repo -- should return None, not raise.
    assert provenance.get_git_commit(tmp_path) is None
