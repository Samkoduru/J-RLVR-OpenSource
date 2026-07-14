from __future__ import annotations

from j_rlvr.monitor import ActiveWorkspaceMonitor, compute_workspace_band


def test_compute_workspace_band_middle_fraction():
    assert compute_workspace_band(28, band_fraction=(0.35, 0.65)) == list(range(10, 18))


def test_compute_workspace_band_never_empty_for_small_models():
    assert compute_workspace_band(2, band_fraction=(0.35, 0.65)) != []


def test_monitor_attach_registers_one_hook_per_layer(tiny_model_and_tokenizer, fake_lens):
    model, tokenizer = tiny_model_and_tokenizer
    monitor = ActiveWorkspaceMonitor(model, fake_lens, tokenizer)
    monitor.attach()
    try:
        assert len(monitor._handles) == len(monitor.layers)
    finally:
        monitor.detach()
    assert monitor._handles == []


def test_monitor_context_manager_detaches_on_exit(tiny_model_and_tokenizer, fake_lens):
    model, tokenizer = tiny_model_and_tokenizer
    monitor = ActiveWorkspaceMonitor(model, fake_lens, tokenizer)
    with monitor:
        assert len(monitor._handles) == len(monitor.layers)
    assert monitor._handles == []


def test_analyze_sequence_shape_and_ranges(tiny_model_and_tokenizer, fake_lens):
    model, tokenizer = tiny_model_and_tokenizer
    monitor = ActiveWorkspaceMonitor(model, fake_lens, tokenizer, top_k=3)

    with monitor:
        analysis = monitor.analyze_sequence("write a function that", " adds two numbers together")

    assert set(analysis.keys()) == set(monitor.layers)
    for layer_idx, dists in analysis.items():
        assert len(dists) > 0
        for dist in dists:
            assert dist.layer == layer_idx
            assert len(dist.top_tokens) == 3
            assert 0.0 <= dist.top1_prob <= 1.0
            assert dist.entropy >= 0.0


def test_analyze_sequence_empty_completion_returns_empty_lists(tiny_model_and_tokenizer, fake_lens):
    model, tokenizer = tiny_model_and_tokenizer
    monitor = ActiveWorkspaceMonitor(model, fake_lens, tokenizer)
    with monitor:
        analysis = monitor.analyze_sequence("a prompt with no completion", "")
    assert all(dists == [] for dists in analysis.values())
