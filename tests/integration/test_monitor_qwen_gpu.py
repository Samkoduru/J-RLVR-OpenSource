"""Real end-to-end monitor test against Qwen2.5-1.5B-Instruct with a real fitted
lens.

Requires a real GPU, the `jlens` package (git-installed), and downloads the
model weights. Skipped by default -- run explicitly via:

    RUN_GPU_TESTS=1 pytest -m gpu tests/integration/test_monitor_qwen_gpu.py
"""

from __future__ import annotations

import os

import pytest

pytestmark = pytest.mark.gpu

REQUIRED = os.environ.get("RUN_GPU_TESTS") == "1"


@pytest.mark.skipif(not REQUIRED, reason="set RUN_GPU_TESTS=1 to run real-GPU integration tests")
def test_analyze_sequence_on_real_model(tmp_path):
    import torch

    assert torch.cuda.is_available(), "RUN_GPU_TESTS=1 requires a real CUDA GPU"

    from j_rlvr import corpus, fitting
    from j_rlvr.monitor import ActiveWorkspaceMonitor, compute_workspace_band
    from j_rlvr.utils.hf import load_causal_lm

    model_name = "Qwen/Qwen2.5-1.5B-Instruct"
    model, tokenizer = load_causal_lm(model_name, device="cuda")

    checkpoint_path = tmp_path / "lens.pt"
    handle = fitting.fit_jacobian_lens(
        model_name=model_name,
        prompts=corpus.synthetic_fallback_prompts(n=100, seed=0),
        checkpoint_path=checkpoint_path,
        device="cuda",
    )

    monitor = ActiveWorkspaceMonitor(
        model, handle.lens, tokenizer, layers=compute_workspace_band(model.config.num_hidden_layers)
    )
    with monitor:
        analysis = monitor.analyze_sequence(
            "Write a Python function that computes the sum of a list.",
            "\n```python\ndef total(nums):\n    return sum(nums)\n```",
        )
    assert set(analysis.keys()) == set(monitor.layers)
    assert all(len(dists) > 0 for dists in analysis.values())
