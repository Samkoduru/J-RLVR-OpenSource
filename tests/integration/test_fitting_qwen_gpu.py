"""Real end-to-end fitting test against Qwen2.5-1.5B-Instruct.

Requires a real GPU, the `jlens` package (git-installed), and downloads the
model weights. Skipped by default -- run explicitly via:

    RUN_GPU_TESTS=1 pytest -m gpu tests/integration/test_fitting_qwen_gpu.py
"""

from __future__ import annotations

import os

import pytest

pytestmark = pytest.mark.gpu

REQUIRED = os.environ.get("RUN_GPU_TESTS") == "1"


@pytest.mark.skipif(not REQUIRED, reason="set RUN_GPU_TESTS=1 to run real-GPU integration tests")
def test_fit_and_load_lens_on_real_model(tmp_path):
    import torch

    assert torch.cuda.is_available(), "RUN_GPU_TESTS=1 requires a real CUDA GPU"

    from j_rlvr import corpus, fitting

    model_name = "Qwen/Qwen2.5-1.5B-Instruct"
    checkpoint_path = tmp_path / "lens.pt"

    handle = fitting.fit_jacobian_lens(
        model_name=model_name,
        prompts=corpus.synthetic_fallback_prompts(n=100, seed=0),
        checkpoint_path=checkpoint_path,
    )
    assert checkpoint_path.exists()
    assert handle.meta["num_prompts"] == 100

    reloaded = fitting.load_lens(checkpoint_path, expected_model_name=model_name)
    assert reloaded is not None
