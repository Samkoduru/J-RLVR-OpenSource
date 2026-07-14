"""Shared pytest fixtures.

Ensures the repo root is importable (so `examples.omnigent.*` resolves even
without an editable install) and provides a tiny, CPU-only, randomly-initialized
Qwen2 model + fake tokenizer/lens fixture set so the real hook-registration
code path in `monitor.py` (`model.model.layers[i]`) is exercised with zero
GPU/downloads.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


@pytest.fixture
def tiny_model_and_tokenizer():
    from j_rlvr.testing import FakeTokenizer
    from j_rlvr.utils.hf import make_tiny_causal_lm

    model, config = make_tiny_causal_lm(seed=0)
    tokenizer = FakeTokenizer(vocab_size=config.vocab_size)
    return model, tokenizer


@pytest.fixture
def fake_lens(tiny_model_and_tokenizer):
    from j_rlvr.testing import FakeLens

    model, _tokenizer = tiny_model_and_tokenizer
    return FakeLens(num_layers=model.config.num_hidden_layers)
