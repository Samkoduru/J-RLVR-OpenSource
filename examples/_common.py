"""Shared model/lens loading helpers for the example scripts (`coding_demo.py`,
`scripts/evaluate_calibration.py`). Explicit-kwarg functions (not
`argparse.Namespace`-taking) so both scripts can share this logic without
depending on each other's CLI shape.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any


def load_model_and_tokenizer(
    dry_run: bool,
    model_name: str,
    seed: int = 0,
    device: str = "cuda",
) -> tuple[Any, Any]:
    """Loads a real HF causal LM + tokenizer, or (under `dry_run`) a tiny
    random-init model + `FakeTokenizer` for GPU-free smoke testing.
    """
    if dry_run:
        from j_rlvr.testing import FakeTokenizer
        from j_rlvr.utils.hf import make_tiny_causal_lm

        model, config = make_tiny_causal_lm(seed=seed)
        tokenizer = FakeTokenizer(vocab_size=config.vocab_size)
        return model, tokenizer

    from j_rlvr.utils.hf import load_causal_lm

    return load_causal_lm(model_name, device=device)


def get_or_fit_lens(
    dry_run: bool,
    model: Any,
    tokenizer: Any,
    lens_path: str,
    model_name: str,
    device: str = "cuda",
) -> Any:
    """Loads a fitted lens from `lens_path` if present, fits a fresh one
    otherwise, or (under `dry_run`) returns a deterministic `FakeLens`.
    """
    if dry_run:
        from j_rlvr.testing import FakeLens

        return FakeLens(model.config.num_hidden_layers)

    from j_rlvr import fitting

    lens_path_obj = Path(lens_path)
    if lens_path_obj.exists() and Path(str(lens_path_obj) + ".meta.json").exists():
        return fitting.load_lens(lens_path_obj, expected_model_name=model_name)

    print(f"No fitted lens found at {lens_path_obj}; fitting a fresh one (may take a while)...")
    handle = fitting.fit_jacobian_lens(
        model_name=model_name,
        checkpoint_path=lens_path_obj,
        device=device,
    )
    return handle.lens
