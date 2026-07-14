"""Small HuggingFace Transformers load helpers shared by fitting.py and monitor.py.

Kept separate from Unsloth's `FastLanguageModel` loading path (used only for the
actual GRPO training loop): fitting and monitoring need a plain
`AutoModelForCausalLM` with a standard module tree so that `register_forward_hook`
and `jlens.from_hf` both work against stable module paths.
"""

from __future__ import annotations

from typing import Any


def load_tokenizer(model_name: str) -> Any:
    """Load just the tokenizer -- used when only a chat template / tokenization
    is needed (e.g. building a fitting corpus) without paying for a full model
    load.
    """
    import transformers

    return transformers.AutoTokenizer.from_pretrained(model_name)


def load_causal_lm(
    model_name: str,
    device: str = "cuda",
    dtype: Any = None,
) -> tuple[Any, Any]:
    """Load a plain HF causal LM + tokenizer for fitting/monitoring.

    Not used for GRPO training itself (that goes through Unsloth's
    `FastLanguageModel.from_pretrained`, which returns a different, faster
    inference-optimized model object). This helper is for Phase 1 (fitting) and
    Phase 2 (monitoring), which both need the plain HF module tree.
    """
    import torch
    import transformers

    if dtype is None:
        dtype = torch.bfloat16

    tokenizer = transformers.AutoTokenizer.from_pretrained(model_name)
    model = transformers.AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=dtype)
    model = model.to(device)  # type: ignore[arg-type]  # transformers' Auto* stubs are imprecise here
    model.eval()
    return model, tokenizer


def make_tiny_causal_lm(seed: int = 0) -> tuple[Any, Any]:
    """Build a tiny, randomly-initialized Qwen2 model + a matching tokenizer stand-in,
    for CPU-only tests and `--dry_run` demo mode. Zero network access, zero downloads.

    Uses the real `Qwen2ForCausalLM`/`Qwen2Config` classes (not a mock) so that the
    hook-registration code path in monitor.py (`model.model.layers[i]`) is exercised
    against the real module tree shape.
    """
    import torch
    from transformers import Qwen2Config, Qwen2ForCausalLM

    torch.manual_seed(seed)
    config = Qwen2Config(
        vocab_size=1000,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=512,
    )
    model = Qwen2ForCausalLM(config)
    model.eval()
    return model, config
