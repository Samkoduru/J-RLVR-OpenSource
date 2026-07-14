"""Deterministic test/demo doubles for the heavy optional dependencies (a real
tokenizer, and Anthropic's `jlens.JacobianLens`).

Used by `tests/` (CPU-only unit tests, no GPU/downloads) and by
`examples/coding_demo.py --dry_run` (GPU-free smoke test of the full code path).
Not intended for any other use -- these are not accurate stand-ins for real
tokenization or the real Jacobian Lens math, only structurally-compatible
fakes with deterministic output.
"""

from __future__ import annotations

from typing import Any


class FakeTokenizer:
    """A minimal whitespace tokenizer with a stable word<->id mapping (built up
    as text is encoded), just enough to exercise `monitor.py`'s tokenization and
    decoding calls without a real (downloaded) tokenizer.
    """

    def __init__(self, vocab_size: int = 1000, eos_token_id: int = 0):
        self.vocab_size = vocab_size
        self.eos_token_id = eos_token_id
        self._word_to_id: dict[str, int] = {}
        self._id_to_word: dict[int, str] = {}

    def _encode_word(self, word: str) -> int:
        if word not in self._word_to_id:
            token_id = (abs(hash(word)) % (self.vocab_size - 1)) + 1
            self._word_to_id[word] = token_id
            self._id_to_word.setdefault(token_id, word)
        return self._word_to_id[word]

    def _encode(self, text: str) -> list[int]:
        words = text.split(" ")
        return [self._encode_word(w) for w in words if w != ""]

    def __call__(
        self,
        text: str,
        return_tensors: str | None = None,
        truncation: bool = False,
        max_length: int | None = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        ids = self._encode(text)
        if truncation and max_length is not None:
            ids = ids[:max_length]
        if return_tensors == "pt":
            import torch

            return {"input_ids": torch.tensor([ids], dtype=torch.long)}
        return {"input_ids": ids}

    def decode(self, ids: Any, skip_special_tokens: bool = True) -> str:
        if hasattr(ids, "tolist"):
            ids = ids.tolist()
        words = [self._id_to_word.get(int(i), f"<id{int(i)}>") for i in ids]
        return " ".join(words)

    def apply_chat_template(
        self,
        messages: list[dict[str, str]],
        tokenize: bool = False,
        add_generation_prompt: bool = True,
    ) -> str:
        return " ".join(m["content"] for m in messages)


class FakeLens:
    """Deterministic stand-in for `jlens.JacobianLens`.

    `monitor.py._wrapped_model()` falls back to passing the raw model directly
    to `.apply()` when the real `jlens` package isn't importable, which is
    exactly what this fake expects (it ignores the `model` argument's identity
    and only reads `model.config.vocab_size` off it).
    """

    def __init__(self, num_layers: int, vocab_size: int = 1000, seed: int = 0):
        self.num_layers = num_layers
        self.vocab_size = vocab_size
        self.seed = seed

    def apply(
        self, model: Any, text: str, positions: list[int]
    ) -> tuple[dict[int, Any], Any, dict]:
        import torch

        vocab_size = getattr(getattr(model, "config", None), "vocab_size", self.vocab_size)
        lens_logits: dict[int, Any] = {}
        for layer in range(self.num_layers):
            rows = []
            for pos in positions:
                seed = self.seed + layer * 1000 + (pos if pos >= 0 else 100000 - pos)
                generator = torch.Generator().manual_seed(seed)
                logits = torch.randn(vocab_size, generator=generator)
                peak_token = (layer * 31 + max(pos, 0) * 7) % vocab_size
                logits[peak_token] += 10.0  # deterministic, inspectable top-1
                rows.append(logits)
            lens_logits[layer] = torch.stack(rows, dim=0)  # (num_positions, vocab_size)
        return lens_logits, None, {}

    def save(self, path: str) -> None:
        raise NotImplementedError("FakeLens is a test/demo double; it is not persisted.")
