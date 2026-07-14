"""Phase 2: Active Workspace Monitor.

Streams J-Space concept readouts from a model's "workspace band" (the middle
fraction of decoder layers) using the fitted Jacobian Lens from Phase 1.

Two APIs, deliberately kept separate:

- `analyze_sequence` (primary, used by rewards.py): one ordinary no-grad forward
  pass over an already-sampled `(prompt, completion)` pair. This is the only path
  used during reward computation / training, and it is safe regardless of how the
  completion was generated -- including Unsloth's vLLM `fast_inference` path,
  which does NOT go through ordinary PyTorch `nn.Module.forward()` calls and so
  cannot be observed by `register_forward_hook` during generation itself.

- `generate_with_monitor` / `ActiveWorkspaceMonitor.step` (secondary, demo-only):
  a manual, non-vLLM autoregressive decoding loop that calls the lens once per
  generated token for a live "concept stream" visualization. This is materially
  slower than ordinary generation and is intentionally NOT on the RL critical
  path -- see `examples/coding_demo.py --stream`.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

from j_rlvr.types import ConceptTraceStep, LayerConceptDistribution

logger = logging.getLogger(__name__)

DEFAULT_BAND_FRACTION = (0.35, 0.65)


def compute_workspace_band(
    num_layers: int,
    band_fraction: tuple[float, float] = DEFAULT_BAND_FRACTION,
) -> list[int]:
    """Compute the workspace-band layer indices from a model's *actual*
    `num_hidden_layers` (never hardcode a layer count -- different checkpoints of
    "the same" model family can have different depths).
    """
    lo = max(0, round(band_fraction[0] * num_layers))
    hi = min(num_layers, max(round(band_fraction[1] * num_layers), lo + 1))
    return list(range(lo, hi))


def append_trace_jsonl(path: str | Path, record: dict[str, Any]) -> None:
    """Append one JSON record as a line to `path`, creating parent dirs as needed.

    Used to publish J-Space summaries for out-of-process consumers (e.g. the
    Omnigent policy handler in `examples/omnigent/policies.py`) without requiring
    them to import torch/transformers/jlens.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(record) + "\n")


class ActiveWorkspaceMonitor:
    """Registers forward hooks on a model's workspace-band decoder layers and
    projects captured activations through a fitted Jacobian Lens.
    """

    def __init__(
        self,
        model: Any,
        lens: Any,
        tokenizer: Any,
        layers: list[int] | None = None,
        band_fraction: tuple[float, float] = DEFAULT_BAND_FRACTION,
        top_k: int = 5,
        device: Any = None,
    ) -> None:
        self.model = model
        self.lens = lens
        self.tokenizer = tokenizer
        self.top_k = top_k

        import torch

        self.device = device or next(model.parameters()).device
        num_layers = model.config.num_hidden_layers
        self.layers = (
            layers if layers is not None else compute_workspace_band(num_layers, band_fraction)
        )

        self._handles: list[Any] = []
        self._captured: dict[int, torch.Tensor] = {}
        self._jlens_model: Any = None
        self._trace_steps: list[ConceptTraceStep] = []

    # -- lifecycle -----------------------------------------------------------

    def attach(self) -> ActiveWorkspaceMonitor:
        self.detach()
        decoder_layers = self.model.model.layers  # Qwen2Model.layers (nn.ModuleList)
        for layer_idx in self.layers:
            module = decoder_layers[layer_idx]
            handle = module.register_forward_hook(self._make_hook(layer_idx))
            self._handles.append(handle)
        return self

    def detach(self) -> None:
        for handle in self._handles:
            handle.remove()
        self._handles = []

    def __enter__(self) -> ActiveWorkspaceMonitor:
        self.attach()
        return self

    def __exit__(self, *exc_info: Any) -> None:
        self.detach()

    def _make_hook(self, layer_idx: int):
        def hook(module: Any, inputs: Any, output: Any) -> None:
            hidden = output[0] if isinstance(output, tuple) else output
            self._captured[layer_idx] = hidden.detach()

        return hook

    # -- lens projection -------------------------------------------------------

    def _wrapped_model(self) -> Any:
        """Return the model wrapped via `jlens.from_hf`, as the real `jlens`
        package requires. Falls back to the raw model when `jlens` isn't
        importable -- used by tests / `--dry_run` demo mode with
        `testing.FakeLens`, which doesn't need (or want) a real jlens wrapper.
        """
        if self._jlens_model is None:
            try:
                import jlens

                self._jlens_model = jlens.from_hf(self.model, self.tokenizer)
            except ImportError:
                logger.debug("jlens not installed; passing the raw model to lens.apply().")
                self._jlens_model = self.model
        return self._jlens_model

    def _logits_to_distribution(
        self, layer_idx: int, position: int, logits_row: Any
    ) -> LayerConceptDistribution:
        import torch

        probs = torch.softmax(logits_row.float(), dim=-1)
        k = min(self.top_k, probs.shape[-1])
        topk = torch.topk(probs, k=k)
        top_tokens = [
            (self.tokenizer.decode([int(tid.item())]), float(p.item()))
            for tid, p in zip(topk.indices, topk.values, strict=True)
        ]
        entropy = float(-(probs * probs.clamp_min(1e-12).log()).sum().item())
        return LayerConceptDistribution(
            layer=layer_idx,
            position=position,
            top_tokens=top_tokens,
            entropy=entropy,
            top1_prob=float(topk.values[0].item()),
        )

    def _try_low_level_projection(
        self, positions: list[int]
    ) -> dict[int, list[LayerConceptDistribution]] | None:
        """Best-effort attempt to project hook-captured hidden states directly
        through a lower-level per-layer transform, if the installed `jlens`
        package exposes one -- avoids a second forward pass. Returns None
        (triggering the `lens.apply()` fallback) if no such API is found or it
        raises; this is deliberately conservative since jlens's low-level surface
        beyond `lens.apply(model, text, positions)` is not confirmed.
        """
        transform = getattr(self.lens, "transport", None) or getattr(self.lens, "project", None)
        if not callable(transform) or not self._captured:
            return None
        try:
            result: dict[int, list[LayerConceptDistribution]] = {}
            for layer_idx in self.layers:
                if layer_idx not in self._captured:
                    return None
                hidden = self._captured[layer_idx]
                logits = transform(layer_idx, hidden)
                result[layer_idx] = [
                    self._logits_to_distribution(layer_idx, pos, logits[0, pos])
                    for pos in positions
                ]
            return result
        except Exception:  # noqa: BLE001 -- speculative API, fall back on any failure
            logger.debug(
                "Low-level lens projection unavailable; falling back to lens.apply().",
                exc_info=True,
            )
            return None

    def _project_via_apply(
        self, text: str, positions: list[int]
    ) -> dict[int, list[LayerConceptDistribution]]:
        wrapped = self._wrapped_model()
        lens_logits, _model_logits, _extra = self.lens.apply(
            wrapped, text, positions=list(positions)
        )
        result: dict[int, list[LayerConceptDistribution]] = {}
        for layer_idx, logits in lens_logits.items():
            if layer_idx not in self.layers:
                continue
            logits_t = logits[0] if logits.dim() == 3 else logits
            dists = []
            for i, pos in enumerate(positions):
                row = logits_t[i] if logits_t.dim() == 2 else logits_t
                dists.append(self._logits_to_distribution(layer_idx, pos, row))
            result[layer_idx] = dists
        return result

    def _project_positions(
        self, text: str, positions: list[int]
    ) -> dict[int, list[LayerConceptDistribution]]:
        fast = self._try_low_level_projection(positions)
        if fast is not None:
            return fast
        return self._project_via_apply(text, positions)

    # -- primary API: reward-time batch analysis --------------------------------

    def analyze_sequence(
        self, prompt: str, completion: str
    ) -> dict[int, list[LayerConceptDistribution]]:
        """One no-grad forward pass over `prompt + completion`; returns, per
        tracked layer, the J-Space concept distribution at each completion-token
        position. This is the only monitor API used by `rewards.py`.
        """
        import torch

        full_text = prompt + completion
        prompt_ids = self.tokenizer(prompt, return_tensors="pt")["input_ids"][0]
        full_ids = self.tokenizer(full_text, return_tensors="pt")["input_ids"][0]
        prompt_len = len(prompt_ids)
        positions = list(range(prompt_len, len(full_ids)))
        if not positions:
            return {layer_idx: [] for layer_idx in self.layers}

        input_ids = full_ids.unsqueeze(0).to(self.device)
        self._captured.clear()
        with torch.no_grad():
            self.model(input_ids=input_ids, use_cache=False)

        return self._project_positions(full_text, positions)

    # -- secondary API: interactive/demo streaming -------------------------------

    def reset(self) -> None:
        self._trace_steps = []
        self._captured = {}

    def step(self, generated_ids: list[int], token_id: int) -> ConceptTraceStep:
        """Record one decoded token during `generate_with_monitor`. `generated_ids`
        must include `token_id` as its last element. Demo/visualization only --
        recomputes a full forward pass over the decoded prefix via `lens.apply`,
        which is far too slow to use during training rollouts.
        """
        text = self.tokenizer.decode(generated_ids, skip_special_tokens=False)
        position = len(generated_ids) - 1
        layer_traces = self._project_via_apply(text, [position])
        step = ConceptTraceStep(
            step_index=len(self._trace_steps),
            token_id=token_id,
            token_str=self.tokenizer.decode([token_id]),
            layer_traces={layer: dists[0] for layer, dists in layer_traces.items() if dists},
        )
        self._trace_steps.append(step)
        return step

    def read(self) -> list[ConceptTraceStep]:
        return list(self._trace_steps)


def generate_with_monitor(
    model: Any,
    tokenizer: Any,
    monitor: ActiveWorkspaceMonitor,
    prompt: str,
    max_new_tokens: int = 256,
    do_sample: bool = True,
    temperature: float = 0.7,
    top_p: float = 0.9,
) -> tuple[str, list[ConceptTraceStep]]:
    """Manual autoregressive decoding loop with live J-Space monitoring, for the
    demo's streaming visualization only (see module docstring). NOT used on the
    RL reward/training path, and NOT compatible with Unsloth's vLLM
    `fast_inference` generation path.
    """
    import torch

    monitor.reset()
    input_ids = tokenizer(prompt, return_tensors="pt")["input_ids"].to(monitor.device)
    generated = input_ids[0].tolist()

    with torch.no_grad():
        for _ in range(max_new_tokens):
            monitor._captured.clear()
            input_tensor = torch.tensor([generated], device=monitor.device)
            outputs = model(input_ids=input_tensor, use_cache=False)
            logits = outputs.logits[0, -1]

            if do_sample:
                probs = torch.softmax(logits / max(temperature, 1e-5), dim=-1)
                sorted_probs, sorted_idx = torch.sort(probs, descending=True)
                cumulative = torch.cumsum(sorted_probs, dim=-1)
                cutoff = (cumulative > top_p).nonzero()
                cutoff_idx = int(cutoff[0].item()) + 1 if len(cutoff) else len(sorted_probs)
                truncated_probs = sorted_probs[:cutoff_idx]
                truncated_probs = truncated_probs / truncated_probs.sum()
                next_token = int(sorted_idx[torch.multinomial(truncated_probs, 1)].item())
            else:
                next_token = int(torch.argmax(logits).item())

            generated.append(next_token)
            # Note: this recomputes a forward pass a second time (inside
            # monitor.step's lens.apply call) beyond the one above used for
            # next-token logits -- acceptable for a demo visualization only.
            monitor.step(generated, next_token)

            if tokenizer.eos_token_id is not None and next_token == tokenizer.eos_token_id:
                break

    completion_ids = generated[input_ids.shape[1] :]
    text = tokenizer.decode(completion_ids, skip_special_tokens=True)
    return text, monitor.read()
