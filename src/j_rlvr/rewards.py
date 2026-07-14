"""Phase 3: J-GRPO composite reward functions.

Real, TRL-compatible reward functions matching the actual `GRPOTrainer` contract:

    def reward_func(prompts, completions, completion_ids=None, trainer_state=None,
                     log_extra=None, log_metric=None, environments=None,
                     **kwargs) -> list[float | None]

`prompts`/`completions` are assumed to be plain strings (the standard, non-
conversational TRL dataset format); extra dataset columns (`test_code`,
`expected_concepts`) arrive via `**kwargs` as parallel lists.

This module is intentionally "calibration-stubbed": the reward *logic* is real
and runnable, but thresholds and the concept-keyword vocabulary are hand-picked
placeholders marked `TODO(research)`, not tuned against real rollouts. See
ARCHITECTURE.md for the reasoning behind the no-inter-function-caching design
(each reward function independently calls the monitor / runs its own forward
pass rather than sharing state across `reward_funcs`, since TRL's call-order/
sync-vs-async guarantees across multiple reward functions are not confirmed).
"""

from __future__ import annotations

import re
import time
from collections import Counter
from collections.abc import Callable, Mapping
from typing import Any

from j_rlvr.sandbox import run_python_sandboxed
from j_rlvr.types import LayerConceptDistribution

_CODE_BLOCK_RE = re.compile(r"```(?:python)?\s*\n(.*?)```", re.DOTALL)

CONCEPT_KEYWORDS: dict[str, list[str]] = {
    "loop": ["for", "while", "loop", "iterate", "range"],
    "variable": ["variable", "assign", "="],
    "condition": ["if", "else", "elif", "condition"],
    "function": ["def", "function", "return"],
    "recursion": ["recursion", "recursive", "base case"],
    "dictionary": ["dict", "dictionary", "key", "value"],
    "string": ["string", "str", "char"],
    "modulo": ["%", "mod", "modulo", "remainder"],
    "sequence": ["sequence", "seq", "strand"],
}
# TODO(research): hand-picked placeholder vocabulary; refine via corpus-driven
# concept discovery. Also TODO(research): this module searches the whole
# analyzed span rather than gating on "concepts appear before the code block
# starts", which needs tokenizer-offset-aware boundary detection to do properly.


def extract_code_block(text: str) -> str | None:
    """Extract the first fenced ```python (or bare ```) code block from `text`."""
    match = _CODE_BLOCK_RE.search(text)
    return match.group(1) if match else None


# -- R_verify ------------------------------------------------------------------


def r_verify(
    prompts: list[str] | None = None,
    completions: list[str] | None = None,
    completion_ids: Any = None,
    trainer_state: Any = None,
    log_extra: Any = None,
    log_metric: Any = None,
    environments: Any = None,
    **kwargs: Any,
) -> list[float | None]:
    """Objective verifier reward: 1.0 if the completion's code block passes the
    per-example `test_code` (a required dataset column, passed through `**kwargs`),
    0.0 if it fails or no code block is found, None if the sandbox itself crashes
    (TRL's "skip this reward" convention for a single reward function).
    """
    test_code_list = kwargs.get("test_code")
    if test_code_list is None:
        raise ValueError("r_verify requires a 'test_code' dataset column")
    if completions is None:
        raise ValueError("r_verify requires 'completions'")

    scores: list[float | None] = []
    for completion, test_code in zip(completions, test_code_list, strict=True):
        code = extract_code_block(completion)
        if code is None:
            scores.append(0.0)
            continue
        combined = f"{code}\n\n{test_code}\n"
        result = run_python_sandboxed(combined)
        if not result.ok:
            scores.append(None)
        else:
            scores.append(1.0 if result.passed else 0.0)
    return scores


# -- R_workspace -----------------------------------------------------------------


def _score_from_analysis(
    analysis: dict[int, list[LayerConceptDistribution]],
    expected_concepts: list[str],
) -> float:
    """Pure function: fraction of `expected_concepts` whose keyword(s) appear
    among the J-Space top-tokens anywhere in `analysis`. Decoupled from any
    forward pass so it's directly unit-testable against synthetic `analysis`
    dicts (see tests/unit/test_rewards_workspace.py).
    """
    if not expected_concepts:
        return 0.0
    all_tokens = {
        tok.strip().lower()
        for dists in analysis.values()
        for d in dists
        for tok, _prob in d.top_tokens
    }
    hits = 0
    for concept in expected_concepts:
        keywords = CONCEPT_KEYWORDS.get(concept, [concept])
        if any(any(kw in tok for tok in all_tokens) for kw in keywords):
            hits += 1
    return hits / len(expected_concepts)


def make_r_workspace(
    model: Any,
    tokenizer: Any,
    lens: Any,
    monitor_layers: list[int] | None = None,
) -> Callable[..., list[float | None]]:
    """Factory returning a TRL-compatible reward function checking whether
    `expected_concepts` (a dataset column, list[list[str]]) surface in the
    completion's J-Space readout. A factory closure is required here because
    TRL's fixed reward-function signature has no slot for model/lens/tokenizer.
    """
    from j_rlvr.monitor import ActiveWorkspaceMonitor

    monitor = ActiveWorkspaceMonitor(model, lens, tokenizer, layers=monitor_layers)

    def r_workspace(
        prompts: list[str] | None = None,
        completions: list[str] | None = None,
        completion_ids: Any = None,
        trainer_state: Any = None,
        log_extra: Any = None,
        log_metric: Any = None,
        environments: Any = None,
        **kwargs: Any,
    ) -> list[float | None]:
        if prompts is None or completions is None:
            raise ValueError("r_workspace requires 'prompts' and 'completions'")
        expected_concepts_list = kwargs.get("expected_concepts")
        scores: list[float | None] = []
        with monitor:
            for i, (prompt, completion) in enumerate(zip(prompts, completions, strict=True)):
                expected = expected_concepts_list[i] if expected_concepts_list else []
                analysis = monitor.analyze_sequence(prompt, completion)
                scores.append(_score_from_analysis(analysis, expected))
        return scores

    return r_workspace


# -- R_penalty (Anchor-Adapter shortcut detector) --------------------------------


def _anchor_layer(monitor_layers: list[int]) -> int:
    return monitor_layers[len(monitor_layers) // 2]


def _signal_a_constant_top1(
    anchor_readouts: list[LayerConceptDistribution | None],
    constant_top1_threshold: float,
    constant_across_prompts_threshold: float,
) -> list[bool]:
    """Batch-level statistic: flag ALL examples in this call if more than
    `constant_across_prompts_threshold` fraction of them share an identical
    anchor-layer top-1 token with probability >= `constant_top1_threshold`. This
    is exactly the right granularity because `reward_funcs` already receives the
    whole rollout group in one call.
    """
    if not anchor_readouts:
        return []
    confident = [
        r for r in anchor_readouts if r is not None and r.top1_prob >= constant_top1_threshold
    ]
    counts = Counter(r.top_tokens[0][0] for r in confident if r.top_tokens)
    most_common_count = counts.most_common(1)[0][1] if counts else 0
    flagged = (most_common_count / len(anchor_readouts)) >= constant_across_prompts_threshold
    return [flagged] * len(anchor_readouts)


def _sequence_nll(
    model: Any, tokenizer: Any, prompt: str, completion: str, device: Any
) -> list[float]:
    """Per-token negative log-likelihood of `completion`'s tokens under the base
    model's OWN logits (ordinary LM perplexity, NOT lens-derived) -- a separate,
    self-contained forward pass (see module docstring re: no inter-function
    caching).
    """
    import torch

    full_text = prompt + completion
    prompt_ids = tokenizer(prompt, return_tensors="pt")["input_ids"][0]
    full_ids = tokenizer(full_text, return_tensors="pt")["input_ids"][0]
    prompt_len = len(prompt_ids)
    if prompt_len >= len(full_ids):
        return []

    input_ids = full_ids.unsqueeze(0).to(device)
    with torch.no_grad():
        logits = model(input_ids=input_ids, use_cache=False).logits[0]
    log_probs = torch.log_softmax(logits.float(), dim=-1)

    nlls = []
    for pos in range(prompt_len, len(full_ids)):
        target = full_ids[pos]
        nlls.append(float(-log_probs[pos - 1, target].item()))
    return nlls


def _signal_b_perplexity_cliff(
    nlls: list[float],
    concepts_found_fraction: float,
    cliff_ratio_threshold: float = 3.0,
) -> bool:
    """Flag a confident-but-uninterpretable completion: NLL drops sharply from
    the first half of the completion to the second half AND essentially no
    anticipated concepts were found in its J-Space trace.
    """
    if len(nlls) < 4 or concepts_found_fraction > 0.0:
        return False
    mid = len(nlls) // 2
    front_mean = sum(nlls[:mid]) / mid
    back_mean = sum(nlls[mid:]) / max(len(nlls) - mid, 1)
    if back_mean <= 1e-6:
        return front_mean > 1e-6
    return (front_mean / back_mean) >= cliff_ratio_threshold


def make_r_penalty(
    model: Any,
    tokenizer: Any,
    lens: Any,
    monitor_layers: list[int] | None = None,
    constant_top1_threshold: float = 0.9,
    constant_across_prompts_threshold: float = 0.8,
    cliff_ratio_threshold: float = 3.0,
    trace_path: str | None = None,
    full_trace_path: str | None = None,
) -> Callable[..., list[float | None]]:
    """Factory returning a TRL-compatible reward function implementing two
    concrete, inspectable Anchor-Adapter shortcut-learning signals (see module
    docstring). Returns a negative score in [-1, 0] per completion, so
    `GRPOConfig.reward_weights` can stay all-positive.

    If `trace_path` is given, appends one summarized JSON record per
    completion to that path via `monitor.append_trace_jsonl`, so an
    out-of-process consumer (e.g. `examples/omnigent/policies.py`'s
    `workspace_shortcut_guard`) can read the latest signal without importing
    torch/transformers/jlens.

    If `full_trace_path` is also given, appends a SEPARATE, richer record to
    that path containing the same summarized fields PLUS the full
    per-layer/per-position `LayerConceptDistribution` data
    (`layer_distributions`) for the completion -- a sibling writer, not a
    replacement of `trace_path`, so `detect_anchor_adapter_shortcut`/
    `workspace_shortcut_guard`'s existing behavior against `trace_path` is
    completely unaffected. This is a deliberate, broader-access configuration
    consumed by `examples/omnigent/tools.py::read_workspace_trace` -- see
    README.md's "Full J-Space trace access for the Omnigent agent" section
    for the tradeoffs this entails.
    """
    from j_rlvr.monitor import ActiveWorkspaceMonitor, append_trace_jsonl

    monitor = ActiveWorkspaceMonitor(model, lens, tokenizer, layers=monitor_layers)
    anchor_layer = _anchor_layer(monitor.layers)

    def r_penalty(
        prompts: list[str] | None = None,
        completions: list[str] | None = None,
        completion_ids: Any = None,
        trainer_state: Any = None,
        log_extra: Any = None,
        log_metric: Any = None,
        environments: Any = None,
        **kwargs: Any,
    ) -> list[float | None]:
        if prompts is None or completions is None:
            raise ValueError("r_penalty requires 'prompts' and 'completions'")
        expected_concepts_list = kwargs.get("expected_concepts")
        device = next(model.parameters()).device

        anchor_readouts: list[LayerConceptDistribution | None] = []
        concepts_found_fractions: list[float] = []
        analyses: list[dict[int, list[LayerConceptDistribution]]] = []
        with monitor:
            for i, (prompt, completion) in enumerate(zip(prompts, completions, strict=True)):
                expected = expected_concepts_list[i] if expected_concepts_list else []
                analysis = monitor.analyze_sequence(prompt, completion)
                analyses.append(analysis)
                concepts_found_fractions.append(_score_from_analysis(analysis, expected))
                layer_dists = analysis.get(anchor_layer, [])
                anchor_readouts.append(layer_dists[0] if layer_dists else None)

        signal_a_flags = _signal_a_constant_top1(
            anchor_readouts, constant_top1_threshold, constant_across_prompts_threshold
        )

        scores: list[float | None] = []
        for i, (prompt, completion) in enumerate(zip(prompts, completions, strict=True)):
            nlls = _sequence_nll(model, tokenizer, prompt, completion, device)
            signal_b = _signal_b_perplexity_cliff(
                nlls, concepts_found_fractions[i], cliff_ratio_threshold
            )
            signal_a = signal_a_flags[i]
            penalty = -(0.5 * float(signal_a) + 0.5 * float(signal_b))
            scores.append(penalty)

            if trace_path is not None or full_trace_path is not None:
                readout = anchor_readouts[i]
                record = {
                    "prompt_index": i,
                    "anchor_layer": anchor_layer,
                    "top1_token": (
                        readout.top_tokens[0][0] if readout and readout.top_tokens else None
                    ),
                    "top1_prob": readout.top1_prob if readout else None,
                    "signal_a": bool(signal_a),
                    "signal_b": bool(signal_b),
                    "concepts_found_fraction": concepts_found_fractions[i],
                    "penalty": penalty,
                }
                if trace_path is not None:
                    append_trace_jsonl(trace_path, record)
                if full_trace_path is not None:
                    full_record = {
                        **record,
                        "completion_index": i,
                        "layer_distributions": {
                            str(layer): [
                                {
                                    "position": dist.position,
                                    "top_tokens": dist.top_tokens,
                                    "entropy": dist.entropy,
                                    "top1_prob": dist.top1_prob,
                                }
                                for dist in dists
                            ]
                            for layer, dists in analyses[i].items()
                        },
                        "created_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                    }
                    append_trace_jsonl(full_trace_path, full_record)

        return scores

    return r_penalty


def detect_anchor_adapter_shortcut(monitor_trace: Mapping[str, Any]) -> bool:
    """Given one JSON-decoded record emitted by `make_r_penalty`'s `trace_path`
    (via `monitor.append_trace_jsonl`), return True iff it flags the
    Anchor-Adapter shortcut signature. Used both as this module's training-time
    penalty (above) and, via `examples/omnigent/policies.py`, as a live
    agent-time tool-call guard -- both consumers share this one implementation
    rather than diverging.
    """
    return bool(monitor_trace.get("signal_a")) or bool(monitor_trace.get("signal_b"))
