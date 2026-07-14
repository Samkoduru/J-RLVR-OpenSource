from __future__ import annotations

from j_rlvr.rewards import (
    _signal_a_constant_top1,
    _signal_b_perplexity_cliff,
    detect_anchor_adapter_shortcut,
)
from j_rlvr.types import LayerConceptDistribution


def _readout(token: str, prob: float) -> LayerConceptDistribution:
    return LayerConceptDistribution(
        layer=5, position=0, top_tokens=[(token, prob)], entropy=0.1, top1_prob=prob
    )


def test_signal_a_flags_when_top1_constant_across_batch():
    readouts = [_readout("x", 0.95) for _ in range(8)] + [_readout("y", 0.95)]
    flags = _signal_a_constant_top1(
        readouts, constant_top1_threshold=0.9, constant_across_prompts_threshold=0.8
    )
    assert all(flags)  # 8/9 ~ 0.89 >= 0.8 threshold


def test_signal_a_does_not_flag_diverse_batch():
    readouts = [_readout(f"tok{i}", 0.95) for i in range(10)]
    flags = _signal_a_constant_top1(
        readouts, constant_top1_threshold=0.9, constant_across_prompts_threshold=0.8
    )
    assert not any(flags)


def test_signal_a_ignores_low_confidence_readouts():
    readouts = [_readout("x", 0.5) for _ in range(10)]  # below constant_top1_threshold
    flags = _signal_a_constant_top1(
        readouts, constant_top1_threshold=0.9, constant_across_prompts_threshold=0.8
    )
    assert not any(flags)


def test_signal_a_empty_batch_returns_empty():
    assert _signal_a_constant_top1([], 0.9, 0.8) == []


def test_signal_b_flags_cliff_with_no_concepts():
    nlls = [5.0, 5.0, 0.1, 0.1]  # sharp drop
    assert _signal_b_perplexity_cliff(nlls, concepts_found_fraction=0.0, cliff_ratio_threshold=3.0)


def test_signal_b_does_not_flag_when_concepts_found():
    nlls = [5.0, 5.0, 0.1, 0.1]
    assert not _signal_b_perplexity_cliff(
        nlls, concepts_found_fraction=1.0, cliff_ratio_threshold=3.0
    )


def test_signal_b_does_not_flag_flat_perplexity():
    nlls = [2.0, 2.0, 2.0, 2.0]
    assert not _signal_b_perplexity_cliff(
        nlls, concepts_found_fraction=0.0, cliff_ratio_threshold=3.0
    )


def test_signal_b_too_short_never_flags():
    assert not _signal_b_perplexity_cliff([5.0, 0.1], concepts_found_fraction=0.0)


def test_detect_anchor_adapter_shortcut():
    assert detect_anchor_adapter_shortcut({"signal_a": True, "signal_b": False})
    assert detect_anchor_adapter_shortcut({"signal_a": False, "signal_b": True})
    assert not detect_anchor_adapter_shortcut({"signal_a": False, "signal_b": False})
    assert not detect_anchor_adapter_shortcut({})
