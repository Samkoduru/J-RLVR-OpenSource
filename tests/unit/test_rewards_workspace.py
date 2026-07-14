from __future__ import annotations

from j_rlvr.rewards import _score_from_analysis
from j_rlvr.types import LayerConceptDistribution


def _dist(layer: int, position: int, tokens: list[str]) -> LayerConceptDistribution:
    return LayerConceptDistribution(
        layer=layer,
        position=position,
        top_tokens=[(tok, 1.0 / (i + 1)) for i, tok in enumerate(tokens)],
        entropy=1.0,
        top1_prob=0.5,
    )


def test_score_from_analysis_all_concepts_found():
    analysis = {
        10: [_dist(10, 0, ["for", "loop", "range"])],
        11: [_dist(11, 1, ["variable", "=", "assign"])],
    }
    score = _score_from_analysis(analysis, ["loop", "variable"])
    assert score == 1.0


def test_score_from_analysis_partial_match():
    analysis = {10: [_dist(10, 0, ["for", "loop"])]}
    score = _score_from_analysis(analysis, ["loop", "variable"])
    assert score == 0.5


def test_score_from_analysis_no_match():
    analysis = {10: [_dist(10, 0, ["banana", "apple"])]}
    score = _score_from_analysis(analysis, ["loop"])
    assert score == 0.0


def test_score_from_analysis_no_expected_concepts_returns_zero():
    analysis = {10: [_dist(10, 0, ["for", "loop"])]}
    assert _score_from_analysis(analysis, []) == 0.0


def test_score_from_analysis_unknown_concept_falls_back_to_literal_keyword():
    analysis = {10: [_dist(10, 0, ["widget"])]}
    # "widget" isn't in CONCEPT_KEYWORDS, so it's used literally as its own keyword.
    assert _score_from_analysis(analysis, ["widget"]) == 1.0
