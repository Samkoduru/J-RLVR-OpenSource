from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent / "scripts"))

from evaluate_calibration import (  # noqa: E402
    _aggregate_samples,
    _false_positive_rate,
    _grid_values,
    _jagged_score,
    _pick_best,
)


def _record(r_verify, r_workspace, r_penalty, signal_a=False, signal_b=False):
    return {
        "r_verify": r_verify,
        "r_workspace": r_workspace,
        "r_penalty": r_penalty,
        "signal_a": signal_a,
        "signal_b": signal_b,
    }


def test_jagged_score_peaks_at_half_pass_rate():
    assert _jagged_score(0.5, 0.0) > _jagged_score(0.0, 0.0)
    assert _jagged_score(0.5, 0.0) > _jagged_score(1.0, 0.0)


def test_jagged_score_penalty_variance_adds():
    assert _jagged_score(1.0, 0.2) > _jagged_score(1.0, 0.0)


def test_aggregate_samples_empty():
    agg = _aggregate_samples([])
    assert agg["n"] == 0
    assert agg["pass_rate"] == 0.0


def test_aggregate_samples_basic():
    records = [
        _record(1.0, 1.0, 0.0),
        _record(1.0, 0.5, -0.5, signal_a=True),
        _record(0.0, 0.0, -0.5, signal_b=True),
        _record(0.0, 0.0, 0.0),
    ]
    agg = _aggregate_samples(records)
    assert agg["n"] == 4
    assert agg["pass_rate"] == 0.5
    assert agg["signal_a_rate"] == 0.25
    assert agg["signal_b_rate"] == 0.25
    # r_penalty among the two passing samples: [0.0, -0.5]
    assert agg["r_penalty_std_among_passes"] > 0.0


def test_grid_values_spans_around_center():
    values = _grid_values(1.0, 5, spread=0.3)
    assert len(values) == 5
    assert values[0] == 0.7
    assert values[-1] == 1.3
    assert values == sorted(values)


def test_grid_values_single_point():
    assert _grid_values(0.5, 1) == [0.5]


def test_false_positive_rate():
    assert _false_positive_rate([]) == 0.0
    assert _false_positive_rate([True, True, False, False]) == 0.5
    assert _false_positive_rate([False, False]) == 0.0


def test_pick_best_minimizes_score():
    candidates = [(0.5, 0.8), (1.0, 0.2), (1.5, 0.6)]
    assert _pick_best(candidates, original_default=1.0) == 1.0


def test_pick_best_breaks_ties_toward_default():
    candidates = [(0.5, 0.1), (1.0, 0.1), (1.5, 0.9)]
    assert _pick_best(candidates, original_default=1.0) == 1.0
