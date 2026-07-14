"""Shared dataclasses used across the fitting, monitor, rewards, and sandbox modules."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class CodingProblem:
    """One hand-written coding problem used by the coding-domain demo/reward verifier."""

    id: str
    prompt: str
    test_code: str
    reference_solution: str | None = None
    expected_concepts: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class LayerConceptDistribution:
    """The J-Space readout at one (layer, sequence position) pair.

    ``top_tokens`` are the lens's top-k vocabulary tokens (decoded via the model's
    unembedding matrix, per the Jacobian Lens transport) at this position, most
    likely first.
    """

    layer: int
    position: int
    top_tokens: list[tuple[str, float]]
    entropy: float
    top1_prob: float


@dataclass(frozen=True)
class ConceptTraceStep:
    """One decoded token during a monitored generation, and what the J-Space held
    at each tracked layer at that step. Used by the interactive/streaming demo path
    (``monitor.generate_with_monitor``), not by reward computation."""

    step_index: int
    token_id: int
    token_str: str
    layer_traces: dict[int, LayerConceptDistribution]


@dataclass(frozen=True)
class SandboxResult:
    """Outcome of running untrusted generated code + tests in ``sandbox.py``."""

    ok: bool
    passed: bool | None
    stdout: str
    stderr: str
    exit_code: int | None
    reason: str | None = None


@dataclass(frozen=True)
class RewardBreakdown:
    """A single completion's composite J-GRPO reward, broken down by component,
    for logging/debugging (not itself passed to TRL -- reward_funcs return floats)."""

    r_verify: float | None
    r_workspace: float | None
    r_penalty: float | None
    total: float | None
    details: dict[str, Any] = field(default_factory=dict)
