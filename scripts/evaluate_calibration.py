#!/usr/bin/env python
"""Jagged-edges evaluation + optional threshold calibration sweep for J-RLVR's
reward stubs.

Runs multiple samples per problem across a few sampling temperatures, reports
which problems are most "jagged" (inconsistent pass/fail, or inconsistently
penalized despite passing), and optionally sweeps a few of
`rewards.make_r_penalty`'s thresholds against known-good completions (each
problem's `reference_solution`) to reduce false-positive Anchor-Adapter
penalty flags. This is a fixed nested-loop grid scan, not a general
optimizer -- see `--sweep`'s docstring below.

Usage:
    python scripts/evaluate_calibration.py --dry_run --num_problems 3 --num_samples_per_problem 3
    python scripts/evaluate_calibration.py --sweep
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import tempfile
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "examples"))

from _common import get_or_fit_lens, load_model_and_tokenizer  # noqa: E402

from j_rlvr import corpus, telemetry  # noqa: E402
from j_rlvr.monitor import compute_workspace_band  # noqa: E402
from j_rlvr.rewards import make_r_penalty, make_r_workspace, r_verify  # noqa: E402

DEFAULT_THRESHOLDS: dict[str, float] = {
    "constant_top1_threshold": 0.9,
    "constant_across_prompts_threshold": 0.8,
    "cliff_ratio_threshold": 3.0,
}


# -- pure helpers (unit-tested against synthetic data, no model/generation) -------


def _jagged_score(pass_rate: float, r_penalty_std_among_passes: float) -> float:
    """Peaks when a problem is maximally inconsistent (pass_rate near 0.5), or
    when otherwise-correct completions get inconsistently penalized."""
    return pass_rate * (1 - pass_rate) + r_penalty_std_among_passes


def _aggregate_samples(records: list[dict[str, Any]]) -> dict[str, Any]:
    """`records`: list of {"r_verify", "r_workspace", "r_penalty", "signal_a",
    "signal_b"} per-sample dicts. Returns pass rate, reward-component
    mean/std, signal rates, and the std of r_penalty among passing samples.
    """
    n = len(records)
    if n == 0:
        return {
            "n": 0,
            "pass_rate": 0.0,
            "r_workspace_mean": 0.0,
            "r_workspace_std": 0.0,
            "r_penalty_mean": 0.0,
            "r_penalty_std": 0.0,
            "signal_a_rate": 0.0,
            "signal_b_rate": 0.0,
            "r_penalty_std_among_passes": 0.0,
        }

    passes = [r for r in records if r["r_verify"] == 1.0]
    r_workspace_vals = [r["r_workspace"] for r in records]
    r_penalty_vals = [r["r_penalty"] for r in records]
    pass_penalty_vals = [r["r_penalty"] for r in passes]

    return {
        "n": n,
        "pass_rate": len(passes) / n,
        "r_workspace_mean": statistics.fmean(r_workspace_vals),
        "r_workspace_std": statistics.pstdev(r_workspace_vals) if n > 1 else 0.0,
        "r_penalty_mean": statistics.fmean(r_penalty_vals),
        "r_penalty_std": statistics.pstdev(r_penalty_vals) if n > 1 else 0.0,
        "signal_a_rate": sum(1 for r in records if r["signal_a"]) / n,
        "signal_b_rate": sum(1 for r in records if r["signal_b"]) / n,
        "r_penalty_std_among_passes": (
            statistics.pstdev(pass_penalty_vals) if len(pass_penalty_vals) > 1 else 0.0
        ),
    }


def _grid_values(center: float, grid_size: int, spread: float = 0.3) -> list[float]:
    """`grid_size` values spanning +/-`spread` fraction around `center`."""
    if grid_size <= 1:
        return [center]
    lo = center * (1 - spread)
    hi = center * (1 + spread)
    step = (hi - lo) / (grid_size - 1)
    return [lo + i * step for i in range(grid_size)]


def _false_positive_rate(flags: list[bool]) -> float:
    if not flags:
        return 0.0
    return sum(1 for f in flags if f) / len(flags)


def _pick_best(candidate_scores: list[tuple[float, float]], original_default: float) -> float:
    """`candidate_scores`: [(value, false_positive_rate), ...]. Returns the
    value minimizing false_positive_rate, ties broken toward whichever
    candidate is closest to `original_default` (avoids unconstrained drift).
    """
    best_score = min(score for _, score in candidate_scores)
    tied = [value for value, score in candidate_scores if score == best_score]
    return min(tied, key=lambda v: abs(v - original_default))


# -- orchestration (real generation/model calls) ----------------------------------


def _generate_once(
    model: Any, tokenizer: Any, device: Any, prompt: str, max_new_tokens: int, temperature: float
) -> str:
    import torch

    input_ids = tokenizer(prompt, return_tensors="pt")["input_ids"].to(device)
    with torch.no_grad():
        output_ids = model.generate(
            input_ids,
            max_new_tokens=max_new_tokens,
            do_sample=True,
            temperature=temperature,
            top_p=0.9,
        )
    return tokenizer.decode(output_ids[0][input_ids.shape[1] :], skip_special_tokens=True)


def _read_last_trace_line(trace_path: Path) -> dict[str, Any]:
    if not trace_path.exists():
        return {}
    lines = [line for line in trace_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    return json.loads(lines[-1]) if lines else {}


def _score_and_get_signals(
    r_workspace_fn: Any,
    r_penalty_fn: Any,
    prompt: str,
    completion: str,
    test_code: str,
    expected_concepts: list[str],
    trace_path: Path,
) -> dict[str, Any]:
    verify = r_verify(prompts=[prompt], completions=[completion], test_code=[test_code])[0]
    workspace = r_workspace_fn(
        prompts=[prompt], completions=[completion], expected_concepts=[expected_concepts]
    )[0]
    penalty = r_penalty_fn(
        prompts=[prompt], completions=[completion], expected_concepts=[expected_concepts]
    )[0]
    last_trace = _read_last_trace_line(trace_path)
    return {
        "r_verify": verify,
        "r_workspace": workspace,
        "r_penalty": penalty,
        "signal_a": bool(last_trace.get("signal_a", False)),
        "signal_b": bool(last_trace.get("signal_b", False)),
    }


def _evaluate_false_positive_rate(
    model: Any,
    tokenizer: Any,
    lens: Any,
    monitor_layers: list[int],
    labeled_completions: list[dict[str, Any]],
    thresholds: dict[str, float],
) -> float:
    """Fraction of `labeled_completions` (known-good) that `make_r_penalty`
    flags via a nonzero penalty (either signal_a or signal_b fired) -- a
    false positive, since these completions are assumed correct/non-shortcut.
    """
    if not labeled_completions:
        return 0.0
    r_penalty_fn = make_r_penalty(
        model, tokenizer, lens, monitor_layers=monitor_layers, **thresholds
    )
    flags = []
    for rec in labeled_completions:
        scores = r_penalty_fn(
            prompts=[rec["prompt"]],
            completions=[rec["completion"]],
            expected_concepts=[rec.get("expected_concepts", [])],
        )
        flags.append(scores[0] != 0.0)
    return _false_positive_rate(flags)


def _default_labeled_completions(problems: list[Any]) -> list[dict[str, Any]]:
    completions = []
    for problem in problems:
        if not problem.reference_solution:
            continue
        completions.append(
            {
                "problem_id": problem.id,
                "prompt": problem.prompt,
                "completion": f"```python\n{problem.reference_solution}\n```",
                "expected_concepts": problem.expected_concepts,
            }
        )
    return completions


def run_sweep(
    model: Any,
    tokenizer: Any,
    lens: Any,
    monitor_layers: list[int],
    problems: list[Any],
    args: argparse.Namespace,
) -> dict[str, Any]:
    """A fixed, explicit coordinate-ascent grid scan over `args.sweep_params`
    -- NOT a general optimizer. For each parameter in turn (holding the
    others at the current best), scans `args.sweep_grid_size` values +/-30%
    of the current default and keeps whichever minimizes the false-positive
    rate on known-good completions; repeats for `args.sweep_passes` passes.
    """
    sweep_params = [p.strip() for p in args.sweep_params.split(",") if p.strip()]
    current_best = dict(DEFAULT_THRESHOLDS)

    if args.labeled_good_completions_path:
        labeled_completions = [
            json.loads(line)
            for line in Path(args.labeled_good_completions_path).read_text().splitlines()
            if line.strip()
        ]
    else:
        labeled_completions = _default_labeled_completions(problems)

    fp_at_defaults = _evaluate_false_positive_rate(
        model, tokenizer, lens, monitor_layers, labeled_completions, DEFAULT_THRESHOLDS
    )

    for _pass_idx in range(args.sweep_passes):
        for param in sweep_params:
            candidates = _grid_values(current_best[param], args.sweep_grid_size)
            scored = []
            for value in candidates:
                trial = dict(current_best)
                trial[param] = value
                fp_rate = _evaluate_false_positive_rate(
                    model, tokenizer, lens, monitor_layers, labeled_completions, trial
                )
                scored.append((value, fp_rate))
            current_best[param] = _pick_best(scored, DEFAULT_THRESHOLDS[param])

    fp_at_recommended = _evaluate_false_positive_rate(
        model, tokenizer, lens, monitor_layers, labeled_completions, current_best
    )

    return {
        "defaults": DEFAULT_THRESHOLDS,
        "recommended": current_best,
        "false_positive_rate_at_defaults": fp_at_defaults,
        "false_positive_rate_at_recommended": fp_at_recommended,
        "num_labeled_completions": len(labeled_completions),
    }


def run_evaluation(args: argparse.Namespace) -> dict[str, Any]:
    model, tokenizer = load_model_and_tokenizer(
        dry_run=args.dry_run, model_name=args.model_name, seed=args.seed
    )
    lens = get_or_fit_lens(
        dry_run=args.dry_run,
        model=model,
        tokenizer=tokenizer,
        lens_path=args.lens_path,
        model_name=args.model_name,
    )
    device = next(model.parameters()).device
    monitor_layers = compute_workspace_band(model.config.num_hidden_layers)

    problems = corpus.load_coding_problems(Path(args.problems_path))[: args.num_problems]
    temperatures = [float(t) for t in args.temperatures.split(",") if t.strip()]

    trace_dir = Path(tempfile.mkdtemp(prefix="j_rlvr_calibration_"))
    trace_path = trace_dir / "calib_trace.jsonl"
    r_workspace_fn = make_r_workspace(model, tokenizer, lens, monitor_layers=monitor_layers)
    r_penalty_fn = make_r_penalty(
        model, tokenizer, lens, monitor_layers=monitor_layers, trace_path=str(trace_path)
    )

    aggregated: dict[str, Any] = {}
    for problem in problems:
        for temp in temperatures:
            records = []
            for sample_idx in range(args.num_samples_per_problem):
                completion = _generate_once(
                    model, tokenizer, device, problem.prompt, args.max_new_tokens, temp
                )
                span_name = f"calib::{problem.id}::T{temp}::s{sample_idx}"
                if args.trace:
                    with telemetry.traced_reward(
                        span_name, prompt=problem.prompt, completion=completion
                    ) as span:
                        record = _score_and_get_signals(
                            r_workspace_fn,
                            r_penalty_fn,
                            problem.prompt,
                            completion,
                            problem.test_code,
                            problem.expected_concepts,
                            trace_path,
                        )
                        verify_val = record["r_verify"] if record["r_verify"] is not None else -1.0
                        span.set_attribute("reward.r_verify", verify_val)
                        span.set_attribute("reward.r_workspace", record["r_workspace"])
                        span.set_attribute("reward.r_penalty", record["r_penalty"])
                else:
                    record = _score_and_get_signals(
                        r_workspace_fn,
                        r_penalty_fn,
                        problem.prompt,
                        completion,
                        problem.test_code,
                        problem.expected_concepts,
                        trace_path,
                    )
                records.append(record)

            agg = _aggregate_samples(records)
            agg["jagged_score"] = _jagged_score(agg["pass_rate"], agg["r_penalty_std_among_passes"])
            aggregated[f"{problem.id}::T{temp}"] = agg
            print(
                f"  {problem.id} @ T={temp}: pass_rate={agg['pass_rate']:.2f} "
                f"jagged_score={agg['jagged_score']:.3f}"
            )

    report: dict[str, Any] = {
        "problems": [p.id for p in problems],
        "temperatures": temperatures,
        "aggregated": aggregated,
    }

    if args.sweep:
        print("\nRunning threshold sweep...")
        report["sweep"] = run_sweep(model, tokenizer, lens, monitor_layers, problems, args)

    return report


def print_report(report: dict[str, Any]) -> None:
    print("\n=== Jagged-edges report (most inconsistent problems first) ===")
    rows = sorted(report["aggregated"].items(), key=lambda kv: kv[1]["jagged_score"], reverse=True)
    for key, agg in rows:
        print(
            f"{key}: pass_rate={agg['pass_rate']:.2f} jagged_score={agg['jagged_score']:.3f} "
            f"r_penalty_std={agg['r_penalty_std']:.3f} signal_a_rate={agg['signal_a_rate']:.2f} "
            f"signal_b_rate={agg['signal_b_rate']:.2f}"
        )

    if "sweep" in report:
        sweep = report["sweep"]
        print("\n=== Threshold sweep ===")
        print(f"defaults:    {sweep['defaults']}")
        print(f"recommended: {sweep['recommended']}")
        fp_default = sweep["false_positive_rate_at_defaults"]
        fp_recommended = sweep["false_positive_rate_at_recommended"]
        print(f"false-positive rate at defaults:    {fp_default:.3f}")
        print(f"false-positive rate at recommended: {fp_recommended:.3f}")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model_name", default="Qwen/Qwen2.5-1.5B-Instruct")
    parser.add_argument("--lens_path", default="artifacts/lens/qwen2p5_1p5b_coding.pt")
    parser.add_argument("--dry_run", action="store_true")
    default_problems_path = (
        Path(__file__).resolve().parent.parent / "examples" / "data" / "coding_problems.jsonl"
    )
    parser.add_argument("--problems_path", default=str(default_problems_path))
    parser.add_argument("--num_problems", type=int, default=5)
    parser.add_argument("--num_samples_per_problem", type=int, default=8)
    parser.add_argument("--temperatures", default="0.3,0.7,1.0")
    parser.add_argument("--max_new_tokens", type=int, default=128)
    parser.add_argument("--labeled_good_completions_path", default=None)
    parser.add_argument("--sweep", action="store_true")
    parser.add_argument(
        "--sweep_params",
        default="constant_top1_threshold,constant_across_prompts_threshold,cliff_ratio_threshold",
    )
    parser.add_argument("--sweep_grid_size", type=int, default=5)
    parser.add_argument("--sweep_passes", type=int, default=2)
    parser.add_argument("--output_path", default="runs/calibration/report.json")
    parser.add_argument("--trace", action="store_true")
    parser.add_argument(
        "--trace_endpoint",
        default=os.environ.get("J_RLVR_TRACE_ENDPOINT", "http://localhost:4317"),
        help="OTLP gRPC endpoint for Phoenix; also settable via the "
        "J_RLVR_TRACE_ENDPOINT env var (used by docker-compose.yml).",
    )
    parser.add_argument("--seed", type=int, default=0)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.trace:
        telemetry.init_tracing(project_name="j-rlvr-calibration", endpoint=args.trace_endpoint)

    report = run_evaluation(args)
    print_report(report)

    output_path = Path(args.output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nFull report written to {output_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
