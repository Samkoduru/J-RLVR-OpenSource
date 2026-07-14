#!/usr/bin/env python
"""End-to-end J-RLVR demo.

Loads a model (real Qwen2.5-1.5B-Instruct, or a tiny random-init model under
`--dry_run` for GPU-free smoke testing), fits or loads a Jacobian lens, attaches
the Active Workspace Monitor, generates candidate solutions for the hand-written
problems in `examples/data/{domain}_problems.jsonl`, scores each with the Phase 3
reward stubs (`r_verify` / `make_r_workspace` / `make_r_penalty`), and prints a
per-candidate + aggregate report.

Usage:
    python examples/coding_demo.py --dry_run                     # no GPU/downloads
    python examples/coding_demo.py                                # real model
    python examples/coding_demo.py --stream --num_problems 2      # live concept stream
    python examples/coding_demo.py --domain physics               # a different example domain
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from _common import get_or_fit_lens, load_model_and_tokenizer  # noqa: E402

from j_rlvr import corpus, telemetry  # noqa: E402
from j_rlvr.monitor import (  # noqa: E402
    ActiveWorkspaceMonitor,
    compute_workspace_band,
    generate_with_monitor,
)
from j_rlvr.rewards import make_r_penalty, make_r_workspace, r_verify  # noqa: E402

DOMAIN_DISPLAY_NAMES = {
    "coding": "coding (LeetCode-style algorithms)",
    "math": "math/logic",
    "physics": "physics (kinematics/mechanics)",
    "biology": "biology/genomics (bioinformatics algorithms)",
}


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model_name", default="Qwen/Qwen2.5-1.5B-Instruct")
    parser.add_argument("--lens_path", default="artifacts/lens/qwen2p5_1p5b_coding.pt")
    parser.add_argument(
        "--domain",
        choices=list(DOMAIN_DISPLAY_NAMES),
        default="coding",
        help="Which example problem domain/JSONL file to run against.",
    )
    parser.add_argument("--num_problems", type=int, default=5)
    parser.add_argument("--num_candidates_per_problem", type=int, default=1)
    parser.add_argument("--max_new_tokens", type=int, default=256)
    parser.add_argument(
        "--dry_run", action="store_true", help="Use a tiny random-init model, no GPU/downloads."
    )
    parser.add_argument(
        "--stream", action="store_true", help="Use the live concept-stream demo path (slow)."
    )
    parser.add_argument(
        "--train", action="store_true", help="Print (not run) the intended GRPOTrainer wiring."
    )
    parser.add_argument(
        "--export_neuronpedia_html",
        default=None,
        help="Directory to write one self-contained Neuronpedia-style HTML J-Space "
        "trace per scored candidate.",
    )
    parser.add_argument(
        "--trace",
        action="store_true",
        help="Trace each candidate's scoring via Arize Phoenix/OpenTelemetry "
        "(requires `phoenix serve` running separately; extra: observability).",
    )
    parser.add_argument(
        "--trace_endpoint",
        default=os.environ.get("J_RLVR_TRACE_ENDPOINT", "http://localhost:4317"),
        help="OTLP gRPC endpoint for Phoenix; also settable via the "
        "J_RLVR_TRACE_ENDPOINT env var (used by docker-compose.yml).",
    )
    parser.add_argument("--trace_project_name", default="j-rlvr-coding-demo")
    parser.add_argument("--seed", type=int, default=0)
    return parser.parse_args(argv)


def _generate(model, tokenizer, monitor, prompt: str, args: argparse.Namespace) -> str:
    if args.stream:
        completion, trace = generate_with_monitor(
            model, tokenizer, monitor, prompt, max_new_tokens=args.max_new_tokens
        )
        print(f"  [concept stream: {len(trace)} steps recorded]")
        for step in trace[:10]:
            top_layer = next(iter(step.layer_traces.values()), None)
            top_token = top_layer.top_tokens[0][0] if top_layer and top_layer.top_tokens else "?"
            print(
                f"    step {step.step_index}: generated={step.token_str!r} "
                f"J-Space-top1={top_token!r}"
            )
        return completion

    import torch

    input_ids = tokenizer(prompt, return_tensors="pt")["input_ids"].to(monitor.device)
    with torch.no_grad():
        output_ids = model.generate(
            input_ids,
            max_new_tokens=args.max_new_tokens,
            do_sample=True,
            temperature=0.7,
            top_p=0.9,
        )
    return tokenizer.decode(output_ids[0][input_ids.shape[1] :], skip_special_tokens=True)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)

    if args.trace:
        telemetry.init_tracing(project_name=args.trace_project_name, endpoint=args.trace_endpoint)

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

    monitor = ActiveWorkspaceMonitor(
        model, lens, tokenizer, layers=compute_workspace_band(model.config.num_hidden_layers)
    )
    r_workspace = make_r_workspace(model, tokenizer, lens, monitor_layers=monitor.layers)
    r_penalty = make_r_penalty(model, tokenizer, lens, monitor_layers=monitor.layers)

    problems = corpus.load_coding_problems(
        Path(__file__).parent / "data" / f"{args.domain}_problems.jsonl"
    )
    problems = problems[: args.num_problems]
    print(f"Domain: {DOMAIN_DISPLAY_NAMES[args.domain]}  ({len(problems)} problems)")

    aggregate = {"pass": 0, "total": 0, "r_workspace_sum": 0.0, "r_penalty_sum": 0.0}

    for problem in problems:
        print(f"\n=== {problem.id} ===")
        print(problem.prompt)
        for candidate_idx in range(args.num_candidates_per_problem):
            completion = _generate(model, tokenizer, monitor, problem.prompt, args)

            with telemetry.traced_reward(
                f"candidate::{problem.id}::{candidate_idx}",
                prompt=problem.prompt,
                completion=completion,
            ) as span:
                verify_scores = r_verify(
                    prompts=[problem.prompt],
                    completions=[completion],
                    test_code=[problem.test_code],
                )
                workspace_scores = r_workspace(
                    prompts=[problem.prompt],
                    completions=[completion],
                    expected_concepts=[problem.expected_concepts],
                )
                penalty_scores = r_penalty(
                    prompts=[problem.prompt],
                    completions=[completion],
                    expected_concepts=[problem.expected_concepts],
                )

                verify_score = verify_scores[0]
                workspace_score = workspace_scores[0]
                penalty_score = penalty_scores[0]

                span.set_attribute(
                    "reward.r_verify", verify_score if verify_score is not None else -1.0
                )
                span.set_attribute("reward.r_workspace", workspace_score)
                span.set_attribute("reward.r_penalty", penalty_score)

            print(
                f"  candidate {candidate_idx}: r_verify={verify_score} "
                f"r_workspace={workspace_score:.2f} r_penalty={penalty_score:.2f}"
            )

            aggregate["total"] += 1
            aggregate["pass"] += 1 if verify_score == 1.0 else 0
            aggregate["r_workspace_sum"] += workspace_score
            aggregate["r_penalty_sum"] += penalty_score

            if args.export_neuronpedia_html:
                # Re-runs analyze_sequence a further time for this (prompt, completion)
                # pair, beyond make_r_workspace's/make_r_penalty's own internal calls --
                # consistent with rewards.py's "no inter-function caching" design;
                # acceptable for a demo script, not on the training-critical path.
                from j_rlvr.neuronpedia_export import export_neuronpedia_style_html

                with monitor:
                    analysis = monitor.analyze_sequence(problem.prompt, completion)
                out_path = (
                    Path(args.export_neuronpedia_html) / f"{problem.id}_c{candidate_idx}.html"
                )
                export_neuronpedia_style_html(
                    analysis, out_path, title=f"{problem.id} candidate {candidate_idx}"
                )
                print(f"  [wrote J-Space trace: {out_path}]")

    total = max(aggregate["total"], 1)
    print("\n=== Aggregate ===")
    print(f"pass rate: {aggregate['pass']}/{aggregate['total']}")
    print(f"mean r_workspace: {aggregate['r_workspace_sum'] / total:.3f}")
    print(f"mean r_penalty: {aggregate['r_penalty_sum'] / total:.3f}")

    if args.train:
        _print_reference_grpo_wiring()

    return 0


def _print_reference_grpo_wiring() -> None:
    """Prints (does not run) the intended GRPOTrainer wiring. Actually running a
    full RL training job is out of scope for this deliverable tier -- see
    configs/grpo_qwen2.5-1.5b.yaml and README.md "Status"."""
    print(
        """
=== Reference J-GRPO wiring (not executed) ===

from unsloth import FastLanguageModel, vLLMSamplingParams
from trl import GRPOConfig, GRPOTrainer
from j_rlvr.rewards import r_verify, make_r_workspace, make_r_penalty

model, tokenizer = FastLanguageModel.from_pretrained(
    model_name="Qwen/Qwen2.5-1.5B-Instruct",
    max_seq_length=2048,
    load_in_4bit=True,
    fast_inference=True,
    max_lora_rank=32,
    gpu_memory_utilization=0.6,
)

training_args = GRPOConfig(
    vllm_sampling_params=vLLMSamplingParams(min_p=0.1, seed=3407),
    temperature=1.0,
    reward_weights=[1.0, 0.5, 1.0],
    multi_objective_aggregation="sum_then_normalize",
)

trainer = GRPOTrainer(
    model=model,
    args=training_args,
    reward_funcs=[
        r_verify,
        make_r_workspace(model, tokenizer, lens, monitor_layers=monitor_layers),
        make_r_penalty(model, tokenizer, lens, monitor_layers=monitor_layers,
                        trace_path="runs/latest/monitor_trace.jsonl"),
    ],
    train_dataset=coding_dataset,  # columns: prompt, test_code, expected_concepts
)
trainer.train()

# NOTE: reward-time analysis (analyze_sequence) runs an ordinary forward pass,
# separate from Unsloth's vLLM fast_inference generation path -- see
# monitor.py's module docstring for why hooks can't observe vLLM generation.
"""
    )


if __name__ == "__main__":
    sys.exit(main())
