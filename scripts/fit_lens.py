#!/usr/bin/env python
"""CLI wrapper around `j_rlvr.fitting.fit_jacobian_lens` -- `jlens` itself has no
CLI, so this project supplies one.

Usage:
    python scripts/fit_lens.py \\
        --model_name Qwen/Qwen2.5-1.5B-Instruct \\
        --checkpoint_path artifacts/lens/qwen2p5_1p5b_coding.pt \\
        --n_prompts 1000
"""

from __future__ import annotations

import argparse
import logging
import sys

from j_rlvr.fitting import fit_jacobian_lens


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model_name", default="Qwen/Qwen2.5-1.5B-Instruct")
    parser.add_argument("--checkpoint_path", default="artifacts/lens/lens.pt")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--n_prompts", type=int, default=1000)
    parser.add_argument("--max_tokens", type=int, default=128)
    parser.add_argument(
        "--dataset_name",
        default="sahil2801/CodeAlpaca-20k",
        help="HF dataset to draw fitting prompts from; falls back to a synthetic "
        "offline corpus if unreachable.",
    )
    parser.add_argument("--shard_id", type=int, default=None)
    parser.add_argument("--num_shards", type=int, default=None)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("-v", "--verbose", action="store_true")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    logging.basicConfig(level=logging.INFO if args.verbose else logging.WARNING)

    from j_rlvr import corpus
    from j_rlvr.utils.hf import load_tokenizer

    tokenizer = load_tokenizer(args.model_name)
    prompts = corpus.load_coding_fitting_prompts(
        tokenizer,
        n_prompts=args.n_prompts,
        max_tokens=args.max_tokens,
        dataset_name=args.dataset_name,
        seed=args.seed,
    )

    handle = fit_jacobian_lens(
        model_name=args.model_name,
        prompts=prompts,
        checkpoint_path=args.checkpoint_path,
        device=args.device,
        shard_id=args.shard_id,
        num_shards=args.num_shards,
    )
    print(f"Fitted lens saved to {handle.checkpoint_path}")
    print(f"Metadata: {handle.meta}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
