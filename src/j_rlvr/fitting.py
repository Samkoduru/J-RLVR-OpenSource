"""Phase 1: Jacobian Fitting Engine.

Wraps Anthropic's `jlens.fit` (see the `jlens` optional-dependency extra, installed
from a pinned git commit of github.com/anthropics/jacobian-lens) to fit a Jacobian
Lens on a causal LM (default: Qwen2.5-1.5B-Instruct) against a coding-domain prompt
corpus, and persists it alongside a `.meta.json` sidecar so a fitted lens can later
be validated against the model it's being applied to (see `load_lens`).
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import logging
import time
from pathlib import Path
from typing import Any

from j_rlvr import corpus
from j_rlvr.utils import hf as hf_utils

logger = logging.getLogger(__name__)


class LensModelMismatchError(RuntimeError):
    """Raised when a fitted lens's metadata doesn't match the model it's applied to."""


@dataclasses.dataclass
class JacobianLensHandle:
    """A fitted lens plus its provenance -- returned by `fit_jacobian_lens`/`merge_shards`."""

    lens: Any  # jlens.JacobianLens
    checkpoint_path: Path
    meta: dict[str, Any]


def _meta_path(checkpoint_path: str | Path) -> Path:
    return Path(str(checkpoint_path) + ".meta.json")


def _library_versions() -> dict[str, str]:
    versions = {}
    for name in ("torch", "transformers", "jlens"):
        try:
            module = __import__(name)
            versions[name] = getattr(module, "__version__", "unknown")
        except ImportError:
            versions[name] = "not installed"
    return versions


def _corpus_hash(items: list[str]) -> str:
    h = hashlib.sha256()
    for item in items:
        h.update(item.encode("utf-8"))
        h.update(b"\x00")
    return h.hexdigest()


def _load_fitted_lens(checkpoint_path: str | Path) -> Any:
    """Load a serialized `jlens.JacobianLens` from a local path.

    jlens's only *documented* loader is hub-oriented
    (`JacobianLens.from_pretrained(repo, filename=...)`); whether a bare local-path
    loader exists is unconfirmed (see ARCHITECTURE.md open questions). This tries,
    in order: a direct `from_pretrained(local_path)` call (works if the function
    treats a local directory/file transparently, as many HF-style loaders do), then
    an explicit `JacobianLens.load(path)` classmethod if present, then falls back to
    `torch.load` on the assumption the checkpoint is a pickled `JacobianLens`
    object (matching the doc's description of the `.pt` file as a "serialized
    JacobianLens object"). Whichever path succeeds first wins.
    """
    import jlens

    checkpoint_path = str(checkpoint_path)
    errors = []

    try:
        return jlens.JacobianLens.from_pretrained(checkpoint_path)
    except Exception as exc:  # noqa: BLE001 -- deliberately trying multiple loaders
        errors.append(f"from_pretrained({checkpoint_path!r}): {exc!r}")

    load_fn = getattr(jlens.JacobianLens, "load", None)
    if callable(load_fn):
        try:
            return load_fn(checkpoint_path)
        except Exception as exc:  # noqa: BLE001
            errors.append(f"JacobianLens.load({checkpoint_path!r}): {exc!r}")

    try:
        import torch

        obj = torch.load(checkpoint_path, weights_only=False)
        if isinstance(obj, jlens.JacobianLens):
            return obj
        errors.append(f"torch.load({checkpoint_path!r}) returned {type(obj)!r}, not JacobianLens")
    except Exception as exc:  # noqa: BLE001
        errors.append(f"torch.load({checkpoint_path!r}): {exc!r}")

    raise RuntimeError(
        f"Could not load a JacobianLens from {checkpoint_path!r} via any known API. "
        f"Attempts: {errors}. This likely means jlens's real loader signature differs "
        f"from what's assumed here -- check the installed jlens version's API."
    )


def fit_jacobian_lens(
    model_name: str = "Qwen/Qwen2.5-1.5B-Instruct",
    prompts: list[str] | None = None,
    checkpoint_path: str | Path = "artifacts/lens/lens.pt",
    device: str = "cuda",
    dtype: Any = None,
    shard_id: int | None = None,
    num_shards: int | None = None,
) -> JacobianLensHandle:
    """Fit a Jacobian Lens on `model_name` against `prompts` (or a default coding
    corpus, see `corpus.load_coding_fitting_prompts`) and save it to
    `checkpoint_path`, alongside a `.meta.json` sidecar recording model name,
    prompt count/hash, library versions, and fit time.

    If `shard_id`/`num_shards` are given, fits only on `prompts[shard_id::num_shards]`
    -- for parallelizing fitting across processes/machines, to be recombined later
    via `merge_shards`.
    """
    import jlens

    model, tokenizer = hf_utils.load_causal_lm(model_name, device=device, dtype=dtype)

    if prompts is None:
        prompts = corpus.load_coding_fitting_prompts(tokenizer)

    if num_shards is not None:
        if shard_id is None:
            raise ValueError("shard_id is required when num_shards is set")
        prompts = prompts[shard_id::num_shards]

    if len(prompts) < corpus.MIN_FITTING_PROMPTS:
        raise ValueError(
            f"Only {len(prompts)} prompts provided; at least "
            f"{corpus.MIN_FITTING_PROMPTS} are required to fit a usable lens."
        )
    if len(prompts) < corpus.RECOMMENDED_FITTING_PROMPTS:
        logger.warning(
            "Fitting on %d prompts; %d is recommended for best quality.",
            len(prompts),
            corpus.RECOMMENDED_FITTING_PROMPTS,
        )

    checkpoint_path = Path(checkpoint_path)
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)

    lens = jlens.fit(model, prompts=prompts, checkpoint_path=str(checkpoint_path))
    lens.save(str(checkpoint_path))

    meta = {
        "model_name": model_name,
        "num_prompts": len(prompts),
        "corpus_hash": _corpus_hash(prompts),
        "shard_id": shard_id,
        "num_shards": num_shards,
        "library_versions": _library_versions(),
        "fitted_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    _meta_path(checkpoint_path).write_text(json.dumps(meta, indent=2))

    return JacobianLensHandle(lens=lens, checkpoint_path=checkpoint_path, meta=meta)


def merge_shards(
    shard_checkpoint_paths: list[str | Path],
    output_path: str | Path,
) -> JacobianLensHandle:
    """Combine lenses fit on disjoint corpus shards (via `fit_jacobian_lens` with
    `shard_id`/`num_shards`) into a single lens, via `JacobianLens.merge()`.
    """
    if not shard_checkpoint_paths:
        raise ValueError("shard_checkpoint_paths must be non-empty")

    shard_metas = [json.loads(_meta_path(p).read_text()) for p in shard_checkpoint_paths]
    model_names = {m["model_name"] for m in shard_metas}
    if len(model_names) > 1:
        raise LensModelMismatchError(f"Cannot merge lenses fit on different models: {model_names}")

    lenses = [_load_fitted_lens(p) for p in shard_checkpoint_paths]
    merged = lenses[0]
    for other in lenses[1:]:
        merged = merged.merge(other)

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    merged.save(str(output_path))

    meta = {
        "model_name": next(iter(model_names)),
        "num_prompts": sum(m["num_prompts"] for m in shard_metas),
        "corpus_hash": _corpus_hash([m["corpus_hash"] for m in shard_metas]),
        "merged_from": [str(p) for p in shard_checkpoint_paths],
        "library_versions": _library_versions(),
        "fitted_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    _meta_path(output_path).write_text(json.dumps(meta, indent=2))

    return JacobianLensHandle(lens=merged, checkpoint_path=output_path, meta=meta)


def load_lens(checkpoint_path: str | Path, expected_model_name: str) -> Any:
    """Load a fitted lens and validate its `.meta.json` sidecar against
    `expected_model_name`, raising `LensModelMismatchError` on mismatch. This
    guards against silently applying a lens fit on the wrong model.
    """
    checkpoint_path = Path(checkpoint_path)
    meta_path = _meta_path(checkpoint_path)
    if not meta_path.exists():
        raise FileNotFoundError(
            f"No metadata sidecar found at {meta_path}; refusing to load a lens "
            "without provenance. Re-fit via fit_jacobian_lens() to produce one."
        )
    meta = json.loads(meta_path.read_text())
    if meta["model_name"] != expected_model_name:
        raise LensModelMismatchError(
            f"Lens at {checkpoint_path} was fit on {meta['model_name']!r}, "
            f"not {expected_model_name!r}."
        )
    return _load_fitted_lens(checkpoint_path)
