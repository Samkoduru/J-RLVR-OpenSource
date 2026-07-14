"""Run-manifest provenance logging.

Turns the "immutable logging of reward functions" idea from the project's
motivating research report into one small, testable module: hashes the reward
function source and lens-fitting config that produced a training run, and
writes a JSON manifest so "what reward shaped this model" is auditable after
the fact, rather than tribal knowledge.

This makes a run's reward function auditable -- it does NOT itself prevent
reward hacking or verify the reward function was *good*, only that it can be
recovered and compared later. See ARCHITECTURE.md's safety/governance section.
"""

from __future__ import annotations

import dataclasses
import hashlib
import inspect
import json
import os
import subprocess
import textwrap
import time
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

SCHEMA_VERSION = "1"


@dataclasses.dataclass(frozen=True)
class ProvenanceRecord:
    schema_version: str
    run_id: str
    created_at_utc: str
    reward_function_hashes: dict[str, str]
    lens_fitting_config_hash: str
    lens_fitting_config: dict[str, Any]
    git_commit: str | None
    jlens_version: str | None
    package_versions: dict[str, str]
    extra: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)


def hash_source(obj: Callable[..., Any]) -> str:
    """sha256 hex digest of `obj`'s dedented source text via `inspect.getsource`.

    Raises OSError/TypeError for objects without retrievable source (builtins,
    C extensions, interactively-defined functions) -- callers should catch and
    fall back explicitly (e.g. skip that entry) rather than silently hashing
    nothing.
    """
    source = textwrap.dedent(inspect.getsource(obj))
    return hashlib.sha256(source.encode("utf-8")).hexdigest()


def hash_reward_functions(reward_funcs: Sequence[Callable[..., Any]]) -> dict[str, str]:
    """{func.__qualname__: hash_source(func)} for each of `reward_funcs`.

    Note: for reward functions returned by a factory (e.g. `make_r_workspace`),
    this hashes the *closure's* source (`r_workspace`/`r_penalty`'s own body),
    not the factory or the captured model/lens objects -- calibration constants
    baked in via factory arguments are covered separately by
    `lens_fitting_config`/`extra`, not by this hash.
    """
    hashes: dict[str, str] = {}
    for func in reward_funcs:
        name = getattr(func, "__qualname__", getattr(func, "__name__", repr(func)))
        try:
            hashes[name] = hash_source(func)
        except (OSError, TypeError) as exc:
            hashes[name] = f"<unavailable: {exc}>"
    return hashes


def canonical_json_hash(obj: Mapping[str, Any]) -> str:
    """sha256 of `obj` serialized as sorted-key, separator-compact JSON -- stable
    regardless of key insertion order."""
    canonical = json.dumps(obj, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def get_git_commit(repo_path: str | Path = ".") -> str | None:
    """Best-effort `git rev-parse HEAD`; returns None on any failure (not a repo,
    git missing, detached weirdness) -- never raises.
    """
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=str(repo_path),
            capture_output=True,
            text=True,
            timeout=5,
        )
        if result.returncode == 0:
            return result.stdout.strip()
    except Exception:  # noqa: BLE001
        pass
    return None


def _package_versions(names: Sequence[str]) -> dict[str, str]:
    versions = {}
    for name in names:
        try:
            module = __import__(name)
            versions[name] = getattr(module, "__version__", "unknown")
        except ImportError:
            versions[name] = "not installed"
    return versions


def build_manifest(
    run_id: str,
    reward_funcs: Sequence[Callable[..., Any]],
    lens_fitting_config: Mapping[str, Any],
    jlens_version: str | None = None,
    extra: Mapping[str, Any] | None = None,
) -> ProvenanceRecord:
    """Pure function -- assembles a `ProvenanceRecord` from live objects, touches
    no disk. Callers should call this once per run, right after `reward_funcs`
    and the fitting config are finalized, then `write_manifest` the result.
    """
    lens_fitting_config = dict(lens_fitting_config)
    return ProvenanceRecord(
        schema_version=SCHEMA_VERSION,
        run_id=run_id,
        created_at_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        reward_function_hashes=hash_reward_functions(reward_funcs),
        lens_fitting_config_hash=canonical_json_hash(lens_fitting_config),
        lens_fitting_config=lens_fitting_config,
        git_commit=get_git_commit(),
        jlens_version=jlens_version,
        package_versions=_package_versions(
            ["j_rlvr", "torch", "transformers", "trl", "unsloth", "jlens"]
        ),
        extra=dict(extra or {}),
    )


def write_manifest(record: ProvenanceRecord, output_path: str | Path) -> Path:
    """Serialize `record` to JSON at `output_path`, creating parent dirs, written
    atomically (tmp file + os.replace) so a crash mid-write never leaves a
    half-written manifest.
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = output_path.with_suffix(output_path.suffix + ".tmp")
    tmp_path.write_text(json.dumps(record.to_dict(), indent=2), encoding="utf-8")
    os.replace(tmp_path, output_path)
    return output_path


def load_manifest(path: str | Path) -> ProvenanceRecord:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return ProvenanceRecord(**data)


def verify_reward_functions_unchanged(
    record: ProvenanceRecord,
    reward_funcs: Sequence[Callable[..., Any]],
) -> list[str]:
    """Recompute hashes for `reward_funcs` and return the names whose current
    source hash no longer matches `record`. Empty list means fully verified.
    """
    current = hash_reward_functions(reward_funcs)
    changed = []
    for name, current_hash in current.items():
        recorded_hash = record.reward_function_hashes.get(name)
        if recorded_hash is None or recorded_hash != current_hash:
            changed.append(name)
    return changed
