# J-RLVR

Jacobian-Space Reinforcement Learning with Verifiable Rewards: mechanistic-interpretability-guided GRPO for coding tasks.

J-RLVR wires a live mechanistic-interpretability signal -- the "J-Space" workspace
readout from Anthropic's Jacobian Lens research -- directly into a GRPO-based
RLVR training loop, to help combat shortcut learning / reward hacking (the
"Perplexity Paradox" and "Anchor-Adapter" failure modes) where models learn to
produce correct-looking outputs without doing the underlying reasoning.

## Status

**Research-grade / alpha.** Phase 1 (Jacobian Fitting Engine) and Phase 2
(Active Workspace Monitor) are real and runnable end-to-end against
Qwen2.5-1.5B-Instruct. Phase 3 (the composite J-GRPO reward: `r_verify` +
`r_workspace` + `r_penalty`) is structurally real and TRL-compatible today, but
its thresholds and concept vocabulary are hand-picked placeholders
(`TODO(research)` in `src/j_rlvr/rewards.py`), not calibrated against real
rollouts -- running a full RL training job on top of these stubs is left as a
documented next step (see `examples/coding_demo.py --train`).

## Install

```bash
pip install -e ".[dev]"        # lint/type/test tooling + CPU-only torch/transformers
pip install -e ".[grpo]"       # Unsloth + TRL GRPO training stack (needs a CUDA-matched torch)
pip install -e ".[jlens]"      # Anthropic's jacobian-lens (git dependency, pinned commit)
pip install -e ".[omnigent]"   # optional: the Omnigent agent-harness example
pip install -e ".[observability]"  # optional: Arize Phoenix + OpenTelemetry tracing
```

`jlens` is Anthropic's reference implementation
(github.com/anthropics/jacobian-lens, Apache-2.0) -- it states it is "not
accepting contributions," so we pin a commit SHA rather than tracking `main`
(see `third_party/README.md` for the vendoring fallback if that repo ever
disappears).

## Quickstart

```bash
python examples/coding_demo.py --dry_run   # zero GPU/downloads smoke test
python examples/coding_demo.py             # real Qwen2.5-1.5B-Instruct
python examples/coding_demo.py --domain math       # or physics / biology
```

**See [SAMPLE_OUTPUTS.md](SAMPLE_OUTPUTS.md) for actual example outputs across all features — no API keys required.**

Four example domains ship today, all sharing the exact same reward pipeline
(`examples/data/{coding,math,physics,biology}_problems.jsonl`): coding
(LeetCode-style), math/logic, physics (kinematics/mechanics, including one
problem whose expected value was verified via a real MuJoCo simulation --
see `scripts/compute_pendulum_reference.py`), and biology/genomics
(bioinformatics algorithms, no biology foundation model required).

Illustrative usage (see `examples/coding_demo.py` for the real thing):

```python
from j_rlvr import fitting
from j_rlvr.monitor import ActiveWorkspaceMonitor, compute_workspace_band
from j_rlvr.rewards import r_verify, make_r_workspace, make_r_penalty

lens = fitting.load_lens("artifacts/lens/qwen2p5_1p5b_coding.pt", "Qwen/Qwen2.5-1.5B-Instruct")
monitor = ActiveWorkspaceMonitor(model, lens, tokenizer, layers=compute_workspace_band(model.config.num_hidden_layers))

reward_funcs = [
    r_verify,
    make_r_workspace(model, tokenizer, lens, monitor_layers=monitor.layers),
    make_r_penalty(model, tokenizer, lens, monitor_layers=monitor.layers),
]
# reward_funcs feeds directly into trl.GRPOTrainer(reward_funcs=reward_funcs, reward_weights=[1.0, 0.5, 1.0], ...)
```

## Omnigent example

`examples/omnigent/` wraps a J-RLVR coding agent with
[Omnigent](https://github.com/omnigent-ai/omnigent) and adds a policy that
consults the Active Workspace Monitor to gate tool calls when a shortcut
pattern is detected. See `examples/omnigent/README.md`.

## Observability (optional)

`pip install -e ".[observability]"` adds Arize Phoenix + OpenTelemetry tracing
so each scored candidate/rollout is inspectable in the Phoenix UI -- useful
for calibrating `rewards.py`'s hand-picked thresholds and spotting "jagged
edges" (inconsistent pass/fail behavior across similar-difficulty problems).
This is a two-terminal manual workflow:

```bash
# terminal 1 -- self-hosted Phoenix server (no account/API key)
phoenix serve
# terminal 2
python examples/coding_demo.py --dry_run --trace
```

Then open http://localhost:6006 to inspect spans. Tracing is entirely
optional -- `j_rlvr.telemetry` is safe to import and use even without the
`observability` extra installed; spans just become no-ops.

`scripts/evaluate_calibration.py` builds on this to run multiple samples per
problem across temperatures, surface which problems are most "jagged"
(inconsistent), and optionally sweep `rewards.make_r_penalty`'s thresholds
against known-good completions to reduce false-positive penalty flags.

## J-Space trace export (Neuronpedia-style, local only)

`--export_neuronpedia_html DIR` on `examples/coding_demo.py` writes one
self-contained HTML file per scored candidate (`src/j_rlvr/neuronpedia_export.py`)
showing the J-Space top tokens per layer/position -- inspired by Neuronpedia's
feature-dashboard look, but entirely local: no account, no API key, no
network calls, no external JS/CSS. This is **not** a real integration with
the hosted [Neuronpedia](https://www.neuronpedia.org/api-doc) API, which is
built around a different data model (SAE features) and would need an account
API key -- that remains a possible future enhancement.

## Docker

Two images, both verified against a real local Docker daemon (build steps
themselves were not exercisable in the sandbox this was authored in --
network access to pull base images was unavailable there; the
`docker-compose.yml` networking/tracing round-trip below *was* verified
end-to-end against the already-cached `arizephoenix/phoenix` image):

```bash
# CPU-only: lint/type-check/test + --dry_run demos, no GPU/downloads needed
docker build -t j-rlvr:dev .
docker run --rm j-rlvr:dev                                   # pytest (default)
docker run --rm j-rlvr:dev python examples/coding_demo.py --dry_run --domain physics
docker run --rm j-rlvr:dev ruff check .

# GPU: the real Unsloth/TRL/jlens training path (needs an NVIDIA GPU + the
# NVIDIA Container Toolkit; pin a real jlens commit for reproducibility)
docker build -f Dockerfile.gpu --build-arg JLENS_COMMIT_SHA=<real-sha> -t j-rlvr:gpu .
docker run --rm --gpus all j-rlvr:gpu python examples/coding_demo.py --model_name Qwen/Qwen2.5-1.5B-Instruct
```

`docker-compose.yml` runs the CPU demo alongside a self-hosted Phoenix
instance (no account/API key), wired together over the compose network:

```bash
docker compose up -d phoenix                       # http://localhost:6006
docker compose run --rm app python examples/coding_demo.py --dry_run --trace
docker compose down -v                              # tear down + remove volumes
```

The `app` service's `--trace_endpoint` is set via the `J_RLVR_TRACE_ENDPOINT`
env var (see `docker-compose.yml`) to reach the `phoenix` service by its
compose network name instead of `localhost`.

## Provenance

`src/j_rlvr/provenance.py` hashes the reward function source and lens-fitting
config used in a training run and writes a JSON manifest, so "what reward
shaped this model" is auditable after the fact. It does not itself prevent
reward hacking -- see the safety section below.

## Safety and dual-use

J-RLVR trains partly against a live interpretability signal (the J-Space
monitor). This is closely related to what's sometimes called "the most
forbidden technique": training a model against its own interpretability tool
risks teaching the model to evade that tool rather than to stop the underlying
behavior. Whether the Anchor-Adapter reward-shaping and Omnigent policy guard
in this repo net-avoid that failure mode is an open research question, not a
solved one. Do not treat any signal in this repo as a safety guarantee.

### Full J-Space trace access for the Omnigent agent (deliberate, broader-access configuration)

By default, this repo's Omnigent example only lets the wrapped agent see a
*summarized* per-completion signal (`signal_a`/`signal_b`/`concepts_found_fraction`)
via `workspace_shortcut_guard` -- enough to gate tool calls, but it does not
expose raw per-layer/per-position activation-derived data to the agent itself.

This repository's configuration deliberately grants the agent full read
access to the raw per-layer/per-position J-Space trace instead -- via
`make_r_penalty(..., full_trace_path=...)` and the `read_workspace_trace`
tool in `examples/omnigent/tools.py` -- rather than the more conservative
minimal-signal default. This was a deliberate choice, made with the following
tradeoffs stated plainly, not hidden:

- **Larger attack surface.** Any prompt-injection or misbehavior reachable
  through the agent's own reasoning can now directly read (and potentially
  exfiltrate, or feed into an adversarial process) fine-grained, per-token
  interpretability data about the underlying model's internal
  representations, not just an already-thresholded pass/fail signal.
- **Potential information leakage of raw activation-derived data.**
  Per-layer/per-position top-k token distributions are strictly more
  informative than the summarized signal, and could in principle let a
  sufficiently capable agent characterize -- or attempt to game -- the
  workspace monitor's own detection boundary more precisely than the
  summarized signal alone would allow. This compounds the "most forbidden
  technique" tension described above: an agent that can read and reason
  about its own interpretability trace is a stronger version of the same
  failure mode as a model implicitly learning to evade a probe it's trained
  against.
- **Additive, not a replacement.** `workspace_shortcut_guard`'s existing
  tool-call gating (blocking/asking/logging based on the summarized
  `signal_a`/`signal_b` fields) is unchanged and still active.
  `read_workspace_trace` is a *new* tool the agent can additionally call,
  layered on top of that gate, not instead of it.

If you are reusing this example and do not want this broader access, remove
the `read_workspace_trace` tool registration from `agent.yaml` and stop
passing `full_trace_path` to `make_r_penalty`.

## Acknowledgments

- Anthropic's global-workspace / Jacobian Lens interpretability research
  (`github.com/anthropics/jacobian-lens`).
- Databricks' Omnigent agent meta-harness (`github.com/omnigent-ai/omnigent`).
- Unsloth and Hugging Face TRL's GRPO implementation.
- Arize Phoenix and OpenInference for open-source LLM observability.
- Neuronpedia's interpretability-dashboard design, which inspired (but is not used by) `neuronpedia_export.py`.
- Google DeepMind's MuJoCo physics simulator.

## License

Apache-2.0. See `LICENSE`.
