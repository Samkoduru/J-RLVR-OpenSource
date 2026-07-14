# Architecture

```
Phase 1: Fitting          Phase 2: Monitoring              Phase 3: J-GRPO reward
──────────────────       ─────────────────────           ───────────────────────
fitting.py                monitor.py                       rewards.py
  fit_jacobian_lens()  →    ActiveWorkspaceMonitor      →    r_verify
  merge_shards()             .analyze_sequence()             make_r_workspace(...)
  load_lens()                 (reward-time, one           make_r_penalty(...)
  → artifacts/lens/*.pt        forward pass per batch)       detect_anchor_adapter_shortcut()
                             .generate_with_monitor()         → feeds trl.GRPOTrainer(reward_funcs=...)
                              (demo-only streaming)

                    Cross-cutting: provenance.py (run-manifest hashing) +
                    examples/omnigent/ (agent governance / tool-call gating +
                    full trace access) + telemetry.py (Phoenix/OpenInference
                    tracing) + neuronpedia_export.py (local trace viewer)
```

## Phase 1 -- Jacobian Fitting Engine (`src/j_rlvr/fitting.py`)

Wraps Anthropic's `jlens.fit(model, prompts, checkpoint_path)` to fit a Jacobian
Lens on a causal LM (default: Qwen2.5-1.5B-Instruct) against a coding-domain
prompt corpus (`src/j_rlvr/corpus.py`). Persists a `.meta.json` sidecar
(model name, prompt count/hash, library versions) alongside the `.pt`
checkpoint so `load_lens` can refuse to silently apply a lens fit on the wrong
model.

## Phase 2 -- Active Workspace Monitor (`src/j_rlvr/monitor.py`)

Registers PyTorch forward hooks on the model's "workspace band" (the middle
~30% of decoder layers, computed from the model's actual `num_hidden_layers`,
never hardcoded) and projects captured activations through the fitted lens.

Two APIs, deliberately kept separate:

- **`analyze_sequence`** (primary, used by `rewards.py`): one no-grad ordinary
  forward pass over an already-sampled `(prompt, completion)` pair. This is the
  only monitor API used during reward computation / training.
- **`generate_with_monitor` / `.step()`** (secondary, demo-only): a manual
  autoregressive loop for the live "concept stream" visualization in
  `examples/coding_demo.py --stream`. Materially slower (a fresh lens
  projection per token) and never used on the training-critical path.

**Why the split matters**: Unsloth's `fast_inference=True` GRPO generation
runs through vLLM, which does **not** go through ordinary PyTorch
`nn.Module.forward()` calls -- so hook-based monitoring cannot observe
vLLM-side generation directly. Reward-time analysis must run through an
ordinary forward pass over already-generated text (which reward functions
receive anyway), never by hooking the generation step itself.

## Phase 3 -- J-GRPO composite reward (`src/j_rlvr/rewards.py`)

Three TRL-compatible reward functions (`def fn(prompts, completions,
completion_ids=None, ..., **kwargs) -> list[float | None]`):

- `r_verify`: sandboxed unit-test pass/fail (`src/j_rlvr/sandbox.py`).
- `make_r_workspace(...)`: fraction of a problem's `expected_concepts` whose
  keywords surface in the J-Space readout.
- `make_r_penalty(...)`: two Anchor-Adapter shortcut-learning signals --
  (A) a suspiciously constant top-1 J-Space token across distinct prompts in
  the same rollout batch, (B) a perplexity cliff at the completion's midpoint
  combined with zero anticipated concepts found.

**No inter-function caching**: each reward function independently calls the
monitor / runs its own forward pass rather than sharing state across
`reward_funcs`, since TRL's call-order/sync-vs-async guarantees across
multiple reward functions in one `GRPOTrainer` call are not confirmed.

**Calibration status**: the logic is real; `CONCEPT_KEYWORDS` and the
signal-A/B thresholds are hand-picked placeholders marked `TODO(research)`.
Treat Phase 3 as "structurally correct, not yet tuned."

## Example domains (`examples/data/*_problems.jsonl`)

Four hand-written problem sets share one schema (`CodingProblem`: id, prompt,
test_code, reference_solution, expected_concepts) and are all scored by the
exact same `r_verify`/`make_r_workspace`/`make_r_penalty` -- no per-domain
code, since the reward pipeline is parameterized by dataset columns, not
domain identity:

- **coding** (16 problems) -- LeetCode-style algorithms.
- **math** (14 problems) -- arithmetic/combinatorics/linear-algebra-on-lists.
- **biology** (12 problems) -- bioinformatics algorithms (GC-content, codon
  translation with the codon table given verbatim in the prompt, k-mer
  counting, etc.) -- deliberately NOT dependent on a biology foundation model.
- **physics** (10 problems) -- Tier A (9 problems): analytically-verifiable
  kinematics/mechanics via `math.isclose`, zero new dependencies. Tier B (1
  problem, `pendulum_period_mujoco_check`): the expected value was measured
  **once, offline, from a real MuJoCo simulation**
  (`scripts/compute_pendulum_reference.py`, not a runtime dependency of the
  package -- see the `physics-dev` extra) of a point-mass pendulum, then
  baked into `test_code` as a plain float with a 2% tolerance. Running MuJoCo
  inside the sandboxed verifier was deliberately rejected (would require
  `mujoco` installed in the training/demo environment and re-running a
  simulation on every reward computation) in favor of this simpler, equally
  rigorous approach.

`examples/coding_demo.py --domain {coding,math,physics,biology}` selects
which problem set to run against.

## Cross-cutting: Provenance (`src/j_rlvr/provenance.py`)

Hashes the reward function source and lens-fitting config used in a run and
writes a JSON manifest (`runs/<run_id>/manifest.json`). This makes a run's
reward function **auditable after the fact** -- it does not itself prevent
reward hacking, verify the reward function was good, or provide any safety
guarantee.

## Cross-cutting: Omnigent governance (`examples/omnigent/`)

A thin, illustrative integration with Omnigent
(github.com/omnigent-ai/omnigent): an agent YAML plus a custom policy
(`workspace_shortcut_guard`) that reads the monitor's summarized JSONL trace
and blocks/asks/logs a tool call when `detect_anchor_adapter_shortcut` fires
-- the same detector used as the Phase 3 training-time penalty, so both
consumers agree. Omnigent's exact policy-handler contract is inferred from
its public docs, not verified against its source -- see
`examples/omnigent/README.md`.

Additionally, this project's Omnigent example grants the agent full read
access to the raw per-layer/per-position J-Space trace via
`make_r_penalty(..., full_trace_path=...)` plus a `read_workspace_trace` tool
(`examples/omnigent/tools.py`) -- layered on top of, not replacing,
`workspace_shortcut_guard`'s existing gate. See "Safety and governance" below
and README.md's "Full J-Space trace access for the Omnigent agent" section
for the tradeoffs of this deliberately broader-access configuration.

## Cross-cutting: Observability (`src/j_rlvr/telemetry.py`)

Optional Arize Phoenix + OpenInference/OpenTelemetry tracing (extra:
`observability`), always importable and safe to use with the extra not
installed (spans degrade to no-ops). `examples/coding_demo.py --trace` and
`scripts/evaluate_calibration.py --trace` wrap each scored rollout in a span
carrying the prompt/completion and the three reward scores, viewable in
Phoenix's UI (`phoenix serve`). `scripts/evaluate_calibration.py` builds on
this to compute a "jagged-score" per problem (how inconsistently it
passes/fails, or gets inconsistently penalized despite passing) and,
optionally, to run a fixed grid-search sweep over `make_r_penalty`'s
thresholds against known-good completions to reduce false-positive
Anchor-Adapter flags -- a deliberately simple coordinate-ascent scan, not a
general optimizer.

## Cross-cutting: Neuronpedia-style local trace export (`src/j_rlvr/neuronpedia_export.py`)

A local-only, self-contained HTML/JSON export of a J-Space trace (top tokens
per layer/position, entropy), inspired by Neuronpedia's feature-dashboard
look. This is explicitly NOT a real integration with the hosted Neuronpedia
API (which is built around SAE-feature data and needs an account API key) --
that remains a possible future enhancement, not implemented here.

## Safety and governance

J-RLVR trains partly against a live interpretability signal. This is closely
related to "the most forbidden technique": training a model against its own
interpretability probe risks teaching it to evade the probe rather than fix
the underlying behavior. The provenance manifest and Omnigent guard in this
repo do not resolve that tension -- they only make a run's reward function
auditable and give an agent-time circuit breaker, not a training-time
guarantee that shortcut learning was actually suppressed. Whether this
project's specific reward-shaping nets out ahead of that failure mode is an
open research question.

J-RLVR's Omnigent example ships in a configuration that grants the wrapped
agent full read access to the raw per-layer/per-position J-Space trace
(`make_r_penalty(..., full_trace_path=...)` plus
`examples/omnigent/tools.py::read_workspace_trace`), in addition to the
existing summarized-signal tool-call gate (`workspace_shortcut_guard`). This
was a deliberate project choice favoring agent transparency/debuggability
over the more conservative minimal-signal default, made with its tradeoffs
(larger attack surface, potential leakage of raw activation-derived data into
agent reasoning/tool-use) stated explicitly rather than silently defaulted
into -- see README.md's "Full J-Space trace access" section. Neither this
repo's provenance manifest nor its Omnigent guard resolves the underlying
"most forbidden technique" tension -- they only make it auditable and give an
agent-time circuit breaker.

## Open questions / risks

1. `jlens`'s true low-level per-layer projection API is unconfirmed -- only
   the text-based `lens.apply(model, text, positions)` surface is documented.
   `monitor.py._try_low_level_projection` attempts a faster path if the
   installed `jlens` exposes one, falling back to `lens.apply()` otherwise.
2. Whether `JacobianLens` has a bare local-path loader symmetric to `.save()`;
   `fitting._load_fitted_lens` tries several plausible APIs defensively.
3. `jlens` PyPI vs. GitHub-only distribution -- pinned via a git URL extra
   (see `pyproject.toml`); may not be publishable to PyPI as-is.
4. TRL's exact call-order/sync-vs-async guarantee across multiple
   `reward_funcs` is unconfirmed -- rewards.py avoids relying on it.
5. Whether forward hooks on Unsloth-loaded models still fire when generation
   runs through vLLM's `fast_inference` path -- they likely do not; see the
   Phase 2 section above.
6. Omnigent's actual policy-handler field names and return shape are inferred,
   not verified against its source -- see `examples/omnigent/README.md`. The
   same caveat applies to `read_workspace_trace`'s tool-callable contract.
7. `telemetry.py`'s OpenInference semantic-convention attribute names
   (`SpanAttributes.OPENINFERENCE_SPAN_KIND`, etc.) are a best-effort guess at
   the installed `openinference-semantic-conventions` package's real
   constants -- spans/attributes still exist as plain OTel data if these
   differ, but may not render with full semantic richness in Phoenix's UI.
8. `scripts/evaluate_calibration.py --sweep` is a fixed, explicit
   coordinate-ascent grid scan over a handful of thresholds -- not a general
   optimizer, and its false-positive-rate objective is only as good as the
   (small, by default reference-solution-derived) labeled "known-good" set
   it's evaluated against.
9. Real Neuronpedia REST API integration remains explicitly out of scope --
   `neuronpedia_export.py` only produces a local HTML/JSON approximation.
10. `Dockerfile`/`Dockerfile.gpu` builds were not exercised end-to-end in the
    environment this project was authored in (no network access to pull base
    images there). `docker-compose.yml`'s syntax and its `phoenix` service +
    the app-to-Phoenix trace round-trip *were* verified against a real local
    Docker daemon; the `app`/GPU image builds themselves need verification on
    a machine with normal Docker registry access -- see `tests/manual/README.md`.
