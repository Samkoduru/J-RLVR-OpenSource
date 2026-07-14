# Omnigent integration (thin, illustrative)

This example wraps a J-RLVR coding agent with
[Omnigent](https://github.com/omnigent-ai/omnigent), Databricks' open-source
agent meta-harness, and adds one custom policy (`workspace_shortcut_guard`)
that consults the Active Workspace Monitor's live J-Space signal to gate tool
calls when an Anchor-Adapter shortcut pattern is detected.

`omnigent` is **not** a hard dependency of `j-rlvr` core -- it's an optional
extra (`pip install -e ".[omnigent]"`) purely for this example.

## Running it

```bash
pip install -e ".[omnigent]"
omnigent run examples/omnigent/agent.yaml
```

## What `workspace_shortcut_guard` does

1. A J-GRPO training run (or any process using `rewards.make_r_penalty` with a
   `trace_path`) appends one JSON record per completion to a JSONL trace file
   (default: `./runs/latest/monitor_trace.jsonl`) via `monitor.append_trace_jsonl`.
2. Before executing a tool call, Omnigent invokes the policy's `decide(ctx)`
   callable (per the `type: function` / `handler:` contract in `agent.yaml`).
3. `decide` reads the latest trace record and calls
   `j_rlvr.rewards.detect_anchor_adapter_shortcut(trace)` -- the same detector
   used as the training-time penalty in `rewards.py`, so both consumers agree.
4. If flagged, the tool call is blocked/asked/logged per `on_detect`
   (`factory_params` in `agent.yaml`); if the trace file is missing or
   unreadable, the policy fails open (allows) by default (`fail_open: true`).

To point this at a real training run's output, set `factory_params.monitor_trace_path`
in `agent.yaml` to that run's actual trace path (see `configs/grpo_qwen2.5-1.5b.yaml`).

## Verified vs. illustrative

- `tools.py`'s `run_tests`/`read_file`/`write_file` are real, self-contained,
  workspace-confined callables you can run today.
- `policies.py`'s factory/handler shape and the `ToolCallContext` field names
  (`tool_name`, `tool_args`, `session_id`, `agent_name`) and the
  `{"action": ..., "reason": ...}` return value are inferred from Omnigent's
  public documentation, **not verified against its actual source**. Before
  relying on this in a real Omnigent deployment, install `omnigent` and
  confirm its policy-dispatch code matches these assumptions --
  `tests/unit/test_omnigent_policy.py` validates `workspace_shortcut_guard`'s
  own logic (allow/block/ask/log_only/fail_open branches) independent of
  whether the real `omnigent` package is installed.
