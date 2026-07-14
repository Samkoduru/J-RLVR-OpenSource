# Contributing

This is an early, research-grade project (see README.md "Status"). Minimal
process for now:

## Dev setup

```bash
pip install -e ".[dev]"
ruff check .
mypy src/j_rlvr   # advisory -- not required to pass yet
pytest            # CPU-only by default (-m "not gpu")
```

## Expectations for a PR

- CPU tests (`pytest`) must pass.
- GPU-marked tests (`@pytest.mark.gpu`) are not required to pass in default CI
  -- run them manually per `tests/manual/README.md` if your change touches
  `fitting.py`/`monitor.py`'s real-model code paths.
- Core ML modules (`fitting.py`, `monitor.py`, `rewards.py`, `corpus.py`) and
  `examples/coding_demo.py` follow whatever conventions their own module
  docstrings establish; this file only covers repo-wide tooling.

No CLA/DCO is required for v0 -- revisit if the project gains a wider
contributor base.
