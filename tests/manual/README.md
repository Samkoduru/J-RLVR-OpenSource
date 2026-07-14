# Manual GPU verification checklist

Run this before merging any change touching `fitting.py`/`monitor.py`'s
real-model code paths, and before a release. Not part of default CI (see
`.github/workflows/gpu-tests.yml`, `workflow_dispatch`-only).

1. `pip install -e ".[grpo,jlens,dev]"` on a CUDA machine.
2. `RUN_GPU_TESTS=1 pytest -m gpu` -- runs `tests/integration/test_fitting_qwen_gpu.py`
   and `tests/integration/test_monitor_qwen_gpu.py` against the real
   `Qwen/Qwen2.5-1.5B-Instruct`.
3. `python examples/coding_demo.py --dry_run` -- confirms every code path works
   with zero GPU/downloads (tiny random-init model).
4. `python examples/coding_demo.py` -- real model, real lens fit-or-load, real
   generation; check the printed pass-rate / mean r_workspace / mean r_penalty
   table looks sane (not all zeros, not erroring).
5. `python examples/coding_demo.py --stream --num_problems 1` -- confirms the
   live concept-stream demo path runs without crashing.
6. `python scripts/fit_lens.py --model_name Qwen/Qwen2.5-1.5B-Instruct` --
   confirms the fitting CLI works standalone.
7. Spot-check that `jlens`'s actual installed API still matches the assumptions
   documented in `fitting.py`/`monitor.py` (see ARCHITECTURE.md "Open
   questions") -- these were unconfirmed against jlens's real low-level
   surface at the time this project was written.
8. `python scripts/evaluate_calibration.py --dry_run --num_problems 3 --num_samples_per_problem 3`
   -- an end-to-end dry-run smoke test (not part of default CI since it
   multiplies out `problems x temperatures x samples` generations); then run
   without `--dry_run` (optionally with `--sweep`) against the real model to
   sanity-check the jagged-edges report and threshold recommendations.
9. `phoenix serve` (separate terminal) + `python examples/coding_demo.py --trace`
   -- confirm spans appear at http://localhost:6006 with `reward.*` attributes.
10. `docker build -t j-rlvr:dev .` then `docker run --rm j-rlvr:dev` -- confirms
    the CPU image builds and its default `pytest` command passes. This step
    was NOT run in the environment this project was authored in (no network
    access to pull the `python:3.12-slim` base image there) -- run it for real
    before trusting the image. `docker build -f Dockerfile.gpu --build-arg
    JLENS_COMMIT_SHA=<real-sha> -t j-rlvr:gpu .` for the GPU image, similarly
    unverified here.
11. `docker compose up -d phoenix && docker compose run --rm app python
    examples/coding_demo.py --dry_run --trace && docker compose down -v` --
    the `phoenix` half of this was verified end-to-end (real container, real
    trace round-trip); the `app` build itself needs the check in step 10 to
    have passed first.
