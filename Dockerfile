# CPU-only image: lint/type-check/test the package and run the example demos
# in --dry_run mode (zero GPU/downloads). This is NOT the training image --
# see Dockerfile.gpu for the real Unsloth/TRL/jlens GRPO training path.
#
# Build:
#   docker build -t j-rlvr:dev .
# Run:
#   docker run --rm j-rlvr:dev                                   # pytest (default)
#   docker run --rm j-rlvr:dev python examples/coding_demo.py --dry_run
#   docker run --rm j-rlvr:dev ruff check .
#   docker run --rm j-rlvr:dev mypy src/j_rlvr

FROM python:3.12-slim AS base

# build-essential covers packages without prebuilt manylinux wheels for some
# platforms (e.g. arm64); harmless/no-op when wheels are available.
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    git \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Copy dependency metadata first so `pip install` layers are cached across
# source-only changes.
COPY pyproject.toml README.md LICENSE ./
COPY src ./src

# Editable install of core + dev + observability + omnigent extras. Excludes
# `grpo`/`jlens` (CUDA-sized training stack + a git dependency needing a real
# pinned commit SHA) -- see Dockerfile.gpu for that path.
RUN pip install --no-cache-dir -e ".[dev,observability,omnigent]"

# Now copy the rest of the repo (examples, scripts, configs, tests, docs).
COPY . .

ENV PYTHONUNBUFFERED=1

CMD ["pytest", "-q"]
