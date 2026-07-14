"""Optional Arize Phoenix + OpenInference/OpenTelemetry tracing (extra:
`observability`).

Every function here is importable and safely callable with the extra NOT
installed, EXCEPT `init_tracing`, which raises a clear `RuntimeError`
(chained from the underlying `ImportError`) telling the caller what to
install and how to start Phoenix. `get_tracer`/`traced_reward` degrade to a
no-op tracer whenever either `opentelemetry` isn't installed or
`init_tracing` was never called, so instrumented call sites (`rewards.py`,
`coding_demo.py`, `scripts/evaluate_calibration.py`) never need their own
"is tracing available" branch.

This is meant to close the loop on calibrating `rewards.py`'s hand-picked
thresholds: run `phoenix serve` in one terminal, run a demo/evaluation script
with `--trace` in another, and inspect per-rollout spans (prompt, completion,
reward scores, Anchor-Adapter signals) at http://localhost:6006.
"""

from __future__ import annotations

import contextlib
import logging
from collections.abc import Iterator
from typing import Any

logger = logging.getLogger(__name__)

_tracer_provider: Any = None


def init_tracing(project_name: str = "j-rlvr", endpoint: str = "http://localhost:4317") -> Any:
    """Wraps `phoenix.otel.register(...)`. Idempotent per process: a second
    call logs a warning and returns the existing provider rather than
    re-registering. Raises `RuntimeError` (chained from `ImportError`) if
    `arize-phoenix` isn't installed.
    """
    global _tracer_provider
    if _tracer_provider is not None:
        logger.warning(
            "init_tracing() already called this process; reusing the existing tracer provider."
        )
        return _tracer_provider

    try:
        from phoenix.otel import register
    except ImportError as exc:
        raise RuntimeError(
            "j_rlvr.telemetry.init_tracing requires the 'observability' extra: "
            "pip install -e '.[observability]'. Also run `phoenix serve` in a "
            "separate terminal first (UI on localhost:6006, OTLP gRPC ingest on "
            "localhost:4317)."
        ) from exc

    _tracer_provider = register(project_name=project_name, auto_instrument=True, endpoint=endpoint)
    return _tracer_provider


class _NoOpSpan:
    def set_attribute(self, *args: Any, **kwargs: Any) -> None:
        return None

    def record_exception(self, *args: Any, **kwargs: Any) -> None:
        return None


class _NoOpTracer:
    @contextlib.contextmanager
    def start_as_current_span(self, *args: Any, **kwargs: Any) -> Iterator[_NoOpSpan]:
        yield _NoOpSpan()


def get_tracer(name: str = "j_rlvr") -> Any:
    """Returns a real OpenTelemetry tracer, or a local no-op tracer if
    `opentelemetry` itself can't be imported. Works whether or not
    `init_tracing` was ever called -- an uninitialized real tracer just
    produces spans nobody's listening to, which is harmless.
    """
    try:
        from opentelemetry import trace
    except ImportError:
        return _NoOpTracer()
    return trace.get_tracer(name)


def _span_kind_attributes() -> dict[str, Any]:
    """Best-effort OpenInference semantic-convention attributes for rendering
    nicely in Phoenix's UI; falls back to a plain string-literal attribute key
    if the `openinference-semantic-conventions` package isn't installed or its
    exact constant names differ from what's assumed here -- spans/attributes
    still exist and are inspectable as plain OTel data either way.
    """
    try:
        from openinference.semconv.trace import OpenInferenceSpanKindValues, SpanAttributes

        return {SpanAttributes.OPENINFERENCE_SPAN_KIND: OpenInferenceSpanKindValues.CHAIN.value}
    except (ImportError, AttributeError):
        return {"openinference.span.kind": "CHAIN"}


@contextlib.contextmanager
def traced_reward(
    name: str,
    prompt: str | None = None,
    completion: str | None = None,
    max_chars: int = 500,
) -> Iterator[Any]:
    """Opens a span named `name`, sets best-effort OpenInference-style input
    attributes up front (prompt/completion truncated to `max_chars`), and
    yields the span so the caller can `span.set_attribute(...)` reward/signal
    attributes before the `with` block exits. Safe no-op whether or not
    tracing was initialized.
    """
    tracer = get_tracer()
    with tracer.start_as_current_span(name) as span:
        for key, value in _span_kind_attributes().items():
            span.set_attribute(key, value)
        if prompt is not None:
            span.set_attribute("input.value", prompt[:max_chars])
        if completion is not None:
            span.set_attribute("output.value", completion[:max_chars])
        yield span
