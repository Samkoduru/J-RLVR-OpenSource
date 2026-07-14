from __future__ import annotations

import sys

import pytest

from j_rlvr import telemetry


@pytest.fixture(autouse=True)
def _reset_tracer_provider():
    telemetry._tracer_provider = None
    yield
    telemetry._tracer_provider = None


def test_get_tracer_noop_without_opentelemetry(monkeypatch):
    monkeypatch.setitem(sys.modules, "opentelemetry", None)
    tracer = telemetry.get_tracer()
    with tracer.start_as_current_span("x") as span:
        span.set_attribute("k", "v")  # must not raise


def test_traced_reward_is_safe_noop_by_default():
    with telemetry.traced_reward("x", prompt="p", completion="c") as span:
        span.set_attribute("reward.r_verify", 1.0)  # must not raise


def test_traced_reward_truncates_long_prompt_completion():
    long_text = "x" * 1000
    with telemetry.traced_reward("x", prompt=long_text, completion=long_text, max_chars=10) as span:
        span.set_attribute("k", "v")  # exercise the no-op/real path without raising


def test_init_tracing_raises_clear_error_without_phoenix(monkeypatch):
    monkeypatch.setitem(sys.modules, "phoenix", None)
    monkeypatch.setitem(sys.modules, "phoenix.otel", None)
    with pytest.raises(RuntimeError) as exc_info:
        telemetry.init_tracing()
    message = str(exc_info.value)
    assert "observability" in message
    assert "phoenix serve" in message


def test_init_tracing_idempotent_when_phoenix_available():
    pytest.importorskip("phoenix")
    provider_a = telemetry.init_tracing()
    provider_b = telemetry.init_tracing()
    assert provider_a is provider_b
