import asyncio
import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

BACKEND_DIR = Path(__file__).resolve().parent.parent / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from services import rag_guardrail
from services.quota_manager import GeminiCircuitBreaker, get_circuit_breaker
from config import DEFAULT_GEMINI_MODEL_CHAIN, gemini_generation_config


@pytest.fixture(autouse=True)
def reset_breakers():
    from services.quota_manager import reset_all_quotas_and_breakers

    reset_all_quotas_and_breakers()
    yield
    reset_all_quotas_and_breakers()


def _raw_answer(**overrides):
    answer = {
        "pathogen": "Tomato Early Blight [chunk_1]",
        "confidence": 0.9,
        "verified_treatment": "Remove infected leaves [chunk_1].",
        "safe_dosages": [],
        "organic_recommendations": [],
        "preventive_measures": [],
        "disclaimer": "Confirm with your agriculture officer.",
        "is_verified": True,
    }
    answer.update(overrides)
    return json.dumps(answer)


def _configure_chain(monkeypatch, *models):
    monkeypatch.setenv("GEMINI_MODEL_CHAIN", ",".join(models))


def _chunks():
    return [("doc_1", "Tomato early blight. Remove infected leaves.", 0.9)]


def test_three_consecutive_timeouts_open_breaker():
    clock = [0.0]
    breaker = GeminiCircuitBreaker(clock=lambda: clock[0])
    for _ in range(3):
        breaker.record_failure(asyncio.TimeoutError())
    assert breaker.state == "OPEN"


def test_mixed_503_timeout_503_opens_breaker():
    clock = [0.0]
    breaker = GeminiCircuitBreaker(clock=lambda: clock[0])
    breaker.record_failure(status_code=503)
    breaker.record_failure(TimeoutError())
    breaker.record_failure(status_code=503)
    assert breaker.state == "OPEN"


def test_value_error_while_closed_resets_failure_streak():
    breaker = GeminiCircuitBreaker(clock=lambda: 0.0)
    breaker.record_failure(status_code=503)
    breaker.record_failure(ValueError("invalid response"))
    assert breaker.consecutive_failures == 0
    assert breaker.state == "CLOSED"


def test_released_half_open_probe_can_be_reacquired():
    clock = [0.0]
    breaker = GeminiCircuitBreaker(clock=lambda: clock[0])
    for _ in range(breaker.failure_threshold):
        breaker.record_failure(status_code=503)
    clock[0] = breaker.cooldown_seconds
    assert breaker.allow_request() == (True, True)
    breaker.release_probe()
    assert breaker.allow_request() == (True, True)


def test_reset_clears_open_timestamp_and_probe_flag():
    breaker = GeminiCircuitBreaker(clock=lambda: 0.0)
    for _ in range(breaker.failure_threshold):
        breaker.record_failure(status_code=503)
    breaker.probe_in_flight = True
    breaker.reset()
    assert breaker.opened_at is None
    assert breaker.probe_in_flight is False


def _set_half_open_probe(monkeypatch, model_name):
    _configure_chain(monkeypatch, model_name)
    breaker = get_circuit_breaker(model_name)
    breaker._state = "OPEN"
    breaker.opened_at = 0.0
    breaker._clock = lambda: breaker.cooldown_seconds
    return breaker


def test_half_open_probe_grounding_audit_failure_releases_probe(monkeypatch):
    model_name = "audit-probe-model"
    breaker = _set_half_open_probe(monkeypatch, model_name)

    async def mocked_generate_content(*, model, **kwargs):
        return SimpleNamespace(text=_raw_answer(pathogen="Tomato Early Blight", verified_treatment="Remove leaves."))

    monkeypatch.setattr(rag_guardrail._client.aio.models, "generate_content", mocked_generate_content)
    with pytest.raises(ValueError, match="Grounding audit failed"):
        asyncio.run(rag_guardrail.call_gemini_primary(b"", "", "prompt", _chunks(), ["doc_1"]))

    assert breaker.probe_in_flight is False


def test_half_open_probe_cancellation_releases_probe(monkeypatch):
    model_name = "cancel-probe-model"
    breaker = _set_half_open_probe(monkeypatch, model_name)

    async def mocked_generate_content(*, model, **kwargs):
        raise asyncio.CancelledError()

    monkeypatch.setattr(rag_guardrail._client.aio.models, "generate_content", mocked_generate_content)
    with pytest.raises(asyncio.CancelledError):
        asyncio.run(rag_guardrail.call_gemini_primary(b"", "", "prompt", _chunks(), ["doc_1"]))

    assert breaker.probe_in_flight is False


def test_legacy_single_model_setting_is_used_when_chain_is_unset(monkeypatch):
    monkeypatch.delenv("GEMINI_MODEL_CHAIN", raising=False)
    monkeypatch.setenv("GEMINI_MODEL", "legacy-model")

    assert rag_guardrail._configured_gemini_model_chain() == ["legacy-model"]


def test_default_model_chain_is_used_when_no_model_env_override(monkeypatch):
    monkeypatch.delenv("GEMINI_MODEL_CHAIN", raising=False)
    monkeypatch.delenv("GEMINI_MODEL", raising=False)
    monkeypatch.setattr(rag_guardrail.settings, "GEMINI_MODEL_CHAIN", DEFAULT_GEMINI_MODEL_CHAIN)

    assert rag_guardrail._configured_gemini_model_chain() == [
        "gemini-4-hydrogen",
        "gemini-3.8-flash",
        "gemini-3.5-flash-lite",
        "gemini-3.1-flash-lite",
    ]


@pytest.mark.parametrize("model", ["gemini-4-hydrogen", "gemini-3.6-flash", "gemini-3.8-flash"])
def test_newer_model_generation_config_omits_temperature(model):
    assert "temperature" not in gemini_generation_config(model, 0.2)


def test_explicit_gemini_38_model_chain_is_preserved(monkeypatch):
    _configure_chain(monkeypatch, "gemini-3.8-flash")

    assert rag_guardrail._configured_gemini_model_chain() == ["gemini-3.8-flash"]


def test_default_chain_falls_back_in_configured_order(monkeypatch):
    monkeypatch.delenv("GEMINI_MODEL_CHAIN", raising=False)
    monkeypatch.delenv("GEMINI_MODEL", raising=False)
    monkeypatch.setattr(rag_guardrail.settings, "GEMINI_MODEL_CHAIN", DEFAULT_GEMINI_MODEL_CHAIN)
    calls = []
    configs = []

    async def mocked_generate_content(*, model, **kwargs):
        calls.append(model)
        configs.append(kwargs["config"])
        if model != "gemini-3.1-flash-lite":
            raise RuntimeError("503 Service Unavailable")
        return SimpleNamespace(text=_raw_answer())

    monkeypatch.setattr(rag_guardrail._client.aio.models, "generate_content", mocked_generate_content)
    monkeypatch.setattr(rag_guardrail.quota_ledger, "record_call", lambda: None)

    result = asyncio.run(
        rag_guardrail.call_gemini_primary(b"x", "image/jpeg", "prompt", _chunks(), ["doc_1"])
    )

    assert calls == ["gemini-4-hydrogen", "gemini-3.8-flash", "gemini-3.5-flash-lite", "gemini-3.1-flash-lite"]
    assert result.transparency.model_used == "gemini-3.1-flash-lite"
    assert len(configs) == len(calls)
    for model_name, config in zip(calls, configs):
        assert config.response_mime_type == "application/json"
        if model_name in ("gemini-3.5-flash-lite", "gemini-3.1-flash-lite"):
            assert config.temperature == 0.2
        else:
            assert config.temperature is None
        assert config.thinking_config is None
        assert "thinking_config" not in config.model_fields_set


def test_first_model_503_moves_to_second_model_and_counts_each_call(monkeypatch):
    _configure_chain(monkeypatch, "model-a", "model-b")
    calls = []
    quota_calls = []

    async def mocked_generate_content(*, model, **kwargs):
        calls.append(model)
        if model == "model-a":
            raise RuntimeError("503 Service Unavailable")
        return SimpleNamespace(text=_raw_answer())

    monkeypatch.setattr(rag_guardrail._client.aio.models, "generate_content", mocked_generate_content)
    monkeypatch.setattr(rag_guardrail.quota_ledger, "record_call", lambda: quota_calls.append(1))

    result = asyncio.run(rag_guardrail.call_gemini_primary(b"x", "image/jpeg", "prompt", _chunks(), ["doc_1"]))

    assert calls == ["model-a", "model-b"]
    assert len(quota_calls) == 2
    assert result.transparency.model_used == "model-b"


def test_first_model_timeout_moves_to_second_model(monkeypatch):
    _configure_chain(monkeypatch, "slow-model", "backup-model")
    calls = []

    async def mocked_generate_content(*, model, **kwargs):
        calls.append(model)
        if model == "slow-model":
            raise asyncio.TimeoutError()
        return SimpleNamespace(text=_raw_answer())

    monkeypatch.setattr(rag_guardrail._client.aio.models, "generate_content", mocked_generate_content)
    result = asyncio.run(rag_guardrail.call_gemini_primary(b"x", "image/jpeg", "prompt", _chunks(), ["doc_1"]))

    assert calls == ["slow-model", "backup-model"]
    assert result.transparency.model_used == "backup-model"


def test_hung_first_model_keeps_budget_for_fast_fallback(monkeypatch):
    _configure_chain(monkeypatch, "slow-model", "fast-model")
    monkeypatch.setattr(rag_guardrail, "PER_MODEL_ATTEMPT_TIMEOUT_SECONDS", 0.02)
    monkeypatch.setattr(rag_guardrail, "PER_MODEL_TOTAL_BUDGET_SECONDS", 0.04)
    monkeypatch.setattr(rag_guardrail.settings, "GEMINI_MAX_RETRIES", 0)
    calls = []

    async def generate(*, model, **kwargs):
        calls.append(model)
        if model == "slow-model":
            await asyncio.sleep(0.2)
        return SimpleNamespace(text=_raw_answer())

    monkeypatch.setattr(rag_guardrail._client.aio.models, "generate_content", generate)
    result = asyncio.run(rag_guardrail.call_gemini_primary(
        b"x", "image/jpeg", "prompt", _chunks(), ["chunk_1"], max_retries=0))
    assert calls == ["slow-model", "fast-model"]
    assert result.model_used == "fast-model"


def test_all_models_fail_and_guardrail_uses_layer_three(monkeypatch):
    _configure_chain(monkeypatch, "model-a", "model-b")

    async def mocked_generate_content(*, model, **kwargs):
        raise RuntimeError("503 Service Unavailable")

    async def mocked_retrieval(*args, **kwargs):
        return _chunks()

    monkeypatch.setattr(rag_guardrail._client.aio.models, "generate_content", mocked_generate_content)
    monkeypatch.setattr(rag_guardrail, "query_extension_context_scored", mocked_retrieval)

    result = asyncio.run(
        rag_guardrail.apply_guardrail(
            image_bytes=b"photo", mime_type="image/jpeg", crop_type="Tomato", farmer_comment="early blight"
        )
    )

    assert result.served_by == "extractive_rag"


def test_one_open_model_breaker_does_not_block_another_model(monkeypatch):
    _configure_chain(monkeypatch, "tripped-model", "available-model")
    tripped = get_circuit_breaker("tripped-model")
    for _ in range(tripped.failure_threshold):
        tripped.record_failure(status_code=503)
    calls = []

    async def mocked_generate_content(*, model, **kwargs):
        calls.append(model)
        return SimpleNamespace(text=_raw_answer())

    monkeypatch.setattr(rag_guardrail._client.aio.models, "generate_content", mocked_generate_content)
    result = asyncio.run(rag_guardrail.call_gemini_primary(b"x", "image/jpeg", "prompt", _chunks(), ["doc_1"]))

    assert calls == ["available-model"]
    assert result.transparency.model_used == "available-model"


def test_all_model_attempts_stay_within_shared_layer_one_budget(monkeypatch):
    _configure_chain(monkeypatch, "model-a", "model-b", "model-c")
    budget = 0.08
    monkeypatch.setattr(rag_guardrail, "LAYER1_TOTAL_BUDGET_SECONDS", budget)
    monkeypatch.setattr(rag_guardrail, "GEMINI_TIMEOUT_SECONDS", 1.0)
    timeouts = []
    original_wait_for = asyncio.wait_for

    async def bounded_wait_for(awaitable, timeout):
        timeouts.append(timeout)
        return await original_wait_for(awaitable, timeout=timeout)

    async def slow_model(*args, **kwargs):
        await asyncio.sleep(1)
        return SimpleNamespace(text=_raw_answer())

    monkeypatch.setattr(rag_guardrail.asyncio, "wait_for", bounded_wait_for)
    monkeypatch.setattr(rag_guardrail._client.aio.models, "generate_content", slow_model)
    started = time.monotonic()
    with pytest.raises(RuntimeError):
        asyncio.run(rag_guardrail.call_gemini_primary(b"x", "image/jpeg", "prompt", _chunks(), ["doc_1"]))
    elapsed = time.monotonic() - started

    assert elapsed <= budget + 0.12
    assert timeouts
    assert all(0 < timeout <= budget for timeout in timeouts)


def test_nonfirst_model_rejects_ungrounded_chemical(monkeypatch):
    _configure_chain(monkeypatch, "model-a", "model-b")

    async def mocked_generate_content(*, model, **kwargs):
        if model == "model-a":
            raise RuntimeError("503 Service Unavailable")
        return SimpleNamespace(
            text=_raw_answer(safe_dosages=[{
                "chemical_name": "FakeChemical",
                "dosage": "5",
                "unit": "g/lit",
                "max_frequency": "Once",
                "pre_harvest_interval_days": None,
            }])
        )

    monkeypatch.setattr(rag_guardrail._client.aio.models, "generate_content", mocked_generate_content)
    with pytest.raises(ValueError, match="Grounding audit failed"):
        asyncio.run(rag_guardrail.call_gemini_primary(b"x", "image/jpeg", "prompt", _chunks(), ["chunk_1"]))
