"""
Unit tests for Task 2:
1. OLLAMA_ENABLED=false enforcement (zero network calls, instant failover to Layer 3).
2. FALLBACK_TOTAL_DEADLINE_SECONDS enforcement (combined budget across Layers 1 + 2).
"""
import asyncio
from pathlib import Path
import sys
import time
from typing import Any, Dict, List, Tuple

import httpx
import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
BACKEND_DIR = REPO_ROOT / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from services import rag_guardrail
from services.rag_guardrail import (
    FALLBACK_TOTAL_DEADLINE_SECONDS,
    OLLAMA_ENABLED,
    apply_guardrail,
    call_ollama_secondary,
)

SAMPLE_IMAGE_BYTES = b"\xff\xd8\xff\xe0\x00\x10JFIF\x00\x01\x01\x00\x00\x01\x00\x01\x00\x00"

SAMPLE_CHUNKS: List[Tuple[str, str, float]] = [
    (
        "doc_test_1",
        (
            "Tomato Early Blight : Alternaria solani\n"
            "Management: Spray Mancozeb 2 g/lit twice at 15-day intervals. Pre-harvest interval is 7 days."
        ),
        0.88,
    )
]


def test_ollama_disabled_makes_zero_network_calls_and_fails_over_to_layer3(monkeypatch):
    """When OLLAMA_ENABLED=false, call_ollama_secondary and Layer 2 must make 0 network calls."""
    monkeypatch.setattr(rag_guardrail, "OLLAMA_ENABLED", False)
    monkeypatch.setenv("OLLAMA_ENABLED", "false")

    network_call_made = False

    class ForbiddenNetworkClient:
        def __init__(self, *args, **kwargs):
            nonlocal network_call_made
            network_call_made = True
            raise AssertionError("Zero network calls allowed when OLLAMA_ENABLED=false!")

    monkeypatch.setattr(httpx, "AsyncClient", ForbiddenNetworkClient)

    # 1. Direct call to call_ollama_secondary must raise without attempting network
    with pytest.raises(RuntimeError) as exc_info:
        asyncio.run(
            call_ollama_secondary(
                prompt="test prompt",
                scored_chunks=SAMPLE_CHUNKS,
                citation_ids=["doc_test_1"],
            )
        )
    assert "disabled" in str(exc_info.value).lower()
    assert not network_call_made

    # 2. apply_guardrail with Gemini failing must skip Layer 2 and deliver Layer 3
    async def mock_retrieval(*args, **kwargs):
        return SAMPLE_CHUNKS

    async def failing_gemini(*args, **kwargs):
        raise RuntimeError("Gemini 503 Outage")

    monkeypatch.setattr(rag_guardrail, "query_extension_context_scored", mock_retrieval)
    monkeypatch.setattr(rag_guardrail._client.aio.models, "generate_content", failing_gemini)

    result = asyncio.run(
        apply_guardrail(
            image_bytes=SAMPLE_IMAGE_BYTES,
            mime_type="image/jpeg",
            crop_type="Tomato",
            farmer_comment="spots on foliage",
        )
    )

    assert not network_call_made, "Network client was instantiated even though OLLAMA_ENABLED=false"
    assert result.served_by == "extractive_rag"
    assert result.degraded is True
    assert result.is_verified is True
    assert "Disease Name:" in result.verified_treatment


def test_fallback_total_deadline_seconds_skips_layer2_when_budget_exhausted(monkeypatch):
    """When combined time across Layer 1 exhausts FALLBACK_TOTAL_DEADLINE_SECONDS,
    Layer 2 must be skipped immediately and fail over to Layer 3."""
    # Set a tight fallback deadline of 0.2 seconds
    tight_deadline = 0.2
    monkeypatch.setattr(rag_guardrail, "FALLBACK_TOTAL_DEADLINE_SECONDS", tight_deadline)
    monkeypatch.setenv("FALLBACK_TOTAL_DEADLINE_SECONDS", str(tight_deadline))
    monkeypatch.setattr(rag_guardrail, "OLLAMA_ENABLED", True)
    monkeypatch.setenv("OLLAMA_ENABLED", "true")

    layer2_called = False

    async def mock_retrieval(*args, **kwargs):
        return SAMPLE_CHUNKS

    async def slow_failing_gemini(*args, **kwargs):
        # Simulate Layer 1 taking 0.3s (exceeding the 0.2s fallback deadline)
        await asyncio.sleep(0.3)
        raise RuntimeError("Gemini timeout")

    async def mock_ollama(*args, **kwargs):
        nonlocal layer2_called
        layer2_called = True
        raise RuntimeError("Should not be called!")

    monkeypatch.setattr(rag_guardrail, "query_extension_context_scored", mock_retrieval)
    monkeypatch.setattr(rag_guardrail._client.aio.models, "generate_content", slow_failing_gemini)
    monkeypatch.setattr(rag_guardrail, "call_ollama_secondary", mock_ollama)

    start_time = time.monotonic()
    result = asyncio.run(
        apply_guardrail(
            image_bytes=SAMPLE_IMAGE_BYTES,
            mime_type="image/jpeg",
            crop_type="Tomato",
            farmer_comment="leaves curling",
        )
    )
    elapsed = time.monotonic() - start_time

    assert not layer2_called, "Layer 2 should have been skipped because fallback deadline was exhausted"
    assert result.served_by == "extractive_rag"
    assert result.degraded is True
    assert result.is_verified is True
