"""Tests for direct Gemini to extractive RAG fallback and deadline behavior."""
import asyncio
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parent.parent
BACKEND_DIR = REPO_ROOT / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from services import rag_guardrail
from services.rag_guardrail import apply_guardrail

SAMPLE_IMAGE_BYTES = b"\xff\xd8\xff\xe0\x00\x10JFIF\x00\x01\x01\x00\x00\x01\x00\x01\x00\x00"
SAMPLE_CHUNKS = [
    (
        "doc_test_1",
        "Tomato Early Blight : Alternaria solani\nManagement: Spray Mancozeb 2 g/lit twice at 15-day intervals. Pre-harvest interval is 7 days.",
        0.88,
    )
]


def test_gemini_failure_uses_extractive_rag(monkeypatch):
    async def mock_retrieval(*args, **kwargs):
        return SAMPLE_CHUNKS

    async def failing_gemini(*args, **kwargs):
        raise RuntimeError("Gemini outage")

    monkeypatch.setattr(rag_guardrail, "query_extension_context_scored", mock_retrieval)
    monkeypatch.setattr(rag_guardrail._client.aio.models, "generate_content", failing_gemini)
    result = asyncio.run(apply_guardrail(
        image_bytes=SAMPLE_IMAGE_BYTES,
        mime_type="image/jpeg",
        crop_type="Tomato",
        farmer_comment="spots on foliage",
    ))
    assert result.served_by == "extractive_rag"
    assert result.degraded is True
    assert result.is_verified is True


def test_deadline_exhaustion_uses_extractive_rag(monkeypatch):
    async def mock_retrieval(*args, **kwargs):
        return SAMPLE_CHUNKS

    monkeypatch.setattr(rag_guardrail, "query_extension_context_scored", mock_retrieval)
    monkeypatch.setenv("FALLBACK_TOTAL_DEADLINE_SECONDS", "0")
    result = asyncio.run(apply_guardrail(
        image_bytes=SAMPLE_IMAGE_BYTES,
        mime_type="image/jpeg",
        crop_type="Tomato",
        farmer_comment="leaves curling",
    ))
    assert result.served_by == "extractive_rag"
    assert result.degraded is True
