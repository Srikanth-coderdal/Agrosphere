import asyncio
import json

import pytest

from services import rag_guardrail as guardrail
from services import extension_db


CHUNKS = [("doc_1", "Spray mancozeb 2.5 g per litre. " + "Manual evidence. " * 30, 0.87654321)]


def test_raw_logits_preserved_without_changing_ranking_or_thresholds(monkeypatch):
    class Reranker:
        def predict(self, pairs):
            return [-2.5, 3.125]

    monkeypatch.setattr(extension_db, "_get_reranker", lambda: Reranker())
    chunks = asyncio.run(extension_db.rerank_chunks(
        "Tomato", ["doc_1", "doc_2"], ["First evidence", "Second evidence"],
    ))
    assert [chunk[0] for chunk in chunks] == ["doc_2", "doc_1"]
    assert float(chunks[0][2]) == extension_db._sigmoid(3.125)
    assert chunks[0][2] >= guardrail.REFUSAL_THRESHOLD
    assert chunks[1][2] < guardrail.REFUSAL_THRESHOLD
    result = grounded(chunks=chunks)
    assert [chunk.score for chunk in result.transparency.chunks] == [3.125, -2.5]
    cached = guardrail._clone_as_cached_response(result.model_dump())
    assert cached.transparency.chunks[0].score == 3.125


def grounded(layer="gemini", dosages=None, chunks=CHUNKS):
    return guardrail._sanitize_and_ground_llm_result(
        {"pathogen": "Test condition", "verified_treatment": "Follow the manual.",
         "safe_dosages": dosages or []},
        chunks, [c[0] for c in chunks], None, layer, layer != "gemini",
    )


@pytest.mark.parametrize("layer", ["gemini", "secondary_local", "extractive_rag", "refusal", "cache"])
def test_transparency_present_in_every_layer(layer):
    if layer == "extractive_rag":
        result = guardrail.build_extractive_rag_answer("Tomato", None, CHUNKS)
    elif layer == "refusal":
        result = guardrail.build_honest_refusal("Tomato", scored_chunks=CHUNKS)
    elif layer == "cache":
        original = grounded()
        result = guardrail._clone_as_cached_response(original.model_dump())
        assert original.transparency.served_by == "gemini"
    else:
        result = grounded(layer)
    data = result.model_dump()["transparency"]
    assert data["served_by"] == result.served_by == layer
    assert data["chunks"][0]["id"] == "doc_1"
    assert data["chunks"][0]["score"] == CHUNKS[0][2]
    assert data["chunks"][0]["snippet"] == CHUNKS[0][1][:160]
    assert all(len(chunk["snippet"]) <= 160 for chunk in data["chunks"])


def test_actions_report_actual_grounding_and_survive_cache():
    result = grounded(dosages=[
        {"chemical_name": "mancozeb", "dosage": "99"},
        {"chemical_name": "unsupported", "dosage": "1"},
        {"chemical_name": "another unsupported", "dosage": "1"},
    ])
    assert result.transparency.chemicals_stripped == 2
    assert result.transparency.dosages_replaced is True
    assert len(result.safe_dosages) == 1
    assert "confirm with your local agriculture officer" in result.safe_dosages[0].dosage
    cached = guardrail._clone_as_cached_response(result.model_dump())
    assert cached.transparency.chemicals_stripped == 2
    assert cached.transparency.dosages_replaced is True
    unchanged = grounded(dosages=[{"chemical_name": "mancozeb", "dosage": "2.5"}])
    assert unchanged.safe_dosages[0].dosage == "2.5"
    assert unchanged.transparency.chemicals_stripped == 0
    assert unchanged.transparency.dosages_replaced is False


@pytest.mark.parametrize("sensitive", [
    "api_key=synthetic-placeholder",
    '"api_key": "synthetic-placeholder"',
    "Authorization: Bearer synthetic-placeholder",
    "Bearer synthetic-placeholder",
    "AIza" + "synthetic" * 5,
    "sk-" + "synthetic" * 5,
    r"C:\private\manual.pdf",
    "/private/manual.pdf",
    r"\\server\private\manual.pdf",
    "backend/data/manual.pdf",
    "../private/manual.pdf",
    "file:///private/manual.pdf",
])
def test_public_provenance_redacts_credentials_and_paths(sensitive):
    # Synthetic markers only; never read credentials or local source documents.
    result = grounded(chunks=[(sensitive, "Evidence " + sensitive, 0.75)])
    public = json.dumps(result.transparency.model_dump())
    assert sensitive not in public
    assert "synthetic" not in public
    assert "manual.pdf" not in public
    assert "[redacted]" in public


@pytest.mark.parametrize("assignment", [
    "GEMINI_API_KEY=synthetic-placeholder",
    '"SERVICE_API_KEY": "synthetic-placeholder"',
    "export APP_ACCESS_TOKEN = synthetic-placeholder",
    "client-secret: synthetic-placeholder",
    "SERVICE.AUTHORIZATION: synthetic-placeholder",
])
def test_prefixed_credentials_are_redacted_from_ids_and_snippets(assignment):
    result = grounded(chunks=[(assignment, "Evidence\n" + assignment, 0.75)])
    chunk = result.transparency.chunks[0]
    assert chunk.id == "[redacted]"
    assert chunk.snippet == "Evidence\n[redacted]"


@pytest.mark.parametrize("dose", [
    "2.5 g/litre", "2g/l", "5 ml/L", "5 ml / litre", "2 g/kg",
    "1 kg/ha", "1 kg/acre", "2 mg/liter", "2 g/litres", "2 g/liters",
])
def test_dosage_units_are_preserved_in_public_evidence(dose):
    text = f"Apply {dose}. Follow the manual."
    result = grounded(chunks=[("doc_1", text, 0.75)])
    assert result.transparency.chunks[0].snippet == text


@pytest.mark.parametrize("path", [
    "/private/manual.pdf", r"C:\private\manual.pdf", "backend/data/manual.pdf",
    "../g/litre", "g/litre/manual.pdf", "private/g/litre", "g/litre.txt",
])
def test_preserving_units_does_not_exempt_paths(path):
    result = grounded(chunks=[("doc_1", f"Apply 2 g/litre. Source: {path}", 0.75)])
    assert result.transparency.chunks[0].snippet == "Apply 2 g/litre. Source: [redacted]"


@pytest.mark.parametrize("chunks", [[], [("doc_low", "Weak evidence", 0.1)]])
def test_refusal_keeps_retrieved_evidence(monkeypatch, chunks):
    async def retrieve(*args, **kwargs):
        return chunks
    monkeypatch.setattr(guardrail, "query_extension_context_scored", retrieve)
    result = asyncio.run(guardrail.apply_guardrail(
        image_bytes=b"", mime_type="image/jpeg", crop_type="Tomato", language="en",
    ))
    assert result.is_refusal
    assert result.transparency.served_by == "refusal"
    assert len(result.transparency.chunks) == len(chunks)
    assert result.transparency.chemicals_stripped == 0
    assert result.transparency.dosages_replaced is False
