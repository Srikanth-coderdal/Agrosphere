"""End-to-end retrieval gate, grounded synthesis, and extractive fallback contract."""
import asyncio
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))
from services import extension_db, rag_guardrail


def test_tamil_normalization_and_deterministic_provenance(monkeypatch):
    info = extension_db.normalize_query("தக்காளி இலை நோய்")
    assert info["original_query"] == "தக்காளி இலை நோய்"
    assert info["response_language"] == "ta"
    assert "tomato" in info["normalized_query"]

    seen = []

    class Collection:
        def count(self):
            return 2

        def get(self, ids):
            return {"ids": ids, "documents": ["Tomato leaf blight", "Tomato spray dosage"],
                    "metadatas": [{"source": "data/pdfs/TNAU Major Diseases of Horticultural Crops Book.pdf", "page": 4},
                                  {"source": "data/pdfs/AGRICULTURE.pdf", "page": 9}]}

    def hybrid(query, **kwargs):
        seen.append(query)
        return ["doc_a", "doc_b"]

    async def rerank(query, ids, texts, final_k):
        seen.append(query)
        return [(ids[0], texts[0], 0.9), (ids[1], texts[1], 0.7)]

    monkeypatch.setattr(extension_db, "get_chroma_collection", lambda: Collection())
    monkeypatch.setattr(extension_db, "hybrid_retrieval", hybrid)
    monkeypatch.setattr(extension_db, "rerank_chunks", rerank)
    chunks = asyncio.run(extension_db.query_extension_context_scored("தக்காளி இலை நோய்"))
    assert seen == [info["normalized_query"]] * 2
    assert [chunk.chunk_id for chunk in chunks] == ["chunk_1", "chunk_2"]
    assert chunks[0].doc_id == "doc_a"
    assert chunks[0].source_pdf == "TNAU Major Diseases of Horticultural Crops Book.pdf"
    assert chunks[0].page == 5


@pytest.fixture
def gated_pipeline(monkeypatch):
    monkeypatch.setenv("GEMINI_MODEL_CHAIN", "four-stage-test-model")
    rag_guardrail.get_circuit_breaker("four-stage-test-model").reset()
    monkeypatch.setattr(rag_guardrail.quota_ledger, "should_divert_non_essential", lambda: False)
    monkeypatch.setattr(rag_guardrail.quota_ledger, "is_quota_exhausted", lambda: False)
    monkeypatch.setattr(rag_guardrail.quota_ledger, "record_call", lambda: None)
    monkeypatch.setattr(rag_guardrail.settings, "GEMINI_MAX_RETRIES", 0)
    return monkeypatch


def _run(comment="tomato blight", language="en"):
    return asyncio.run(rag_guardrail.apply_guardrail(
        image_bytes=b"photo", mime_type="image/jpeg", crop_type="Tomato",
        farmer_comment=comment, language=language))


def test_subthreshold_refusal_never_calls_gemini(gated_pipeline):
    async def retrieve(*args, **kwargs):
        return [("doc_a", "Tomato blight reference", rag_guardrail.REFUSAL_THRESHOLD - 0.01)]

    calls = []

    async def gemini(**kwargs):
        calls.append(kwargs)
        raise AssertionError("Gemini called before retrieval gate")

    gated_pipeline.setattr(rag_guardrail, "query_extension_context_scored", retrieve)
    gated_pipeline.setattr(rag_guardrail._client.aio.models, "generate_content", gemini)
    result = _run(comment="தக்காளி இலை நோய்")
    assert result.is_refusal and result.pipeline_stage == "refusal_gate"
    assert result.response_language == "ta"
    assert result.citations == [] and result.fallback_used is False
    assert calls == []


def test_image_only_scan_extracts_observations_then_retrieves_and_synthesizes(gated_pipeline):
    calls = []
    chunk = extension_db.ScoredChunk("doc_a", "Tomato late blight brown lesions on leaves.", 0.9,
                                      chunk_id="chunk_1", source_pdf="AGRICULTURE.pdf", page=8)

    async def observations(image_bytes, mime_type):
        calls.append((image_bytes, mime_type))
        return "Tomato", "brown late blight lesions on leaves"

    async def retrieve(crop, farmer_comment=None, n_results=5):
        calls.append((crop, farmer_comment))
        return [chunk]

    async def synthesize(**kwargs):
        return SimpleNamespace(text=json.dumps({
            "pathogen": "Tomato late blight [chunk_1]", "confidence": 0.9,
            "verified_treatment": "Brown lesions are visible [chunk_1].",
            "safe_dosages": [], "organic_recommendations": [],
            "preventive_measures": [], "disclaimer": "Reference only.", "is_verified": True}))

    gated_pipeline.setattr(rag_guardrail, "extract_visual_observations", observations)
    gated_pipeline.setattr(rag_guardrail, "query_extension_context_scored", retrieve)
    gated_pipeline.setattr(rag_guardrail._client.aio.models, "generate_content", synthesize)
    result = asyncio.run(rag_guardrail.apply_guardrail(
        image_bytes=b"leaf-image", mime_type="image/jpeg", crop_type="Unknown", farmer_comment=""))
    assert calls == [(b"leaf-image", "image/jpeg"),
                     ("Tomato", "brown late blight lesions on leaves")]
    assert result.served_by == "gemini" and result.guardrail_passed is True
    assert result.citations[0].chunk_id == "chunk_1"


def test_image_only_high_score_uses_visual_symptoms_for_stage_two(gated_pipeline):
    chunk = extension_db.ScoredChunk("doc_a", "Tomato dark brown leaf lesions, late blight.", 0.97,
                                      chunk_id="chunk_1", source_pdf="AGRICULTURE.pdf", page=10)
    async def observations(image_bytes, mime_type):
        return "Tomato", "dark brown leaf lesions"
    async def retrieve(crop, farmer_comment=None, n_results=5):
        assert crop == "Tomato"
        assert farmer_comment == "dark brown leaf lesions"
        return [chunk]
    async def synthesis(**kwargs):
        return SimpleNamespace(text=json.dumps({
            "pathogen": "Tomato leaf lesions [chunk_1]", "confidence": 0.97,
            "verified_treatment": "The chunk reports dark brown leaf lesions [chunk_1].",
            "safe_dosages": [], "organic_recommendations": [], "preventive_measures": [],
            "disclaimer": "Reference only.", "is_verified": True}))
    gated_pipeline.setattr(rag_guardrail, "extract_visual_observations", observations)
    gated_pipeline.setattr(rag_guardrail, "query_extension_context_scored", retrieve)
    gated_pipeline.setattr(rag_guardrail._client.aio.models, "generate_content", synthesis)
    result = asyncio.run(rag_guardrail.apply_guardrail(
        image_bytes=b"leaf", mime_type="image/jpeg", crop_type="Unknown", farmer_comment=""))
    assert result.served_by != "refusal"
    assert result.stage_reached in {"grounding_audit", "extractive_fallback"}
    assert result.stage_reached == "grounding_audit"


def test_grounded_gemini_receives_provenance_and_keeps_citation(gated_pipeline):
    chunk = extension_db.ScoredChunk("doc_a", "Tomato blight: Remove infected leaves.", 0.9,
                                      chunk_id="chunk_1", source_pdf="AGRICULTURE.pdf", page=7)

    async def retrieve(*args, **kwargs):
        return [chunk]

    prompts = []

    async def gemini(**kwargs):
        prompts.append(kwargs["contents"][-1])
        return SimpleNamespace(text=json.dumps({
            "pathogen": "Tomato blight [chunk_1]", "confidence": 0.9,
            "verified_treatment": "Remove infected leaves [chunk_1].",
            "safe_dosages": [], "organic_recommendations": [],
            "preventive_measures": [], "disclaimer": "Reference only.", "is_verified": True}))

    gated_pipeline.setattr(rag_guardrail, "query_extension_context_scored", retrieve)
    gated_pipeline.setattr(rag_guardrail._client.aio.models, "generate_content", gemini)
    result = _run()
    assert result.served_by == "gemini" and result.guardrail_passed
    assert "[chunk_1 | source: AGRICULTURE.pdf | page: 7]" in prompts[0]
    assert result.citations[0].source_pdf == "AGRICULTURE.pdf"
    assert "[chunk_1]" in result.verified_treatment


def test_scientific_abbreviations_and_paragraph_citations_pass(gated_pipeline):
    chunk = extension_db.ScoredChunk(
        "doc_a", "Alternaria solani causes tomato blight; Mancozeb 2.5 g/lit.", 0.9,
        chunk_id="chunk_1", source_pdf="AGRICULTURE.pdf", page=7)

    async def retrieve(*args, **kwargs):
        return [chunk]

    async def gemini(**kwargs):
        return SimpleNamespace(text=json.dumps({
            "pathogen": "A. solani [chunk_1]",
            "confidence": 0.9,
            "verified_treatment": "Alternaria solani (e.g. A. solani) is present. Apply Mancozeb 2.5 g/lit. [chunk_1]",
            "safe_dosages": [], "organic_recommendations": [],
            "preventive_measures": [], "disclaimer": "Reference only.", "is_verified": True}))

    gated_pipeline.setattr(rag_guardrail, "query_extension_context_scored", retrieve)
    gated_pipeline.setattr(rag_guardrail._client.aio.models, "generate_content", gemini)
    result = _run()
    assert result.served_by == "gemini" and result.guardrail_passed is True


def test_missing_citations_and_ungrounded_dosage_fail_audit():
    chunk = extension_db.ScoredChunk("doc_a", "Alternaria solani; Mancozeb 2.5 g/lit.", 0.9,
                                      chunk_id="chunk_1")
    base = {"pathogen": "A. solani [chunk_1]", "verified_treatment": "Apply Mancozeb 2.5 g/lit. [chunk_1]",
            "safe_dosages": [], "organic_recommendations": [], "preventive_measures": []}
    missing = {**base, "verified_treatment": "Apply Mancozeb 2.5 g/lit."}
    with pytest.raises(ValueError, match="citation"):
        rag_guardrail._audit_generation(missing, [chunk])
    ungrounded = {**base, "verified_treatment": "Apply Mancozeb 9 ml/lit. [chunk_1]"}
    with pytest.raises(ValueError, match="dosage"):
        rag_guardrail._audit_generation(ungrounded, [chunk])


def test_extractive_fallback_selects_disease_heading_matching_farmer_query():
    chunks = [
        ("doc_early", "1. Early blight : Alternaria solani\nManagement: Early management.", 0.92),
        ("doc_late", "2. Late blight : Phytophthora infestans\nManagement: Late management.", 0.88),
    ]
    response = rag_guardrail.build_extractive_rag_answer(
        crop_type="Tomato", farmer_comment="Please advise about late blight", scored_chunks=chunks)
    assert "late blight (phytophthora infestans)" in response.pathogen.lower()
    assert response.citations[0].doc_id == "doc_late"


@pytest.mark.parametrize("failure", ["fabricated_dosage", "timeout"])
def test_generation_failure_uses_verified_excerpts(gated_pipeline, failure):
    chunk = extension_db.ScoredChunk("doc_a", "Tomato blight. Remove infected leaves.", 0.9,
                                      chunk_id="chunk_1", source_pdf="AGRICULTURE.pdf", page=7)

    async def retrieve(*args, **kwargs):
        return [chunk]

    async def gemini(**kwargs):
        if failure == "timeout":
            raise asyncio.TimeoutError()
        return SimpleNamespace(text=json.dumps({
            "pathogen": "Tomato blight [chunk_1]", "confidence": 0.9,
            "verified_treatment": "Spray imaginary chemical 5 ml/l [chunk_1].",
            "safe_dosages": [], "organic_recommendations": [],
            "preventive_measures": [], "disclaimer": "Reference only.", "is_verified": True}))

    gated_pipeline.setattr(rag_guardrail, "query_extension_context_scored", retrieve)
    gated_pipeline.setattr(rag_guardrail._client.aio.models, "generate_content", gemini)
    result = _run()
    assert result.generation_mode == "extractive_fallback"
    assert result.fallback_used and not result.guardrail_passed
    assert result.citations[0].source_pdf == "AGRICULTURE.pdf"
    assert "page: 7" in result.verified_treatment
    assert "imaginary chemical" not in result.verified_treatment
