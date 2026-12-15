"""
Task 5 Verification Suite: Ensemble Decision Engine & ONNX Health Readiness (`tests/test_ensemble.py`).

Verifies:
- `ml/export_dummy_onnx.py` exports a valid ONNX model (`models/leaf_classifier.onnx`) and class mappings
  (`models/leaf_classifier_meta.json`, `models/class_indices.json`) that `LocalONNXClassifier` loads cleanly.
- FastAPI startup lifecycle (`lifespan`) and `/api/health` report `onnx_classifier_ready: True`.
- All four ensemble decision branches:
  1. Agreement (Local + LLM) -> `HIGH_CONFIDENCE_AGREEMENT`
  2. Disagreement (Local vs. LLM) -> `MODEL_DISAGREEMENT`
  3. Low confidence / Out-of-Distribution abstention -> `LOW_CONFIDENCE_ABSTAIN`
  4. LLM failure failover to Local + Layer 3 Extractive RAG -> `LLM_UNAVAILABLE_FALLBACK`
"""

import io
import sys
from pathlib import Path
from typing import List, Tuple

import pytest

pytest.importorskip("torch")
pytest.importorskip("torchvision")
pytest.importorskip("sklearn")
pytest.importorskip("onnx")
pytest.importorskip("onnxscript")
from fastapi.testclient import TestClient
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parent.parent
BACKEND_DIR = REPO_ROOT / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from main import app
from ml.export_dummy_onnx import export_dummy_onnx
from schemas.diagnostic import SafeDosage, VerifiedDiagnosticResponse, SourceCitation
from services.ensemble_service import (
    HIGH_CONFIDENCE_THRESHOLD,
    LOW_CONFIDENCE_OOD_THRESHOLD,
    OOD_ABSTAIN_LABEL,
    LocalClassifierPrediction,
    LocalONNXClassifier,
    resolve_ensemble_decision,
    run_ensemble_diagnostic,
)


@pytest.fixture(autouse=True)
def isolate_retrieval_warmup(monkeypatch):
    monkeypatch.setattr("main.load_retrieval_resources", lambda: None)


def _build_llm_response(
    pathogen: str = "Early Blight (Alternaria solani)",
    confidence: float = 0.92,
    served_by: str = "gemini",
    degraded: bool = False,
    is_refusal: bool = False,
) -> VerifiedDiagnosticResponse:
    return VerifiedDiagnosticResponse(
        pathogen=pathogen,
        confidence=confidence,
        verified_treatment="Spray Mancozeb 2 g/lit twice at 15-day intervals [doc_10].",
        safe_dosages=[
            SafeDosage(
                chemical_name="Mancozeb",
                dosage="2",
                unit="g/lit",
                max_frequency="Twice at 15-day intervals",
                pre_harvest_interval_days=None,
            )
        ],
        organic_recommendations=["Apply Pseudomonas fluorescens @ 0.2% foliar spray [doc_10]."],
        preventive_measures=["Remove infected lower leaves and maintain crop rotation."],
        disclaimer="Verified against TNAU Horticultural Manual [doc_10].",
        is_verified=True,
        served_by=served_by,  # type: ignore[arg-type]
        degraded=degraded,
        is_refusal=is_refusal,
        citations=[SourceCitation(chunk_id="doc_10", doc_id="doc_10", snippet="Spray Mancozeb 2 g/lit twice at 15-day intervals.", score=0.9)],
    )


def test_dummy_onnx_export_and_health_readiness(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """
    Verify `ml/export_dummy_onnx.py` generates a valid ONNX model + class mappings
    and FastAPI `/api/health` + startup lifecycle confirm `onnx_classifier_ready: True`
    using the temporary `tmp_path` artifact (independent of repo `models/leaf_classifier.onnx`).
    """
    import main as main_mod
    import services.ensemble_service as ens_mod

    onnx_file = tmp_path / "leaf_classifier.onnx"
    meta_file = tmp_path / "leaf_classifier_meta.json"
    indices_file = tmp_path / "class_indices.json"

    res = export_dummy_onnx(
        onnx_path=onnx_file,
        meta_path=meta_file,
        class_indices_path=indices_file,
    )
    assert onnx_file.exists()
    assert meta_file.exists()
    assert indices_file.exists()
    assert res["model_ready"] == "True"

    clf = LocalONNXClassifier(
        onnx_path=onnx_file,
        meta_path=meta_file,
        class_indices_path=indices_file,
    )
    assert clf.is_ready() is True

    monkeypatch.setattr(ens_mod, "_default_classifier", clf)
    monkeypatch.setattr(ens_mod, "get_local_classifier", lambda: clf)
    monkeypatch.setattr(main_mod, "get_local_classifier", lambda: clf)

    with TestClient(app) as client:
        resp = client.get("/api/health")
        assert resp.status_code == 200
        body = resp.json()
        assert body["status"] == "healthy"
        assert body["onnx_classifier_ready"] is True
        assert getattr(app.state, "onnx_classifier_ready", False) is True


def test_health_readiness_when_onnx_model_missing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Verify `/api/health` reports `onnx_classifier_ready: False` cleanly when no ONNX model exists."""
    import main as main_mod
    import services.ensemble_service as ens_mod

    missing_clf = LocalONNXClassifier(
        onnx_path=tmp_path / "missing_leaf_classifier.onnx",
        meta_path=tmp_path / "missing_meta.json",
        class_indices_path=tmp_path / "missing_class_indices.json",
    )
    assert missing_clf.is_ready() is False

    monkeypatch.setattr(ens_mod, "_default_classifier", missing_clf)
    monkeypatch.setattr(ens_mod, "get_local_classifier", lambda: missing_clf)
    monkeypatch.setattr(main_mod, "get_local_classifier", lambda: missing_clf)

    with TestClient(app) as client:
        resp = client.get("/api/health")
        assert resp.status_code == 200
        body = resp.json()
        assert body["status"] == "healthy"
        assert body["onnx_classifier_ready"] is False
        assert getattr(app.state, "onnx_classifier_ready", True) is False


def test_branch_1_agreement_local_and_llm():
    """
    Branch 1: High confidence (>= 0.85), Label X + Primary LLM Agrees (X)
    -> High confidence diagnosis; deliver full verified treatment and chemical dosages from RAG.
    """
    local_pred = LocalClassifierPrediction(
        label="Tomato___Early_blight",
        crop="Tomato",
        disease="Early Blight",
        confidence=0.93,
        energy_score=-8.4,
        is_ood=False,
        abstained=False,
    )
    llm_resp = _build_llm_response(pathogen="Early Blight (Alternaria solani)", confidence=0.90)

    result = resolve_ensemble_decision(
        local_pred=local_pred,
        llm_response=llm_resp,
        crop_type="Tomato",
    )

    assert result.decision_outcome == "HIGH_CONFIDENCE_AGREEMENT"
    assert result.models_agreed is True
    assert result.chemical_dosages_withheld is False
    assert result.response.confidence >= HIGH_CONFIDENCE_THRESHOLD
    assert len(result.response.safe_dosages) == 1
    assert result.response.safe_dosages[0].chemical_name == "Mancozeb"


def test_branch_2_disagreement_local_vs_llm():
    """
    Branch 2: High confidence (>= 0.85), Label X + Primary LLM Disagrees (Y)
    -> Moderate confidence; report both candidate diseases, recommend expert verification,
       and prioritize the conservative/safer remedy (withholding chemical dosages).
    """
    local_pred = LocalClassifierPrediction(
        label="Tomato___Early_blight",
        crop="Tomato",
        disease="Early Blight",
        confidence=0.89,
        energy_score=-7.5,
        is_ood=False,
        abstained=False,
    )
    llm_resp = _build_llm_response(pathogen="Late Blight (Phytophthora infestans)", confidence=0.91)

    result = resolve_ensemble_decision(
        local_pred=local_pred,
        llm_response=llm_resp,
        crop_type="Tomato",
    )

    assert result.decision_outcome == "MODEL_DISAGREEMENT"
    assert result.models_agreed is False
    assert result.chemical_dosages_withheld is True
    assert LOW_CONFIDENCE_OOD_THRESHOLD <= result.response.confidence < HIGH_CONFIDENCE_THRESHOLD
    assert "Early Blight" in result.response.pathogen
    assert "Late Blight" in result.response.pathogen
    assert result.response.safe_dosages == []
    assert len(result.response.organic_recommendations) >= 1


def test_branch_3_low_confidence_or_ood_abstention():
    """
    Branch 3: Low confidence (< 0.60) or OOD + Any LLM output
    -> Request clearer leaf photo or symptoms; withhold chemical dosages.
    """
    local_pred = LocalClassifierPrediction(
        label=OOD_ABSTAIN_LABEL,
        crop="Unknown Crop",
        disease=OOD_ABSTAIN_LABEL,
        confidence=0.38,
        energy_score=-1.9,
        is_ood=True,
        abstained=True,
    )
    llm_resp = _build_llm_response(pathogen="Early Blight (Alternaria solani)", confidence=0.95)

    result = resolve_ensemble_decision(
        local_pred=local_pred,
        llm_response=llm_resp,
        crop_type="Tomato",
    )

    assert result.decision_outcome == "LOW_CONFIDENCE_ABSTAIN"
    assert result.chemical_dosages_withheld is True
    assert result.response.safe_dosages == []
    assert result.response.is_refusal is True
    assert result.response.degraded is True
    assert "clearer" in result.response.verified_treatment.lower()


@pytest.mark.anyio
async def test_branch_4_guardrail_extracts_and_preserves_disease(monkeypatch):
    """
    Branch 4: Local Classifier Available + Primary LLM Unavailable / Timeout / Degraded
    -> Fall back to local label + extractive RAG template (Layer 3).
    """
    scored_chunks: List[Tuple[str, str, float]] = [
        (
            "doc_10",
            "1. Early blight :Alternaria solani\nManagement: Spray Mancozeb 2 g/lit twice at 15 days intervals.",
            0.86,
        )
    ]

    # Unit check on resolve_ensemble_decision
    local_pred = LocalClassifierPrediction(
        label="Tomato___Early_blight",
        crop="Tomato",
        disease="Early Blight",
        confidence=0.88,
        energy_score=-8.0,
        is_ood=False,
        abstained=False,
    )
    result = resolve_ensemble_decision(
        local_pred=local_pred,
        llm_response=None,
        crop_type="Tomato",
        scored_chunks=scored_chunks,
    )
    assert result.decision_outcome == "LLM_UNAVAILABLE_FALLBACK"
    assert result.response.served_by == "extractive_rag"
    assert result.response.degraded is True
    assert result.response.is_refusal is False
    assert "Early Blight" in result.response.pathogen
    assert "Disease Name:" in result.response.verified_treatment
    assert "Treatment & Dosage:" in result.response.verified_treatment

    # End-to-end coordinator preserves an extractive answer returned by the guardrail.
    class _StubHighConfClassifier(LocalONNXClassifier):
        def predict(self, image_bytes: bytes, temperature: float = 1.0) -> LocalClassifierPrediction:
            return local_pred

    from services.rag_guardrail import build_extractive_rag_answer

    extractive_response = build_extractive_rag_answer(
        crop_type="Tomato", farmer_comment="early blight", scored_chunks=scored_chunks
    )
    extractive_response.fallback_used = True

    async def _extractive_guardrail(**kwargs):
        return extractive_response

    buf = io.BytesIO()
    Image.new("RGB", (224, 224), color=(50, 150, 50)).save(buf, format="JPEG")

    async_res = await run_ensemble_diagnostic(
        image_bytes=buf.getvalue(),
        mime_type="image/jpeg",
        crop_type="Tomato",
        classifier=_StubHighConfClassifier(),
        guardrail_fn=_extractive_guardrail,
    )
    assert async_res.decision_outcome == "LLM_UNAVAILABLE_FALLBACK"
    assert async_res.response.served_by == "extractive_rag"
    assert async_res.response.fallback_used is True
    assert async_res.response.degraded is True
    assert "early blight" in async_res.response.pathogen.lower()


@pytest.mark.anyio
async def test_guardrail_timeout_returns_refusal_without_local_label():
    local_pred = LocalClassifierPrediction(
        label="Tomato___Early_blight", crop="Tomato", disease="Early Blight",
        confidence=0.91, energy_score=-8.0, is_ood=False, abstained=False,
    )

    class StubClassifier:
        def predict(self, image_bytes):
            return local_pred

    async def timeout_guardrail(**kwargs):
        raise TimeoutError("retrieval gate timeout")

    from services.ensemble_service import run_ensemble_diagnostic

    result = await run_ensemble_diagnostic(
        image_bytes=b"image", mime_type="image/jpeg", crop_type="Tomato",
        classifier=StubClassifier(), guardrail_fn=timeout_guardrail,
    )
    assert result.response.served_by == "refusal"
    assert result.response.is_refusal is True
    assert result.chemical_dosages_withheld is True
    assert result.response.safe_dosages == []
    assert result.local_prediction == local_pred
    assert result.response.pathogen != local_pred.disease
