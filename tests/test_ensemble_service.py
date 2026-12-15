"""Unit and integration tests for Phase 3.2 Task 4: Ensemble Decision Engine."""

import io
import sys
from pathlib import Path
from typing import List, Tuple

import numpy as np
import pytest

pytest.importorskip("torch")
pytest.importorskip("torchvision")
pytest.importorskip("sklearn")
pytest.importorskip("onnx")
pytest.importorskip("onnxscript")
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parent.parent
BACKEND_DIR = REPO_ROOT / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ml.export_dummy_onnx import export_dummy_onnx
from services.ensemble_service import (
    HIGH_CONFIDENCE_THRESHOLD,
    LOW_CONFIDENCE_OOD_THRESHOLD,
    OOD_ABSTAIN_LABEL,
    LocalClassifierPrediction,
    LocalONNXClassifier,
    labels_agree,
    parse_plantvillage_label,
    resolve_ensemble_decision,
    run_ensemble_diagnostic,
)
from schemas.diagnostic import SafeDosage, VerifiedDiagnosticResponse, SourceCitation


def _make_sample_llm_response(
    pathogen: str = "Early Blight (Alternaria solani)",
    confidence: float = 0.91,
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


def test_label_parsing_and_agreement_logic():
    """Verify canonical PlantVillage labels match equivalent LLM pathogen strings."""
    crop, disease = parse_plantvillage_label("Tomato___Early_blight")
    assert crop == "Tomato"
    assert disease == "Early Blight"

    assert labels_agree("Tomato___Early_blight", "Early Blight (Alternaria solani)") is True
    assert labels_agree("Tomato___Early_blight", "Tomato — Early Blight") is True
    assert labels_agree("Potato___Late_blight", "Late Blight (Phytophthora infestans)") is True
    assert labels_agree("Tomato___healthy", "Healthy Tomato Leaf") is True

    # Different diseases must not agree
    assert labels_agree("Tomato___Early_blight", "Late Blight (Phytophthora infestans)") is False
    assert labels_agree("Tomato___Early_blight", "Septoria Leaf Spot") is False
    assert labels_agree(OOD_ABSTAIN_LABEL, "Early Blight") is False


def test_decision_row1_high_confidence_agreement():
    """
    Row 1: High confidence (>= 0.85), Label X + Gemini Agrees (X)
    -> High confidence diagnosis; deliver full verified treatment and chemical dosages from RAG.
    """
    local_pred = LocalClassifierPrediction(
        label="Tomato___Early_blight",
        crop="Tomato",
        disease="Early Blight",
        confidence=0.92,
        energy_score=-8.5,
        is_ood=False,
        abstained=False,
    )
    llm_resp = _make_sample_llm_response(
        pathogen="Early Blight (Alternaria solani)",
        confidence=0.89,
    )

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


def test_decision_row2_high_confidence_disagreement():
    """
    Row 2: High confidence (>= 0.85), Label X + Gemini Disagrees (Y)
    -> Moderate confidence; report both candidate diseases, recommend expert verification,
       and prioritize the conservative/safer remedy (withhold conflicting chemical dosages).
    """
    local_pred = LocalClassifierPrediction(
        label="Tomato___Early_blight",
        crop="Tomato",
        disease="Early Blight",
        confidence=0.88,
        energy_score=-7.2,
        is_ood=False,
        abstained=False,
    )
    llm_resp = _make_sample_llm_response(
        pathogen="Late Blight (Phytophthora infestans)",
        confidence=0.90,
    )

    result = resolve_ensemble_decision(
        local_pred=local_pred,
        llm_response=llm_resp,
        crop_type="Tomato",
    )

    assert result.decision_outcome == "MODEL_DISAGREEMENT"
    assert result.models_agreed is False
    assert result.chemical_dosages_withheld is True
    # Moderate confidence
    assert LOW_CONFIDENCE_OOD_THRESHOLD <= result.response.confidence < HIGH_CONFIDENCE_THRESHOLD
    # Both candidates reported
    assert "Early Blight" in result.response.pathogen
    assert "Late Blight" in result.response.pathogen
    assert "Early Blight" in result.response.verified_treatment
    assert "Late Blight" in result.response.verified_treatment
    # Conservative remedy prioritized -> chemical dosages withheld, organic recs preserved
    assert result.response.safe_dosages == []
    assert len(result.response.organic_recommendations) >= 1
    assert any("EXPERT VERIFICATION" in p.upper() for p in result.response.preventive_measures)


def test_decision_row3_low_confidence_or_ood_abstains_and_withholds_chemicals():
    """
    Row 3: Low confidence (< 0.60) or OOD + Any Gemini output
    -> Request clearer leaf photo or symptoms; withhold chemical dosages.
    """
    local_pred = LocalClassifierPrediction(
        label=OOD_ABSTAIN_LABEL,
        crop="Unknown Crop",
        disease=OOD_ABSTAIN_LABEL,
        confidence=0.41,
        energy_score=-2.1,
        is_ood=True,
        abstained=True,
    )
    llm_resp = _make_sample_llm_response(
        pathogen="Early Blight (Alternaria solani)",
        confidence=0.95,
    )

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
    assert "withheld" in result.response.verified_treatment.lower()


def test_decision_row4_llm_unavailable_fallback_to_layer3_extractive_rag():
    """
    Row 4: Local Classifier Available + Primary LLM Unavailable / Timeout / Degraded
    -> Fall back to local label + extractive RAG template (Layer 3).
    """
    local_pred = LocalClassifierPrediction(
        label="Tomato___Early_blight",
        crop="Tomato",
        disease="Early Blight",
        confidence=0.87,
        energy_score=-7.9,
        is_ood=False,
        abstained=False,
    )
    scored_chunks: List[Tuple[str, str, float]] = [
        (
            "doc_10",
            "1. Early blight :Alternaria solani\nManagement: Spray Mancozeb 2 g/lit twice at 15 days intervals.",
            0.84,
        )
    ]

    result = resolve_ensemble_decision(
        local_pred=local_pred,
        llm_response=None,  # Simulates Gemini timeout / unavailable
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
    assert "Pre-Harvest Interval (PHI):" in result.response.verified_treatment
    assert "Source Citation:" in result.response.verified_treatment


@pytest.mark.anyio
async def test_local_onnx_classifier_and_async_coordinator(tmp_path: Path):
    """
    Verify LocalONNXClassifier runs CPU inference on a self-contained tmp_path ONNX
    artifact and coordinates async ensemble decisions deterministically.
    """
    onnx_file = tmp_path / "leaf_classifier.onnx"
    meta_file = tmp_path / "leaf_classifier_meta.json"
    indices_file = tmp_path / "class_indices.json"
    export_dummy_onnx(
        onnx_path=onnx_file,
        meta_path=meta_file,
        class_indices_path=indices_file,
    )

    clf = LocalONNXClassifier(
        onnx_path=onnx_file,
        meta_path=meta_file,
        class_indices_path=indices_file,
    )
    assert clf.is_ready() is True

    buf = io.BytesIO()
    Image.new("RGB", (256, 256), color=(60, 140, 60)).save(buf, format="JPEG")
    img_bytes = buf.getvalue()

    pred = clf.predict(img_bytes)
    assert pred.model_available is True
    assert 0.0 <= pred.confidence <= 1.0
    assert len(pred.top3_predictions) == 3
    # Minimal dummy CNN outputs near-uniform logits across 38 classes (< 0.60 threshold),
    # so OOD/low-confidence gate must trigger deterministically.
    assert pred.is_ood is True
    assert pred.abstained is True

    # The retrieval gate runs first by design, even for low-confidence/OOD local results.
    called_guardrail = False

    async def _fail_if_called(**kwargs):
        nonlocal called_guardrail
        called_guardrail = True
        return _make_sample_llm_response()

    ens_res = await run_ensemble_diagnostic(
        image_bytes=img_bytes,
        mime_type="image/jpeg",
        crop_type="Tomato",
        classifier=clf,
        guardrail_fn=_fail_if_called,
    )
    assert ens_res.decision_outcome == "LOW_CONFIDENCE_ABSTAIN"
    assert ens_res.chemical_dosages_withheld is True
    assert ens_res.response.safe_dosages == []
    assert called_guardrail is True


@pytest.mark.anyio
async def test_local_onnx_classifier_missing_model_graceful_abstention(tmp_path: Path):
    """
    Verify LocalONNXClassifier and run_ensemble_diagnostic abstain safely with
    chemical dosages withheld when no ONNX model binary is present.
    """
    clf = LocalONNXClassifier(
        onnx_path=tmp_path / "does_not_exist.onnx",
        meta_path=tmp_path / "does_not_exist_meta.json",
        class_indices_path=tmp_path / "does_not_exist_indices.json",
    )
    assert clf.is_ready() is False

    buf = io.BytesIO()
    Image.new("RGB", (256, 256), color=(60, 140, 60)).save(buf, format="JPEG")
    img_bytes = buf.getvalue()

    pred = clf.predict(img_bytes)
    assert pred.model_available is False
    assert pred.is_ood is True
    assert pred.abstained is True
    assert pred.confidence == 0.0
    assert pred.label == OOD_ABSTAIN_LABEL
    assert pred.top3_predictions == []

    called_guardrail = False

    async def _stub_guardrail(**kwargs):
        nonlocal called_guardrail
        called_guardrail = True
        return _make_sample_llm_response()

    ens_res = await run_ensemble_diagnostic(
        image_bytes=img_bytes,
        mime_type="image/jpeg",
        crop_type="Tomato",
        classifier=clf,
        guardrail_fn=_stub_guardrail,
    )
    assert called_guardrail is True
    assert ens_res.local_prediction.model_available is False
    assert ens_res.decision_outcome == "LOW_CONFIDENCE_ABSTAIN"
    assert ens_res.chemical_dosages_withheld is True
    assert ens_res.response.safe_dosages == []
    assert ens_res.response.is_refusal is True


def test_adr_001_exists_and_complete():
    """Verify docs/adr/001_ensemble_decision_logic.md exists and documents thresholds and rules."""
    adr_path = REPO_ROOT / "docs" / "adr" / "001_ensemble_decision_logic.md"
    assert adr_path.exists()
    content = adr_path.read_text(encoding="utf-8")
    for term in [
        "0.85",
        "0.60",
        "HIGH_CONFIDENCE_AGREEMENT",
        "MODEL_DISAGREEMENT",
        "LOW_CONFIDENCE_ABSTAIN",
        "LLM_UNAVAILABLE_FALLBACK",
        "Layer 3",
    ]:
        assert term in content
