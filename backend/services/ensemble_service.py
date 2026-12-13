"""
Phase 3.2 — Task 4: Ensemble Decision Engine (backend/services/ensemble_service.py)

Combines predictions from the local ONNX leaf disease classifier (`models/leaf_classifier.onnx`)
and the cloud multimodal LLM (Gemini 3.6 Flash + ChromaDB/BM25 RAG Guardrail) according
to the AgroSphere Ensemble Decision Table (documented in `docs/adr/001_ensemble_decision_logic.md`):

+-----------------------------------+-------------------------------+-------------------------------------------------------------------+
| Local ONNX Classifier             | Primary LLM (Gemini)          | System Output / Decision                                          |
+===================================+===============================+===================================================================+
| High confidence (>= 0.85), Label X| Agrees (X)                    | High confidence diagnosis; deliver full verified treatment (RAG)  |
+-----------------------------------+-------------------------------+-------------------------------------------------------------------+
| High confidence (>= 0.85), Label X| Disagrees (Y)                 | Moderate confidence; report both candidate diseases, recommend    |
|                                   |                               | expert verification, and prioritize the conservative/safer remedy |
+-----------------------------------+-------------------------------+-------------------------------------------------------------------+
| Low confidence (< 0.60) or OOD    | Any                           | Request clearer leaf photo or symptoms; withhold chemical dosages |
+-----------------------------------+-------------------------------+-------------------------------------------------------------------+
| Available (>= 0.60, Label X)      | Unavailable / Timeout /       | Fall back to local label + extractive RAG template (Layer 3)      |
|                                   | Degraded                      |                                                                   |
+-----------------------------------+-------------------------------+-------------------------------------------------------------------+
"""

from __future__ import annotations

import io
import json
import logging
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Literal, Optional, Sequence, Tuple

import numpy as np
from PIL import Image

from schemas.diagnostic import (
    SafeDosage,
    VerifiedDiagnosticResponse,
    WeatherSummary,
)
from services.extension_db import query_extension_context_scored
from services.rag_guardrail import (
    KISAN_CALL_CENTRE_NUMBER,
    apply_guardrail,
    build_extractive_rag_answer,
    build_honest_refusal,
)

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Thresholds & Constants (ADR-001)
# ---------------------------------------------------------------------------
HIGH_CONFIDENCE_THRESHOLD: float = 0.85
LOW_CONFIDENCE_OOD_THRESHOLD: float = 0.60
MODERATE_DISAGREEMENT_CONFIDENCE: float = 0.65
OOD_ABSTAIN_LABEL: str = "Uncertain / Non-plant leaf"

PLANTVILLAGE_CLASSES: List[str] = [
    "Apple___Apple_scab",
    "Apple___Black_rot",
    "Apple___Cedar_apple_rust",
    "Apple___healthy",
    "Blueberry___healthy",
    "Cherry_(including_sour)___Powdery_mildew",
    "Cherry_(including_sour)___healthy",
    "Corn_(maize)___Cercospora_leaf_spot_Gray_leaf_spot",
    "Corn_(maize)___Common_rust_",
    "Corn_(maize)___Northern_Leaf_Blight",
    "Corn_(maize)___healthy",
    "Grape___Black_rot",
    "Grape___Esca_(Black_Measles)",
    "Grape___Leaf_blight_(Isariopsis_Leaf_Spot)",
    "Grape___healthy",
    "Orange___Haunglongbing_(Citrus_greening)",
    "Peach___Bacterial_spot",
    "Peach___healthy",
    "Pepper,_bell___Bacterial_spot",
    "Pepper,_bell___healthy",
    "Potato___Early_blight",
    "Potato___Late_blight",
    "Potato___healthy",
    "Raspberry___healthy",
    "Soybean___healthy",
    "Squash___Powdery_mildew",
    "Strawberry___Leaf_scorch",
    "Strawberry___healthy",
    "Tomato___Bacterial_spot",
    "Tomato___Early_blight",
    "Tomato___Late_blight",
    "Tomato___Leaf_Mold",
    "Tomato___Septoria_leaf_spot",
    "Tomato___Spider_mites_Two-spotted_spider_mite",
    "Tomato___Target_Spot",
    "Tomato___Tomato_Yellow_Leaf_Curl_Virus",
    "Tomato___Tomato_mosaic_virus",
    "Tomato___healthy",
]

IMAGENET_MEAN_NP = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(1, 3, 1, 1)
IMAGENET_STD_NP = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(1, 3, 1, 1)
DEFAULT_IMAGE_SIZE: int = 224

_REPO_ROOT = Path(__file__).resolve().parent.parent.parent
DEFAULT_ONNX_MODEL_PATH: Path = _REPO_ROOT / "models" / "leaf_classifier.onnx"
DEFAULT_ONNX_META_PATH: Path = _REPO_ROOT / "models" / "leaf_classifier_meta.json"

EnsembleDecisionOutcome = Literal[
    "HIGH_CONFIDENCE_AGREEMENT",
    "MODERATE_CONFIDENCE_AGREEMENT",
    "MODEL_DISAGREEMENT",
    "LOW_CONFIDENCE_ABSTAIN",
    "LLM_UNAVAILABLE_FALLBACK",
]


# ---------------------------------------------------------------------------
# Data Structures
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class LocalClassifierPrediction:
    """Result from running local ONNX inference + OOD abstention gate on a leaf image."""

    label: str
    crop: str
    disease: str
    confidence: float
    energy_score: float
    is_ood: bool
    abstained: bool
    top3_predictions: List[Tuple[str, float]] = field(default_factory=list)
    latency_ms: float = 0.0
    model_available: bool = True


@dataclass(frozen=True)
class EnsembleEvaluationResult:
    """Complete result combining the VerifiedDiagnosticResponse with ensemble telemetry."""

    response: VerifiedDiagnosticResponse
    decision_outcome: EnsembleDecisionOutcome
    local_prediction: LocalClassifierPrediction
    llm_pathogen: Optional[str]
    models_agreed: Optional[bool]
    chemical_dosages_withheld: bool
    rationale: str


# ---------------------------------------------------------------------------
# Label Normalization & Canonical Disease Agreement Logic
# ---------------------------------------------------------------------------
def parse_plantvillage_label(raw_label: str) -> Tuple[str, str]:
    """
    Parse a canonical PlantVillage class name (e.g., 'Tomato___Early_blight' or
    'Pepper,_bell___Bacterial_spot') into human-readable (crop, disease).
    """
    cleaned = (raw_label or "").strip()
    if not cleaned or cleaned == OOD_ABSTAIN_LABEL:
        return ("Unknown Crop", OOD_ABSTAIN_LABEL)

    if "___" in cleaned:
        crop_part, disease_part = cleaned.split("___", 1)
    elif "—" in cleaned:
        crop_part, disease_part = cleaned.split("—", 1)
    elif "-" in cleaned and "_" in cleaned:
        crop_part, disease_part = cleaned.split("-", 1)
    else:
        return ("", cleaned.replace("_", " ").strip())

    crop_clean = re.sub(r"\(.*?\)", "", crop_part).replace("_", " ").replace(",", " ").strip()
    crop_clean = re.sub(r"\s+", " ", crop_clean).title()

    disease_clean = disease_part.replace("_", " ").strip()
    disease_clean = re.sub(r"\s+", " ", disease_clean)
    if disease_clean.lower() == "healthy":
        return (crop_clean, f"{crop_clean} Healthy")
    return (crop_clean, disease_clean.title())


def _normalize_disease_tokens(text: str) -> set[str]:
    """Extract informative lowercase alphanumeric disease tokens for agreement matching."""
    if not text:
        return set()
    # Replace PlantVillage separators before tokenizing
    normalized = text.replace("___", " ").replace("_", " ").lower()
    # Remove parenthesized scientific names if they don't appear on both sides, but keep tokens
    tokens = set(re.findall(r"[a-z0-9]{3,}", normalized))
    stopwords = {
        "leaf", "plant", "crop", "disease", "infection", "virus", "fungus",
        "bacteria", "caused", "the", "and", "with", "including", "sour",
        "bell", "two", "spotted", "common", "northern",
    }
    meaningful = tokens - stopwords
    return meaningful if meaningful else tokens


def labels_agree(local_label: str, llm_pathogen: Optional[str]) -> bool:
    """
    Determine whether the local ONNX classifier label (X) and the primary LLM
    pathogen string (Y) refer to the same underlying condition.
    Examples that agree:
      - 'Tomato___Early_blight' and 'Early Blight (Alternaria solani)'
      - 'Potato___Late_blight' and 'Tomato / Potato Late Blight'
      - 'Tomato___healthy' and 'Healthy Leaf'
    """
    if not local_label or not llm_pathogen:
        return False
    if local_label == OOD_ABSTAIN_LABEL:
        return False

    local_crop, local_disease = parse_plantvillage_label(local_label)
    llm_clean = llm_pathogen.strip()

    # Direct case-insensitive substring check on disease name
    local_disease_lower = local_disease.lower()
    llm_lower = llm_clean.lower()

    if "healthy" in local_disease_lower and "healthy" in llm_lower:
        return True

    # Strip crop prefix from local_disease if present
    disease_only = local_disease_lower
    if local_crop and disease_only.startswith(local_crop.lower()):
        disease_only = disease_only[len(local_crop) :].strip()

    if disease_only and len(disease_only) >= 4 and disease_only in llm_lower:
        return True

    # Token overlap on core disease terms (e.g., {"early", "blight"} vs {"early", "blight", "alternaria"})
    local_tokens = _normalize_disease_tokens(disease_only or local_disease)
    llm_tokens = _normalize_disease_tokens(llm_clean)

    if not local_tokens or not llm_tokens:
        return False

    # If all core tokens of the local disease appear in the LLM pathogen string, they agree
    if local_tokens.issubset(llm_tokens):
        return True

    # High Jaccard / overlap coefficient (>= 0.65) on disease tokens
    overlap = len(local_tokens & llm_tokens)
    min_len = min(len(local_tokens), len(llm_tokens))
    if min_len > 0 and (overlap / min_len) >= 0.75:
        return True

    return False


# ---------------------------------------------------------------------------
# Local ONNX Classifier Wrapper (CPU, 8 GB RAM Budget Safe)
# ---------------------------------------------------------------------------
class LocalONNXClassifier:
    """
    Lightweight singleton-friendly wrapper around `models/leaf_classifier.onnx`
    using `onnxruntime` CPUExecutionProvider (2 intra-op threads).
    """

    def __init__(
        self,
        onnx_path: str | Path = DEFAULT_ONNX_MODEL_PATH,
        meta_path: str | Path = DEFAULT_ONNX_META_PATH,
        class_indices_path: Optional[str | Path] = None,
        confidence_threshold: float = LOW_CONFIDENCE_OOD_THRESHOLD,
        energy_threshold: Optional[float] = None,
    ) -> None:
        self.onnx_path = Path(onnx_path)
        self.meta_path = Path(meta_path)
        self.class_indices_path = (
            Path(class_indices_path)
            if class_indices_path is not None
            else (self.onnx_path.parent / "class_indices.json")
        )
        self.confidence_threshold = float(confidence_threshold)
        self.energy_threshold = energy_threshold
        self._session: Optional[Any] = None
        self._idx_to_class: Dict[int, str] = {}
        self._load_metadata()

    def _load_metadata(self) -> None:
        if self.meta_path.exists():
            try:
                raw = json.loads(self.meta_path.read_text(encoding="utf-8"))
                if "idx_to_class" in raw:
                    self._idx_to_class = {int(k): str(v) for k, v in raw["idx_to_class"].items()}
                if "confidence_threshold" in raw and self.confidence_threshold == LOW_CONFIDENCE_OOD_THRESHOLD:
                    self.confidence_threshold = float(raw["confidence_threshold"])
                if "energy_threshold" in raw and self.energy_threshold is None:
                    self.energy_threshold = raw["energy_threshold"]
            except Exception as exc:
                logger.warning("Failed to parse ONNX metadata %s: %s", self.meta_path, exc)

        if not self._idx_to_class and self.class_indices_path.exists():
            try:
                raw_idx = json.loads(self.class_indices_path.read_text(encoding="utf-8"))
                if isinstance(raw_idx, dict) and raw_idx:
                    first_key = next(iter(raw_idx.keys()))
                    if str(first_key).isdigit():
                        self._idx_to_class = {int(k): str(v) for k, v in raw_idx.items()}
                    else:
                        self._idx_to_class = {int(v): str(k) for k, v in raw_idx.items()}
            except Exception as exc:
                logger.warning("Failed to parse class_indices.json %s: %s", self.class_indices_path, exc)

        if not self._idx_to_class:
            # Fallback to canonical 38 PlantVillage classes
            self._idx_to_class = {i: c for i, c in enumerate(PLANTVILLAGE_CLASSES)}

    def _get_session(self) -> Optional[Any]:
        if self._session is not None:
            return self._session
        if not self.onnx_path.exists():
            logger.warning("ONNX model file not found at %s", self.onnx_path)
            return None
        try:
            import onnxruntime as ort

            sess_options = ort.SessionOptions()
            sess_options.intra_op_num_threads = 2
            sess_options.inter_op_num_threads = 1
            sess_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            self._session = ort.InferenceSession(
                str(self.onnx_path),
                sess_options=sess_options,
                providers=["CPUExecutionProvider"],
            )
            return self._session
        except Exception as exc:
            logger.error("Failed to initialize ONNX Runtime session: %s", exc)
            return None

    def is_ready(self) -> bool:
        """Verify that the ONNX Runtime session is loaded and ready for inference."""
        return self._get_session() is not None and bool(self._idx_to_class)

    @staticmethod
    def preprocess_image_bytes(
        image_bytes: bytes,
        image_size: int = DEFAULT_IMAGE_SIZE,
    ) -> np.ndarray:
        """Decode image bytes into a normalized (1, 3, 224, 224) float32 tensor."""
        with Image.open(io.BytesIO(image_bytes)) as img:
            rgb = img.convert("RGB").resize((image_size, image_size), Image.Resampling.BILINEAR)
            arr = np.asarray(rgb, dtype=np.float32) / 255.0
        # HWC -> NCHW
        chw = np.transpose(arr, (2, 0, 1))[None, ...]
        normalized = (chw - IMAGENET_MEAN_NP) / IMAGENET_STD_NP
        return normalized.astype(np.float32)

    def predict(
        self,
        image_bytes: bytes,
        temperature: float = 1.0,
    ) -> LocalClassifierPrediction:
        """Run local ONNX inference and evaluate OOD abstention gate."""
        t0 = time.perf_counter()
        session = self._get_session()
        if session is None:
            return LocalClassifierPrediction(
                label=OOD_ABSTAIN_LABEL,
                crop="Unknown Crop",
                disease=OOD_ABSTAIN_LABEL,
                confidence=0.0,
                energy_score=0.0,
                is_ood=True,
                abstained=True,
                top3_predictions=[],
                latency_ms=0.0,
                model_available=False,
            )

        input_tensor = self.preprocess_image_bytes(image_bytes)
        logits = session.run(["logits"], {"input": input_tensor})[0][0]  # shape: (C,)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        # Compute softmax probabilities and Helmholtz free energy score
        scaled = logits / max(temperature, 1e-6)
        shifted = scaled - np.max(scaled)
        exp_vals = np.exp(shifted)
        probs = exp_vals / np.sum(exp_vals)

        energy = float(-temperature * (np.log(np.sum(exp_vals)) + np.max(scaled)))
        top_indices = np.argsort(probs)[::-1][:3]
        top1_idx = int(top_indices[0])
        top1_conf = float(probs[top1_idx])
        raw_top1_label = self._idx_to_class.get(top1_idx, f"class_{top1_idx}")

        top3_list = [
            (self._idx_to_class.get(int(idx), f"class_{int(idx)}"), round(float(probs[int(idx)]), 4))
            for idx in top_indices
        ]

        low_conf = top1_conf < self.confidence_threshold
        high_energy = self.energy_threshold is not None and energy > self.energy_threshold
        is_ood = bool(low_conf or high_energy)

        if is_ood:
            return LocalClassifierPrediction(
                label=OOD_ABSTAIN_LABEL,
                crop="Unknown Crop",
                disease=OOD_ABSTAIN_LABEL,
                confidence=round(top1_conf, 4),
                energy_score=round(energy, 4),
                is_ood=True,
                abstained=True,
                top3_predictions=top3_list,
                latency_ms=round(elapsed_ms, 3),
                model_available=True,
            )

        crop_name, disease_name = parse_plantvillage_label(raw_top1_label)
        return LocalClassifierPrediction(
            label=raw_top1_label,
            crop=crop_name,
            disease=disease_name,
            confidence=round(top1_conf, 4),
            energy_score=round(energy, 4),
            is_ood=False,
            abstained=False,
            top3_predictions=top3_list,
            latency_ms=round(elapsed_ms, 3),
            model_available=True,
        )


_default_classifier: Optional[LocalONNXClassifier] = None


def get_local_classifier() -> LocalONNXClassifier:
    """Return shared lazy-initialized LocalONNXClassifier instance."""
    global _default_classifier
    if _default_classifier is None:
        _default_classifier = LocalONNXClassifier()
    return _default_classifier


# ---------------------------------------------------------------------------
# Pure Ensemble Decision Table Coordinator
# ---------------------------------------------------------------------------
def resolve_ensemble_decision(
    local_pred: LocalClassifierPrediction,
    llm_response: Optional[VerifiedDiagnosticResponse],
    crop_type: str,
    farmer_comment: Optional[str] = None,
    scored_chunks: Optional[List[Tuple[str, str, float]]] = None,
    weather_summary: Optional[WeatherSummary] = None,
    language: str = "en",
) -> EnsembleEvaluationResult:
    """
    Pure deterministic function implementing the Phase 3.2 Ensemble Decision Table:

    1. Low Confidence (< 0.60) or OOD -> Any Gemini status:
       Request clearer leaf photo or extra symptoms; strictly withhold chemical dosages (`safe_dosages=[]`).
    2. Local Model Available (>= 0.60, not OOD) -> Gemini Unavailable / Timeout / Degraded:
       Fall back to local label + deterministic extractive RAG template (Layer 3).
    3. High Confidence (>= 0.85), Label X -> Gemini Agrees (X):
       High confidence diagnosis; deliver full verified treatment and grounded dosages from RAG.
    4. High Confidence (>= 0.85) [or Moderate 0.60..0.85], Label X -> Gemini Disagrees (Y):
       Moderate confidence; report both candidate diseases (X and Y), recommend expert verification,
       and prioritize the conservative/safer non-chemical remedy (withholding synthetic chemical dosages).
    """
    is_tamil = (language or "en").lower() == "ta"

    # ── RULE 1: Low Confidence (< 0.60) or OOD Abstention Gate ────────────────
    if local_pred.is_ood or local_pred.abstained or local_pred.confidence < LOW_CONFIDENCE_OOD_THRESHOLD:
        if is_tamil:
            pathogen_title = "தெளிவற்ற இலைப் படம் / உறுதியற்ற கண்டறிதல் (Uncertain / Low Confidence)"
            treatment_msg = (
                f"உள்ளூர் பார்வை மாதிரியின் நம்பகத்தன்மை குறைவாக உள்ளது ({local_pred.confidence:.2f} < {LOW_CONFIDENCE_OOD_THRESHOLD}). "
                "தவறான மருந்து பரிந்துரையைத் தவிர்க்க இரசாயன மருந்து அளவுகள் நிறுத்தப்பட்டுள்ளன (Chemical dosages withheld). "
                "தயவுசெய்து பகல் வெளிச்சத்தில் பாதிக்கப்பட்ட ஒரு இலையை மட்டும் சட்டகத்தை நிரப்புமாறு தெளிவான புகைப்படம் எடுத்து மீண்டும் முயற்சிக்கவும், "
                "அல்லது கூடுதல் அறிகுறிகளைக் குறிப்பிட்டு வேளாண் விரிவாக்க அதிகாரியை / கிசான் அழைப்பு மையத்தை "
                f"({KISAN_CALL_CENTRE_NUMBER}) அணுகவும்."
            )
            disclaimer_msg = (
                "பாதுகாப்பு விதி (OOD / Low Confidence Gate): குறைந்த நம்பகத்தன்மை காரணமாக பூச்சிக்கொல்லி/பூஞ்சைக்கொல்லி "
                f"அளவுகள் வழங்கப்படவில்லை. Kisan Call Centre: {KISAN_CALL_CENTRE_NUMBER}."
            )
            preventive_list = [
                "பகல் நேரத்தில் நிழலின்றி பாதிக்கப்பட்ட இலையை அருகில் இருந்து தெளிவாகப் படம் எடுக்கவும்.",
                "இலையின் மேல் மற்றும் கீழ் பகுதிகள், புள்ளிகளின் நிறம் மற்றும் வாடல் அறிகுறிகளைக் குறிப்பிடவும்.",
                f"உடனடி ஆலோசனைக்கு கிசான் அழைப்பு மையம் ({KISAN_CALL_CENTRE_NUMBER}) அல்லது அருகிலுள்ள KVK-ஐத் தொடர்பு கொள்ளவும்.",
            ]
        else:
            pathogen_title = f"{OOD_ABSTAIN_LABEL} — Clearer Photo Required"
            treatment_msg = (
                f"Local leaf classifier confidence ({local_pred.confidence:.2f}) is below the safety threshold "
                f"({LOW_CONFIDENCE_OOD_THRESHOLD:.2f}) or the image appears out-of-distribution. "
                "Please upload a clearer, well-lit daytime photo with a single affected leaf filling the frame "
                "and describe visible symptoms. To prevent crop harm, all chemical pesticide dosages have been withheld."
            )
            disclaimer_msg = (
                "Ensemble Safety Gate (Low Confidence / OOD): Chemical dosages are strictly withheld when visual "
                f"confidence is below {LOW_CONFIDENCE_OOD_THRESHOLD:.2f}. Consult Kisan Call Centre "
                f"({KISAN_CALL_CENTRE_NUMBER}) or your local KVK."
            )
            preventive_list = [
                "Retake the photo in natural daylight with a single symptomatic leaf filling at least 70% of the frame.",
                "Avoid blurry backgrounds, soil/sky clutter, or multiple overlapping plants.",
                f"Provide written symptoms (e.g., concentric rings, yellowing, wilting) or call Kisan Call Centre ({KISAN_CALL_CENTRE_NUMBER}).",
            ]

        organic_recs = (
            list(llm_response.organic_recommendations)
            if llm_response is not None and llm_response.organic_recommendations
            else [
                "Maintain field sanitation by isolating visibly symptomatic leaves until a clear diagnosis is confirmed."
            ]
        )

        abstain_response = VerifiedDiagnosticResponse(
            pathogen=pathogen_title,
            confidence=round(min(local_pred.confidence, 0.59), 4),
            verified_treatment=treatment_msg,
            safe_dosages=[],  # Strictly withhold chemical dosages
            organic_recommendations=organic_recs,
            preventive_measures=preventive_list,
            disclaimer=disclaimer_msg,
            is_verified=False,
            served_by=llm_response.served_by if llm_response is not None else "refusal",
            degraded=True,
            is_refusal=True,
            weather_summary=weather_summary or (llm_response.weather_summary if llm_response else None),
            citations=llm_response.citations if llm_response is not None else [],
        )
        return EnsembleEvaluationResult(
            response=abstain_response,
            decision_outcome="LOW_CONFIDENCE_ABSTAIN",
            local_prediction=local_pred,
            llm_pathogen=llm_response.pathogen if llm_response is not None else None,
            models_agreed=None,
            chemical_dosages_withheld=True,
            rationale=(
                f"Local classifier confidence ({local_pred.confidence:.2f}) < {LOW_CONFIDENCE_OOD_THRESHOLD:.2f} "
                "or OOD triggered; chemical dosages withheld and clearer leaf photo requested."
            ),
        )

    # ── RULE 2: Local Model Available -> Primary LLM Unavailable / Timeout / Degraded ──
    llm_unavailable = (
        llm_response is None
        or llm_response.is_refusal
        or llm_response.degraded
        or llm_response.served_by in {"extractive_rag", "refusal", "secondary_local"}
    )
    if llm_unavailable:
        effective_crop = crop_type or local_pred.crop or "Crop"
        local_display = (
            f"{local_pred.crop} — {local_pred.disease}"
            if local_pred.crop and local_pred.crop.lower() not in local_pred.disease.lower()
            else local_pred.disease
        )

        # If we already have scored_chunks, build/enrich deterministic Layer 3 extractive RAG answer
        if scored_chunks:
            extractive_resp = build_extractive_rag_answer(
                crop_type=effective_crop,
                farmer_comment=f"{local_display}. {farmer_comment or ''}".strip(),
                scored_chunks=scored_chunks,
                weather_summary=weather_summary,
                language=language,
            )
            enriched_treatment = (
                f"Local ONNX Classifier Diagnosis: {local_display} (confidence: {local_pred.confidence:.2f})\n"
                f"{extractive_resp.verified_treatment}"
            )
            fallback_resp = extractive_resp.model_copy(
                update={
                    "pathogen": f"{local_display} (Local ONNX + Extractive RAG)",
                    "confidence": round(local_pred.confidence, 4),
                    "verified_treatment": enriched_treatment,
                    "served_by": "extractive_rag",
                    "degraded": True,
                    "is_refusal": False,
                }
            )
        elif llm_response is not None and llm_response.served_by == "extractive_rag":
            fallback_resp = llm_response.model_copy(
                update={
                    "pathogen": f"{local_display} (Local ONNX + Extractive RAG)",
                    "confidence": round(local_pred.confidence, 4),
                    "verified_treatment": (
                        f"Local ONNX Classifier Diagnosis: {local_display} "
                        f"(confidence: {local_pred.confidence:.2f})\n{llm_response.verified_treatment}"
                    ),
                    "served_by": "extractive_rag",
                    "degraded": True,
                    "is_refusal": False,
                }
            )
        else:
            # Query extension DB directly for local label if chunks weren't pre-supplied
            fallback_resp = build_honest_refusal(
                crop_type=effective_crop,
                top_score=local_pred.confidence,
                language=language,
                weather_summary=weather_summary,
                reason_override=(
                    f"Cloud LLM is currently unavailable. Local ONNX classifier identified "
                    f"'{local_display}' (confidence: {local_pred.confidence:.2f}), but no matching "
                    "TNAU manual passages were retrieved to ground chemical dosages safely. "
                    f"Please consult Kisan Call Centre ({KISAN_CALL_CENTRE_NUMBER}) or your local KVK."
                ),
            )

        return EnsembleEvaluationResult(
            response=fallback_resp,
            decision_outcome="LLM_UNAVAILABLE_FALLBACK",
            local_prediction=local_pred,
            llm_pathogen=llm_response.pathogen if llm_response is not None else None,
            models_agreed=None,
            chemical_dosages_withheld=(len(fallback_resp.safe_dosages) == 0),
            rationale=(
                f"Primary LLM unavailable/degraded; fell back to local ONNX label '{local_pred.label}' "
                f"(confidence={local_pred.confidence:.2f}) + Layer 3 extractive RAG template."
            ),
        )

    # ── Primary LLM is Available: Check Agreement between Local (X) and Gemini (Y) ──
    agreed = labels_agree(local_pred.label, llm_response.pathogen)
    local_display = (
        f"{local_pred.crop} — {local_pred.disease}"
        if local_pred.crop and local_pred.crop.lower() not in local_pred.disease.lower()
        else local_pred.disease
    )

    # ── RULE 3: High Confidence (>= 0.85), Label X + Gemini Agrees (X) ────────
    if local_pred.confidence >= HIGH_CONFIDENCE_THRESHOLD and agreed:
        combined_conf = round(
            min(1.0, max(local_pred.confidence, float(llm_response.confidence))),
            4,
        )
        agreed_resp = llm_response.model_copy(
            update={
                "confidence": combined_conf,
                "disclaimer": (
                    f"Ensemble Verified (Local ONNX [{local_pred.confidence:.2f}] + Gemini Agrees): "
                    f"{llm_response.disclaimer}"
                ),
            }
        )
        return EnsembleEvaluationResult(
            response=agreed_resp,
            decision_outcome="HIGH_CONFIDENCE_AGREEMENT",
            local_prediction=local_pred,
            llm_pathogen=llm_response.pathogen,
            models_agreed=True,
            chemical_dosages_withheld=False,
            rationale=(
                f"High-confidence local prediction '{local_pred.label}' ({local_pred.confidence:.2f} >= "
                f"{HIGH_CONFIDENCE_THRESHOLD}) agreed with Gemini ('{llm_response.pathogen}'); "
                "delivering full verified RAG treatment."
            ),
        )

    # ── RULE 3b: Moderate Confidence (0.60 <= conf < 0.85), Label X + Gemini Agrees (X) ──
    if agreed:
        combined_conf = round((local_pred.confidence + float(llm_response.confidence)) / 2.0, 4)
        agreed_mod_resp = llm_response.model_copy(
            update={
                "confidence": combined_conf,
                "disclaimer": (
                    f"Ensemble Confirmed (Local ONNX [{local_pred.confidence:.2f}] + Gemini Agrees): "
                    f"Confirm dosage with your local Agriculture Officer. {llm_response.disclaimer}"
                ),
            }
        )
        return EnsembleEvaluationResult(
            response=agreed_mod_resp,
            decision_outcome="MODERATE_CONFIDENCE_AGREEMENT",
            local_prediction=local_pred,
            llm_pathogen=llm_response.pathogen,
            models_agreed=True,
            chemical_dosages_withheld=False,
            rationale=(
                f"Moderate-confidence local prediction '{local_pred.label}' ({local_pred.confidence:.2f}) "
                f"agreed with Gemini ('{llm_response.pathogen}')."
            ),
        )

    # ── RULE 4: Disagreement (Local = X vs. Gemini = Y) ───────────────────────
    # Report both candidate diseases, set moderate confidence, recommend expert verification,
    # and prioritize the conservative/safer non-chemical remedy.
    moderate_conf = round(
        min(0.75, max( LOW_CONFIDENCE_OOD_THRESHOLD, MODERATE_DISAGREEMENT_CONFIDENCE)),
        4,
    )
    both_candidates_label = (
        f"Disputed Diagnosis — Candidate A (Local ONNX): {local_display} | "
        f"Candidate B (Gemini Vision): {llm_response.pathogen}"
    )

    conservative_organic = list(llm_response.organic_recommendations)
    if not conservative_organic:
        conservative_organic = [
            "Prioritize biological/organic control (e.g., Neem oil 3% or Pseudomonas fluorescens foliar spray) until an extension officer confirms the exact pathogen.",
            "Remove and destroy severely affected leaves away from the field border.",
        ]

    conservative_preventive = [
        "EXPERT VERIFICATION REQUIRED: Local classifier and Cloud Vision AI identified different candidate diseases.",
        f"Consult your local Krishi Vigyan Kendra (KVK) or call Kisan Call Centre ({KISAN_CALL_CENTRE_NUMBER}) before applying synthetic fungicides/pesticides.",
        *list(llm_response.preventive_measures),
    ]

    if is_tamil:
        disagreement_treatment = (
            f"மாதிரி வேறுபாடு கண்டறியப்பட்டது (Moderate Confidence: {moderate_conf:.2f}):\n"
            f"• உள்ளூர் ONNX மாதிரி (Candidate A): {local_display} (நம்பகத்தன்மை: {local_pred.confidence:.2f})\n"
            f"• Gemini பார்வை மாதிரி (Candidate B): {llm_response.pathogen} (நம்பகத்தன்மை: {llm_response.confidence:.2f})\n\n"
            "பாதுகாப்பான/மிதமான தீர்வு (Conservative Remedy Prioritized): இரண்டு மாதிரிகளும் வேறுபடுவதால், "
            "வேளாண் விரிவாக்க அதிகாரி உறுதிப்படுத்தும் வரை கடுமையான இரசாயன மருந்துகளைத் தவிர்த்து, "
            "உயிரியல் மற்றும் இயற்கை மேலாண்மை முறைகளைப் பின்பற்றவும்.\n\n"
            f"RAG குறிப்பு: {llm_response.verified_treatment}"
        )
        disagreement_disclaimer = (
            "Ensemble Disagreement Guardrail: இரண்டு மாதிரிகளும் வெவ்வேறு நோய்களைக் குறிப்பிடுவதால் "
            f"வேளாண் அதிகாரியின் நேரில் சரிபார்ப்பு அவசியம். Kisan Call Centre: {KISAN_CALL_CENTRE_NUMBER}."
        )
    else:
        disagreement_treatment = (
            f"Model Disagreement Detected — Expert Verification Recommended (Moderate Confidence: {moderate_conf:.2f}):\n"
            f"• Candidate 1 (Local ONNX Classifier): {local_display} (confidence: {local_pred.confidence:.2f})\n"
            f"• Candidate 2 (Gemini Cloud Vision): {llm_response.pathogen} (confidence: {llm_response.confidence:.2f})\n\n"
            "Conservative / Safer Remedy Prioritized: Because the two models disagree on the primary pathogen, "
            "synthetic chemical dosages are withheld in favor of conservative cultural and biological management "
            "(sanitation, pruning infected foliage, and organic bio-control). Please confirm with your local "
            f"Agriculture Extension Officer or Kisan Call Centre ({KISAN_CALL_CENTRE_NUMBER}) before chemical spraying.\n\n"
            f"Reference RAG Guidance: {llm_response.verified_treatment}"
        )
        disagreement_disclaimer = (
            "Ensemble Disagreement Safety Rule: Both candidate diseases are reported with moderate confidence. "
            "Conservative non-chemical remedies are prioritized until an Agriculture Officer verifies the diagnosis."
        )

    disagreement_resp = llm_response.model_copy(
        update={
            "pathogen": both_candidates_label,
            "confidence": moderate_conf,
            "verified_treatment": disagreement_treatment,
            "safe_dosages": [],  # Prioritize conservative/safer remedy; withhold conflicting chemical dosages
            "organic_recommendations": conservative_organic,
            "preventive_measures": conservative_preventive,
            "disclaimer": disagreement_disclaimer,
        }
    )

    return EnsembleEvaluationResult(
        response=disagreement_resp,
        decision_outcome="MODEL_DISAGREEMENT",
        local_prediction=local_pred,
        llm_pathogen=llm_response.pathogen,
        models_agreed=False,
        chemical_dosages_withheld=True,
        rationale=(
            f"Local classifier predicted '{local_pred.label}' ({local_pred.confidence:.2f}) while "
            f"Gemini predicted '{llm_response.pathogen}' ({llm_response.confidence:.2f}). "
            "Reported both candidates with moderate confidence, recommended expert verification, "
            "and prioritized conservative non-chemical remedies."
        ),
    )


# ---------------------------------------------------------------------------
# Async End-to-End Ensemble Coordinator Pipeline
# ---------------------------------------------------------------------------
async def run_ensemble_diagnostic(
    image_bytes: bytes,
    mime_type: str,
    crop_type: str,
    language: str = "en",
    farmer_comment: Optional[str] = None,
    operational_context: Optional[str] = None,
    weather_summary: Optional[WeatherSummary] = None,
    weather_band: Optional[str] = None,
    is_essential: bool = True,
    classifier: Optional[LocalONNXClassifier] = None,
    guardrail_fn: Callable[..., Any] = apply_guardrail,
) -> EnsembleEvaluationResult:
    """
    Execute the end-to-end Phase 3.2 Ensemble Decision Engine:
    1. Run local ONNX classifier + OOD abstention gate on `image_bytes`.
    2. If local classifier abstains (< 0.60 or OOD), immediately return the safe abstention
       response requesting a clearer photo and withholding chemical dosages (saving Gemini quota!).
    3. Otherwise, invoke the RAG Guardrail / Gemini pipeline (and retrieve scored chunks for
       Layer 3 fallback if needed) and combine both outputs via `resolve_ensemble_decision`.
    """
    active_classifier = classifier or get_local_classifier()
    local_pred = active_classifier.predict(image_bytes)

    # Short-circuit on OOD / low local confidence (< 0.60) if the ONNX model is loaded & active
    if local_pred.model_available and (
        local_pred.is_ood or local_pred.abstained or local_pred.confidence < LOW_CONFIDENCE_OOD_THRESHOLD
    ):
        return resolve_ensemble_decision(
            local_pred=local_pred,
            llm_response=None,
            crop_type=crop_type,
            farmer_comment=farmer_comment,
            scored_chunks=None,
            weather_summary=weather_summary,
            language=language,
        )

    # Call primary RAG guardrail pipeline (Gemini -> Ollama -> Layer 3 -> Layer 4)
    llm_response: Optional[VerifiedDiagnosticResponse] = None
    try:
        llm_response = await guardrail_fn(
            image_bytes=image_bytes,
            mime_type=mime_type,
            crop_type=crop_type,
            language=language,
            farmer_comment=farmer_comment,
            operational_context=operational_context,
            weather_summary=weather_summary,
            weather_band=weather_band,
            is_essential=is_essential,
        )
    except Exception as exc:
        logger.warning("Primary guardrail call failed in ensemble coordinator: %s", exc)
        llm_response = None

    # If LLM failed or degraded, ensure we have scored_chunks for Layer 3 extractive fallback
    scored_chunks: Optional[List[Tuple[str, str, float]]] = None
    if (
        llm_response is None
        or llm_response.is_refusal
        or llm_response.degraded
        or llm_response.served_by in {"extractive_rag", "refusal", "secondary_local"}
    ):
        try:
            search_query = f"{crop_type or local_pred.crop} {local_pred.disease} {farmer_comment or ''}".strip()
            scored_chunks = await query_extension_context_scored(
                crop_type=crop_type or local_pred.crop,
                query_text=search_query,
            )
        except Exception as exc:
            logger.warning("Extension DB lookup for ensemble fallback failed: %s", exc)

    return resolve_ensemble_decision(
        local_pred=local_pred,
        llm_response=llm_response,
        crop_type=crop_type,
        farmer_comment=farmer_comment,
        scored_chunks=scored_chunks,
        weather_summary=weather_summary,
        language=language,
    )
