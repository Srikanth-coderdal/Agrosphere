from typing import Optional, List, Literal
from pydantic import BaseModel, Field, field_validator

class DiagnosticRequest(BaseModel):
    crop_type: str = Field(..., description="Crop being grown.")
    latitude: Optional[float] = Field(None, description="GPS Latitude")
    longitude: Optional[float] = Field(None, description="GPS Longitude")
    language: Literal['en', 'ta'] = Field('en', description="Response language")
    image: Optional[str] = Field(None, description="Base64 or URL (if used in JSON endpoints)")
    farmer_comment: Optional[str] = Field(None, description="Optional farmer observations.")


class ChatRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=2000)
    crop_type: str = Field(default="Not sure", max_length=100)

class SafeDosage(BaseModel):
    chemical_name: str = Field(..., description="Name of the active ingredient or product.")
    dosage: str = Field(..., description="Safe dosage instructions.")
    unit: str = Field(..., description="Unit of measurement.")
    max_frequency: str = Field(..., description="Maximum re-application frequency.")
    pre_harvest_interval_days: Optional[int] = Field(None, ge=0, description="Minimum days between last application and harvest. Null if not stated in the verified source manual — never estimate this value.")

class WeatherSummary(BaseModel):
    temperature: str = Field(..., description="Current temperature string, e.g. '28°C'.")
    rain_chance: str = Field(..., description="Rain forecast label, e.g. 'High (5.2mm)'.")
    spray_advisory: str = Field(..., description="Spray advisory based on precipitation forecast.")

ServedByLayer = Literal[
    "cache",
    "gemini",
    "extractive_rag",
    "refusal",
]


class RetrievedChunkTransparency(BaseModel):
    id: str
    score: float = Field(description="Raw reranker logit, before sigmoid normalization.")
    snippet: str = Field(max_length=160)


class DiagnosticTransparency(BaseModel):
    chunks: List[RetrievedChunkTransparency] = Field(default_factory=list)
    served_by: ServedByLayer
    model_used: Optional[str] = None
    chemicals_stripped: int = Field(default=0, ge=0)
    dosages_replaced: bool = False


class SourceCitation(BaseModel):
    chunk_id: str
    doc_id: str = ""
    source_pdf: str = ""
    page: Optional[int] = None
    snippet: str
    score: float


class VerifiedDiagnosticResponse(BaseModel):
    transparency: Optional[DiagnosticTransparency] = None
    pathogen: str = Field(..., description="Verified pathogen or condition label.")
    confidence: float = Field(..., ge=0.0, le=1.0, description="Final confidence score.")
    verified_treatment: str = Field(..., description="Treatment plan.")
    safe_dosages: List[SafeDosage] = Field(default_factory=list, description="Verified safe dosages.")
    organic_recommendations: List[str] = Field(default_factory=list, description="Organic recommendations.")
    preventive_measures: List[str] = Field(default_factory=list, description="Prevention advice.")
    disclaimer: str = Field(..., description="Safety disclaimer.")
    is_verified: bool = Field(..., description="True if verified.")
    served_by: ServedByLayer = Field(
        default="gemini",
        description="Layer that served this response (cache, gemini, extractive_rag, refusal).",
    )
    degraded: bool = Field(
        default=False,
        description="True when served by a fallback or refusal layer due to primary API unavailability or low retrieval confidence.",
    )
    is_refusal: bool = Field(
        default=False,
        description="True when Layer 4 honest refusal is returned.",
    )
    weather_summary: Optional[WeatherSummary] = Field(None, description="Weather & spray advisory for the scan location.")
    citations: List[SourceCitation] = Field(
        default_factory=list,
        description="Retrieved source chunks supporting the response."
    )
    original_query: str = ""
    response_language: Literal["en", "ta"] = "en"
    pipeline_stage: str = ""
    stage_reached: str = ""
    model_used: Optional[str] = None
    guardrail_passed: bool = False
    fallback_used: bool = False
    generation_mode: Literal["gemini", "extractive_fallback", "refusal", "cache"] = "gemini"
    stored_upload_id: Optional[str] = Field(
        None,
        description="Generated UUID of the stored sanitized image if explicit consent_to_store=True was given; None when not retained."
    )

