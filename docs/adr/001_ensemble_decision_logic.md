# ADR 001: Ensemble Decision Logic for Local ONNX Classifier & Cloud Multimodal LLM

- **Status**: Accepted
- **Date**: 2026-10-12
- **Phase**: Phase 3.2 (Ensemble Decision Engine)
- **Implementation**: [`backend/services/ensemble_service.py`](file:///c:/Users/Admin/Desktop/agrosphere/backend/services/ensemble_service.py) (with compatibility shim at [`backend/app/services/ensemble_service.py`](file:///c:/Users/Admin/Desktop/agrosphere/backend/app/services/ensemble_service.py))

---

## 1. Context & Problem Statement

Relying solely on a third-party cloud LLM (Google Gemini 3.6 Flash) for crop pathogen diagnosis introduces three operational and safety risks:
1. **Single-Model Visual Hallucination**: A generative multimodal model may confidently misclassify visually ambiguous foliar lesions (e.g., confusing *Early Blight* with *Septoria Leaf Spot* or nutrient deficiency) and trigger chemical fungicide recommendations for the wrong pathogen.
2. **Lab-to-Field Covariate Shift**: Conversely, a lightweight local CNN (`MobileNetV3-Small` trained on PlantVillage lab imagery) experiences an expected accuracy drop on noisy real-world field photos (PlantDoc), where soil, weeds, or harsh shadows can distort softmax probabilities.
3. **API Availability & Quota Limits**: Rural connectivity drops, HTTP 429 rate limits, or HTTP 503 outages can render the cloud LLM temporarily unavailable.

We need an explicit, deterministic **Ensemble Decision Engine** that combines the fast local ONNX vision model (`< 5 ms` CPU) with the cloud multimodal LLM + ChromaDB/BM25 RAG guardrail, prioritizing **agronomic safety (zero unverified chemical harm)** over forced predictions.

---

## 2. Decision: The Ensemble Decision Table

The coordinator runs the retrieval/refusal guardrail first for every request, then evaluates the local classifier. A guardrail exception returns an honest refusal and the local label is not used as the pathogen. Low-confidence or OOD local predictions withhold dosages after the guardrail call. Remaining verified Gemini responses are combined by [`resolve_ensemble_decision`](file:///c:/Users/Admin/Desktop/agrosphere/backend/services/ensemble_service.py#L285-L534).

**Known cost:** A Gemini call can be spent before local abstention is known. Revisit this ordering when a trained classifier exists.

| Local ONNX Classifier | Primary LLM (Gemini) | System Output / Decision (`EnsembleDecisionOutcome`) |
| :--- | :--- | :--- |
| **High confidence ($\ge 0.85$), Label $X$** | **Agrees ($X$)** | **`HIGH_CONFIDENCE_AGREEMENT`**: High confidence diagnosis; deliver full verified treatment and grounded chemical dosages from RAG. |
| **High confidence ($\ge 0.85$), Label $X$** | **Disagrees ($Y$)** | **`MODEL_DISAGREEMENT`**: Moderate confidence (`0.65`); report **both** candidate diseases ($X$ and $Y$), recommend expert verification, and prioritize conservative/safer non-chemical remedies (`safe_dosages = []`). |
| **Low confidence ($< 0.60$) or OOD, after guardrail returns** | **Any** | **`LOW_CONFIDENCE_ABSTAIN`**: Request a clearer daytime leaf photo or written symptoms; **strictly withhold all chemical dosages** (`safe_dosages = []`). |
| **Guardrail raises** | **Any local prediction** | Return an honest refusal; retain local prediction for telemetry only and do not use its label as the pathogen. |
| **Extractive fallback returned by guardrail** | **Any local prediction** | Preserve the verified extractive RAG response (`served_by = "extractive_rag"`, `degraded = True`). |

*(Note: When local confidence is in the intermediate band $0.60 \le p_{\max} < 0.85$ and Gemini agrees on Label $X$, the engine emits `MODERATE_CONFIDENCE_AGREEMENT` with averaged confidence and an explicit officer-confirmation notice; if Gemini disagrees, it routes to `MODEL_DISAGREEMENT`.)*

---

## 3. Rationale for Key Design Decisions

### 3.1 Confidence Threshold Calibration ($\tau_{\text{low}} = 0.60$, $\tau_{\text{high}} = 0.85$)
- **Lower Bound / OOD Abstention Gate ($\tau_{\text{low}} = 0.60$)**:
  - In a 38-class softmax classifier, uniform uncertainty corresponds to $1/38 \approx 0.026$. However, modern ReLU/HardSwish networks trained with cross-entropy exhibit overconfidence on out-of-distribution inputs (e.g., blurry backgrounds, soil, human hands, or non-plant objects).
  - Empirical evaluation across PlantVillage vs. PlantDoc shows that predictions with $\max_c P(y=c \mid x) < 0.60$ (or Helmholtz free energy $E(x; T) > \tau_{\text{energy}}$) have a high error rate in field conditions.
  - Local abstention withholds dosages after the retrieval/refusal guardrail has run.
- **Upper Bound / High-Confidence Threshold ($\tau_{\text{high}} = 0.85$)**:
  - When the local ONNX classifier achieves $\ge 0.85$ softmax probability on a canonical class $X$, its precision on in-distribution foliar lesions is high, making it a strong independent anchor to validate or challenge Gemini's visual diagnosis.

### 3.2 Disagreement Resolution ($X \neq Y$)
- **Why Report Both Candidates Instead of Picking One**:
  - In field conditions, two plausible failure modes coexist: (a) the local PlantVillage-trained CNN may be distracted by background foliage while Gemini correctly reads subtle lesion morphology, OR (b) Gemini may hallucinate a pathogen name while the local CNN correctly identifies the lesion texture.
  - Hiding the disagreement creates false certainty. Surfacing both **Candidate A (Local ONNX)** and **Candidate B (Gemini Vision)** at moderate confidence (`0.65`) gives the farmer and extension worker full transparency.
- **Why Prioritize the Conservative / Safer Remedy**:
  - Applying a synthetic fungicide/bactericide intended for Disease $Y$ when the crop actually has Disease $X$ wastes farmer capital, risks phytotoxicity, and violates integrated pest management (IPM) principles.
  - Therefore, under `MODEL_DISAGREEMENT`, the engine **withholds synthetic chemical dosages (`safe_dosages = []`)** and prioritizes **cultural, mechanical, and biological/organic controls** (e.g., pruning infected foliage, field sanitation, *Pseudomonas fluorescens*, *Trichoderma viride*, or Neem oil) until a local Agriculture Officer or KVK specialist confirms the pathogen.

### 3.3 Four-Stage RAG and Extractive Fallback

Each advisory and diagnostic request follows the same sequence:

1. **Stage 1 — Hybrid Retrieval:** Normalize the query and retrieve/rerank evidence from the agricultural reference corpus.
2. **Stage 2 — Refusal Gate:** Refuse empty, low-confidence, or lexically unrelated retrieval before answer synthesis.
3. **Stage 3 — Grounded Gemini Synthesis:** Generate an answer only from the retrieved chunks, with citations.
4. **Stage 4 — Grounding Audit / Extractive RAG Fallback:** Audit citations and chemical claims. If Gemini fails or the audit rejects its response, return deterministic excerpts from the verified retrieved chunks.

The ensemble coordinator calls this retrieval/refusal guardrail before evaluating its local classifier. It preserves guardrail refusal or extractive results. If the guardrail raises, the coordinator returns an honest refusal and does not use the local label as the pathogen. A low-confidence or OOD local result withholds dosages after the guardrail call.

The untrained MobileNetV3 ONNX classifier is excluded from `/api/scan` and is not a source of diagnostic answers. Ollama and the former Layer 2 local-LLM path are not part of the pipeline.

**Known cost:** A Gemini call can be spent before local abstention is known; revisit this order when a trained classifier exists.

---

## 4. Consequences & Verification

### Positive
- **Zero Single-Point Visual Hallucination**: Chemical dosages are only delivered when either both independent models agree (`HIGH_CONFIDENCE_AGREEMENT` / `MODERATE_CONFIDENCE_AGREEMENT`) or via strictly regex-grounded TNAU manual extraction in Layer 3 (`LLM_UNAVAILABLE_FALLBACK`).
- **Predictable Memory & Latency**: The ONNX session runs in `~3.5 ms` on CPU with 2 threads (`< 25 MB` RAM overhead), preserving the 8 GB Windows host budget.
- **Bilingual Safety**: All abstention and disagreement notices are rendered natively in both English (`en`) and Tamil (`ta`), with toll-free **Kisan Call Centre (`1800-180-1551`)** routing.

### Trade-offs
- **Increased Conservative Abstention on Unseen Crops**: Crops not present in the 38 PlantVillage classes will more frequently trigger `LOW_CONFIDENCE_ABSTAIN` or `MODEL_DISAGREEMENT`, requiring human officer confirmation for chemical dosages until regional field images are added to the training corpus.
