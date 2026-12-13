# AgroSphere

[![Tests](https://github.com/Srikanth-coderdal/Agrosphere/actions/workflows/tests.yml/badge.svg)](https://github.com/Srikanth-coderdal/Agrosphere/actions/workflows/tests.yml)

AgroSphere is an agricultural advisory prototype with a Next.js interface and a FastAPI backend. The scan workflow combines a crop selection, farmer observations, an uploaded image, and retrieved manual passages. Its implementation is in [the scan API](backend/main.py), [the answer pipeline](backend/services/rag_guardrail.py), and [the scan interface](frontend/app/scan/page.tsx).

This repository demonstrates retrieval and answer guardrails. It does not establish field diagnosis accuracy, agronomic certification, production readiness, or a guarantee against hallucinations. Confirm chemical dosage and pre-harvest interval with an agriculture officer before acting on an answer.

## Current limits

- **The local photo classifier is not trained and is not used for diagnosis.** Its [metadata](models/leaf_classifier_meta.json) identifies it as `minimal_dummy_cnn`. The scan endpoint calls `apply_guardrail`, not the local classifier. Gemini can receive the uploaded image; that is separate from the untrained local classifier. A classifier readiness flag is not evidence of diagnostic accuracy.
- **Retrieval is tuned for English, and Tamil queries mostly miss.** The evaluation below shows this limitation despite the interface and prompts supporting Tamil. Do not interpret Tamil UI support as validated Tamil retrieval.
- **The corpus is one TNAU PDF:** `TNAU Major Diseases of Horticultural Crops Book.pdf` in [backend/data/pdfs](backend/data/pdfs). This is the local corpus inventory, not evidence of certification, comprehensive crop coverage, or current pesticide approval.
- **The evaluation set is small.** It contains 50 questions, including 35 in-corpus and 15 out-of-corpus questions. The reported retrieval metrics use the in-corpus questions and their expected document labels. They do not measure treatment safety, image diagnosis, or performance on unseen field cases.
- End-to-end latency, container memory needs, and field reliability have not been measured here. The test-suite duration below is not scan latency.

## Claim | Evidence

| Claim | Evidence |
| --- | --- |
| The local full test suite passed on the rerun, with warnings. | `python -m pytest tests -q`: `162 passed, 3 warnings in 58.04s` (13 December 2026; latest verified local full-suite run). An earlier sandbox run reported `5 failed, 140 passed, 3 warnings in 84.65s (0:01:24)` because Windows blocked Git Bash in the startup-script tests; the later verified run supersedes that result. This is local evidence, not CI status. |
| The retrieval evaluation is small and language-dependent. | `python eval_retrieval.py --dataset eval_golden_questions.json`: 50 queries; 35 in-corpus and 15 out-of-corpus. The in-corpus language groups were 23 English and 12 Tamil questions. |
| Hybrid retrieval with reranking performs better on English than Tamil in this evaluation. | Reported English Hit@1: `0.739`, Hit@5: `0.826`, MRR: `0.764`; Tamil Hit@1, Hit@5, and MRR: `0.000`. These are retrieval results against [the supplied labels](eval_golden_questions.json), not diagnosis accuracy. |
| Retrieval combines dense search, lexical search, and reranking. | [extension_db.py](backend/services/extension_db.py) implements Chroma retrieval, BM25, reciprocal-rank fusion, and a cross-encoder reranker. [eval_retrieval.py](eval_retrieval.py) compares these modes. |
| The answer pipeline has chemical, dosage, and pre-harvest-interval checks and can refuse. | [rag_guardrail.py](backend/services/rag_guardrail.py) contains grounding, dosage replacement, extractive answers, and refusal paths. [Dosage tests](tests/test_dosage_grounding.py) and [pipeline tests](tests/test_layered_pipeline.py) exercise selected cases. These checks do not prove absence of hallucinations. |
| Fallback is conditional, not instant. | [rag_guardrail.py](backend/services/rag_guardrail.py) implements cache lookup, Gemini retries and backoff, an optional Ollama fallback, extractive answers, and refusal. Retry limits and deadline handling are covered by [retry tests](tests/test_retry_limits.py) and [fallback-budget tests](tests/test_fallback_budget.py). |
| Weather inputs differ between endpoints. | In [main.py](backend/main.py), the scan requests current temperature, daily maximum temperature, and precipitation totals. The separate `/api/weather` endpoint also requests current relative humidity. Neither request includes wind. The scan advisory uses precipitation totals, not a measured wind-based spray window or precipitation probability. |
| Scan results expose answer provenance. | [TransparencyPanel.tsx](frontend/app/components/TransparencyPanel.tsx) and [the scan page](frontend/app/scan/page.tsx) render the serving layer, retrieved snippets, raw reranker scores, and reported guardrail actions. [Transparency tests](tests/test_transparency.py) cover backend reporting and redaction. |
| Offline support queues scans for later submission. | [syncManager.ts](frontend/lib/syncManager.ts) stores queued scans in IndexedDB; [useOfflineSync.ts](frontend/hooks/useOfflineSync.ts) listens for reconnection. This does not provide offline image diagnosis. |
| The owner directed the work, with AI-tool assistance. | The owner-provided account in “How I used AI coding tools” below. Authorship and review history were not independently established by the test commands. |

## Retrieval evaluation

Run from the repository root with the existing backend environment and local index:

```powershell
.\backend\venv\Scripts\python.exe -m pytest tests -q
.\backend\venv\Scripts\python.exe eval_retrieval.py --dataset eval_golden_questions.json
```

For the recorded runs, `PYTHON_DOTENV_DISABLED`, `HF_HUB_OFFLINE`, and `TRANSFORMERS_OFFLINE` were enabled. The evaluation used locally cached resources; it did not benchmark a fresh installation. Tests use the temporary database configured in [tests/conftest.py](tests/conftest.py). The successful full-suite rerun was outside the Windows sandbox because Git Bash could not start inside it.

Retrieval report (trailing spaces omitted):

```text
==========================================================================================================
                                 AGROSPHERE OFFLINE RETRIEVAL EVALUATION
==========================================================================================================
Queries: 50 (in-corpus: 35, out-of-corpus: 15)
----------------------------------------------------------------------------------------------------------
Mode             | Overall (n=35)              | en (n=23)                   | ta (n=12)
                 |  Hit@1  Hit@3  Hit@5    MRR |  Hit@1  Hit@3  Hit@5    MRR |  Hit@1  Hit@3  Hit@5    MRR
----------------------------------------------------------------------------------------------------------
dense            |  0.314  0.371  0.457  0.364 |  0.478  0.522  0.652  0.533 |  0.000  0.083  0.083  0.042
bm25             |  0.314  0.514  0.543  0.412 |  0.478  0.783  0.783  0.616 |  0.000  0.000  0.083  0.021
hybrid           |  0.400  0.486  0.543  0.448 |  0.609  0.696  0.783  0.667 |  0.000  0.083  0.083  0.028
hybrid+rerank    |  0.486  0.514  0.543  0.502 |  0.739  0.783  0.826  0.764 |  0.000  0.000  0.000  0.000
----------------------------------------------------------------------------------------------------------
Raw Reranker Score Distribution (top candidate per query, pre-sigmoid):
Split            |  Count |        Min |     Median |        Max
----------------------------------------------------------------------------------------------------------
in-corpus        |     35 |    -9.3416 |     1.3018 |     8.7831
out-of-corpus    |     15 |   -11.3954 |   -10.2379 |    -3.5949
hard-negative    |      0 |        N/A |        N/A |        N/A
==========================================================================================================
```

Hit metrics describe whether an expected passage appears within the specified rank cutoff; MRR describes its reciprocal rank. The raw reranker scores are not calibrated probabilities. The out-of-corpus score distribution is not an end-to-end refusal or safety evaluation. Expected labels are in [eval_golden_questions.json](eval_golden_questions.json); running the evaluator does not independently validate those labels.

## Running locally

See [DEPLOY.md](DEPLOY.md) for environment-variable names, local Docker commands, index initialization, and readiness behavior. Those are deployment instructions, not evidence that an image was built or deployed. Container memory remains unmeasured.

Runtime dependencies are listed in [backend/requirements.txt](backend/requirements.txt), with training and ML-test extras in [backend/requirements-ml.txt](backend/requirements-ml.txt). The split does not make the runtime Torch-free: sentence-transformers uses Torch transitively. Keep credentials and local data outside version control and container images.

## How I used AI coding tools

The owner designed the architecture, reviewed each diff, and is in the process of reviewing the golden-question labels (not yet complete). AI coding tools assisted with implementation, test scaffolding, debugging, and documentation. Architectural decisions, review, and acceptance remained the owner's responsibility.

This is the owner's account of the workflow, not a conclusion established by automated tests. Tool assistance and passing tests do not substitute for independent agronomic validation or a larger, human-reviewed evaluation.

## What remains unverified

This documentation update did not test the UI in a browser, call the live weather or Gemini services, build a Docker image, measure deployment memory, or confirm a green GitHub Actions run. No CI badge is included. Production readiness, field diagnosis accuracy, and guaranteed response latency remain unestablished.
