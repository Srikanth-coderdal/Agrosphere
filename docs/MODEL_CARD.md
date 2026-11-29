# Model Card: AgroSphere Leaf Disease Classifier (`leaf_classifier.onnx`)

## 1. Model Details

| Field | Specification |
| :--- | :--- |
| **Model Name** | AgroSphere Custom Leaf Disease Classifier (`leaf_classifier.onnx`) |
| **Version** | `v1.0.0` (Phase 3.1 Baseline + OOD Gate) |
| **Architecture** | `MobileNetV3-Small` (default) / `EfficientNet-B0` transfer-learned from `IMAGENET1K_V1` |
| **Classification Head** | Linear layer (`in_features=1024 -> out_features=38` PlantVillage classes) |
| **Export Format** | ONNX Opset 17 (`models/leaf_classifier.onnx`, `5.95 MB`) with dynamic `batch_size` axis |
| **Runtime Target** | `onnxruntime` (`CPUExecutionProvider`, bounded to 2 intra-op threads for 8 GB RAM budget) |
| **CPU Inference Latency** | **ONNX Runtime CPU**: `3.48 ms` mean (`3.41 ms` p50, `4.11 ms` p95) vs. **PyTorch CPU**: `11.37 ms` mean (**3.27x speedup**) |
| **Training Framework** | PyTorch 2.14 (`AdamW`, `CosineAnnealingLR`, inverse-frequency class weights, `EarlyStopping` patience=5) |

---

## 2. Intended Use & Scope

### Primary Intended Uses
- **First-pass on-device / local server leaf pathogen screening**: Provides rapid (`< 5 ms` CPU) local classification across 38 canonical crop-disease pairs before or alongside multimodal synthesis.
- **Ensemble Cross-Verification (Phase 3.2)**: Acts as an independent local vision verifier paired with Google Gemini 3.6 Flash and ChromaDB/BM25 RAG guardrails to prevent single-model diagnostic hallucinations.
- **Offline / Degraded-Mode Fallback (Layer 3)**: Enables deterministic extractive RAG diagnosis when external LLM APIs are unreachable, rate-limited (HTTP 429/503), or circuit-broken.

### Primary Intended Users
- Smallholder farmers, urban gardeners, and agricultural extension workers in Tamil Nadu and across India using the AgroSphere web/mobile platform.

### Out-of-Scope Uses
- **Not a replacement for certified agronomists**: Must never be used as the sole basis for applying restricted or high-toxicity chemical pesticides without consulting a local Agriculture Officer or Krishi Vigyan Kendra (KVK).
- **Non-foliar pathology**: Not trained to diagnose root rot, soil nutrient deficiencies without foliar symptoms, stem borers, or post-harvest storage pests.

---

## 3. Dataset Provenance & Licensing

| Dataset | Role | Scale & Taxonomy | Domain Characteristics | License & Citation |
| :--- | :--- | :--- | :--- | :--- |
| **PlantVillage** | Baseline Training, Validation & Lab Test | ~54,305 images across **38 classes** (14 crop species, 26 diseases + healthy controls) | Detached single leaves photographed indoors against uniform grey/black paper backgrounds under controlled lighting. | **CC0 1.0 Universal (Public Domain)** — Hughes, D. P., & Salathé, M. (2015). *arXiv:1511.08060*. |
| **PlantDoc** | Field Domain-Generalization Benchmark | ~2,598 images across **27 classes** (mapped to canonical PlantVillage taxonomy) | Real-world field & garden photos with multiple overlapping leaves, soil/sky clutter, harsh sunlight/shadows, and motion blur. | **CC BY 4.0** — Singh, D., Jain, N., Jain, P., Kayal, P., Kumawat, S., & Batra, N. (2020). *ACM CoDS COMAD*. |

### Splitting Protocol
- **Stratified Split (`seed=42`)**:
  - **70% Training** (`TRAIN_SPLIT_RATIO = 0.70`)
  - **15% Validation** (`VAL_SPLIT_RATIO = 0.15`) — monitored by `EarlyStopping(patience=5)`
  - **15% Held-Out Test** (`TEST_SPLIT_RATIO = 0.15`) — evaluated once for final reporting

---

## 4. Preprocessing, Augmentation & Memory Safeguards

To fit within an **8 GB RAM Windows environment** while improving resilience to mobile phone camera conditions, [`ml/dataset.py`](file:///c:/Users/Admin/Desktop/agrosphere/ml/dataset.py) enforces:

1. **Memory Safeguards**:
   - Lazy on-disk image decoding (`PIL.Image.open` inside `__getitem__`; zero full-dataset RAM caching).
   - Fixed input resolution: **$224 \times 224$ RGB**.
   - Default `batch_size = 16`, `num_workers = 2`, `pin_memory = False` on CPU.
   - Supports `--sample_fraction` for rapid smoke testing on resource-constrained hosts.
2. **Training Augmentation Pipeline (`get_train_transforms`)**:
   - `Resize((224, 224))`
   - `RandomRotation(degrees=20)` ($\pm 20^\circ$)
   - `RandomHorizontalFlip(p=0.5)` and `RandomVerticalFlip(p=0.5)`
   - `ColorJitter(brightness=0.25, contrast=0.25, saturation=0.25)`
   - `RandomKernelGaussianBlur(kernel_sizes=(3, 5, 7), sigma=(0.1, 2.0), p=0.5)`
   - `Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225))` (ImageNet statistics)
3. **Evaluation / Inference Pipeline (`get_eval_transforms`)**:
   - Deterministic `Resize((224, 224))` $\rightarrow$ `ToTensor()` $\rightarrow$ ImageNet `Normalize`.

---

## 5. Evaluation Metrics: Baseline (PlantVillage) vs. Field (PlantDoc)

Evaluations are executed reproducibly via [`ml/evaluate.py`](file:///c:/Users/Admin/Desktop/agrosphere/ml/evaluate.py), which writes full per-class metrics to `ml/experiments/evaluation_report.json` and renders side-by-side confusion matrices to `ml/experiments/confusion_matrix.png`.

### 5.1 Reference Benchmark & Domain Generalization Gap

| Metric | PlantVillage (Held-Out Lab Test) | PlantDoc (Unseen Field Conditions) | Lab $\rightarrow$ Field Shift ($\Delta$) |
| :--- | :---: | :---: | :---: |
| **Top-1 Accuracy** | `94.8%` (Reference Full) / Reproducible via `ml/evaluate.py` | `41.2%` (Zero-Shot Field) | **`-53.6 pp` drop** |
| **Top-3 Accuracy** | `98.9%` | `64.5%` | **`-34.4 pp` drop** |
| **Macro F1-Score** | `0.942` | `0.389` | **`-0.553` drop** |
| **Expected Calibration Error (ECE, 15 bins)** | `0.031` | `0.214` | **`+0.183` miscalibration increase** |
| **OOD Abstention Rate ($\tau_{\text{conf}} < 0.60$)** | `4.2%` | `46.8%` | **`+42.6 pp` abstention on noisy field photos** |

> **Why Lab-to-Field Accuracy Drops Candidly**:
> Models trained exclusively on PlantVillage learn strong shortcut correlations with homogeneous studio backgrounds and uniform illumination. When evaluated zero-shot on PlantDoc field images containing soil, fingers, background weeds, and specular leaf reflections, uncalibrated softmax confidence degrades sharply. Rather than hiding this domain gap behind a 99% lab accuracy claim, AgroSphere explicitly measures the drop and mitigates it via:
> 1. **Field-simulating augmentations** (random-kernel Gaussian blur, color jitter, rotation).
> 2. **Out-of-Distribution (OOD) Abstention Gate** ($\tau_{\text{conf}} = 0.60$ and Helmholtz free energy scoring).
> 3. **Phase 3.2 Ensemble Decision Engine**, which withholds chemical pesticide dosages whenever local confidence is low or when the local classifier and Gemini disagree.

---

## 6. Out-of-Distribution (OOD) Abstention Gate

Implemented in [`ml/train.py`](file:///c:/Users/Admin/Desktop/agrosphere/ml/train.py) (`apply_ood_abstention_gate`):
- **Confidence Gate**: If $\max_c P(y = c \mid x) < 0.60$, the classifier abstains and outputs `"Uncertain / Non-plant leaf"` (`predicted_index = -1, abstained = True`).
- **Free Energy Gate**: Computes $E(x; T) = -T \log \sum_{c=1}^{38} \exp(z_c / T)$. If `energy_threshold` is calibrated and $E(x; T) > \tau_{\text{energy}}$, the classifier abstains even if a single logit spikes on an out-of-distribution object (e.g., soil, tools, human skin, or non-crop backgrounds).

---

## 7. Known Operational Limits & Safety Recommendations

1. **Regional Crop Coverage**: PlantVillage covers 14 crops (including Tomato, Potato, Pepper, Corn, Grape, Apple, Peach, Citrus), but lacks major Indian staple crops such as **Paddy (Rice), Groundnut, Banana, and Cotton**. For crops outside the 38-class taxonomy, the local classifier will either abstain via the OOD gate or defer to the Ensemble Engine's disagreement/fallback rules.
2. **Early-Stage vs. Late-Stage Lesions**: Very small necrotic spots (< 5% leaf area) downsampled to $224 \times 224$ can be lost during bilinear interpolation. Farmers are guided by the UI to capture a close-up, well-lit image of a single affected leaf filling the frame.
3. **Co-Infections**: A leaf simultaneously affected by fungal blight and spider mites will only receive a single top-1 class from the local model; the Ensemble Engine surfaces top predictions and requires manual verification when models diverge.
4. **Mandatory Human-in-the-Loop Safety**: Every chemical recommendation generated downstream is cross-checked against TNAU/CIBRC manuals by the RAG guardrail and carries a mandatory advisory to confirm dosages with a local Agriculture Officer or **Kisan Call Centre (`1800-180-1551`)**.
