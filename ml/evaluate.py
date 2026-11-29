"""
Phase 3.1 — Task 3: Evaluation Harness & Domain Generalization Benchmark (ml/evaluate.py)

Key Features:
- Evaluates the exported ONNX model (models/leaf_classifier.onnx) on both:
  1. PlantVillage held-out test set (15% stratified lab-condition split)
  2. PlantDoc evaluation set (real-world field-condition leaf imagery)
- Computes:
  - Top-1 Accuracy and Top-3 Accuracy
  - Per-class Precision, Recall, F1-score, and Support (plus Macro/Weighted averages)
  - Expected Calibration Error (ECE, 15 equal-width confidence bins)
  - OOD Abstention Rate (fraction of predictions with confidence < 0.60)
- Generates and saves a visual confusion matrix heatmap to ml/experiments/confusion_matrix.png.
- Calculates and explicitly reports the domain generalization accuracy drop from
  lab images (PlantVillage) to field conditions (PlantDoc).
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image, ImageDraw
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support
from torch.utils.data import DataLoader

from ml.dataset import (
    DEFAULT_BATCH_SIZE,
    DEFAULT_IMAGE_SIZE,
    DEFAULT_NUM_WORKERS,
    DEFAULT_SEED,
    PLANTDOC_TO_PLANTVILLAGE_MAP,
    PLANTVILLAGE_CLASSES,
    LeafDiseaseDataset,
    create_dataloaders,
    generate_toy_dataset_on_disk,
    get_eval_transforms,
    scan_image_directory,
    set_seed,
)
from ml.export_onnx import (
    DEFAULT_META_PATH,
    DEFAULT_ONNX_PATH,
    create_ort_session,
    export_to_onnx,
    load_pytorch_checkpoint,
)
from ml.train import DEFAULT_CONFIDENCE_THRESHOLD

logger = logging.getLogger(__name__)

DEFAULT_CONFUSION_MATRIX_PNG: Path = Path("ml/experiments/confusion_matrix.png")
DEFAULT_EVAL_REPORT_JSON: Path = Path("ml/experiments/evaluation_report.json")


# ---------------------------------------------------------------------------
# Calibration & Metric Helpers
# ---------------------------------------------------------------------------
def softmax_numpy(logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    """Numerically stable row-wise softmax in NumPy."""
    scaled = logits / max(temperature, 1e-6)
    shifted = scaled - np.max(scaled, axis=-1, keepdims=True)
    exp_vals = np.exp(shifted)
    return exp_vals / np.sum(exp_vals, axis=-1, keepdims=True)


def compute_ece(
    probs: np.ndarray,
    targets: np.ndarray,
    n_bins: int = 15,
) -> float:
    """
    Compute Expected Calibration Error (ECE) across `n_bins` equal-width confidence intervals:
        ECE = sum_{m=1..M} (|B_m| / N) * |acc(B_m) - conf(B_m)|
    """
    if len(probs) == 0:
        return 0.0

    confidences = np.max(probs, axis=-1)
    predictions = np.argmax(probs, axis=-1)
    accuracies = (predictions == targets).astype(np.float64)

    bin_boundaries = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n_samples = float(len(targets))

    for i in range(n_bins):
        bin_lower = bin_boundaries[i]
        bin_upper = bin_boundaries[i + 1]
        if i == 0:
            in_bin = (confidences >= bin_lower) & (confidences <= bin_upper)
        else:
            in_bin = (confidences > bin_lower) & (confidences <= bin_upper)

        prop_in_bin = np.sum(in_bin) / n_samples
        if prop_in_bin > 0:
            avg_acc = float(np.mean(accuracies[in_bin]))
            avg_conf = float(np.mean(confidences[in_bin]))
            ece += abs(avg_acc - avg_conf) * float(prop_in_bin)

    return float(ece)


def compute_top_k_accuracy(probs: np.ndarray, targets: np.ndarray, k: int = 3) -> float:
    """Compute Top-K accuracy given probability matrix (N, C) and integer targets (N,)."""
    if len(probs) == 0:
        return 0.0
    num_classes = probs.shape[1]
    effective_k = min(k, num_classes)
    # Partition top-k indices per row
    top_k_indices = np.argsort(probs, axis=-1)[:, -effective_k:]
    matches = np.any(top_k_indices == targets[:, None], axis=-1)
    return float(np.mean(matches))


def compute_classification_metrics(
    logits: np.ndarray,
    targets: np.ndarray,
    idx_to_class: Dict[int, str],
    confidence_threshold: float = DEFAULT_CONFIDENCE_THRESHOLD,
    ece_bins: int = 15,
) -> Tuple[Dict[str, Any], np.ndarray]:
    """
    Compute comprehensive classification metrics:
    - Top-1 Accuracy, Top-3 Accuracy
    - Macro & Weighted Precision, Recall, F1
    - Per-class Precision, Recall, F1, Support
    - Expected Calibration Error (ECE)
    - OOD Abstention Rate (max prob < confidence_threshold)
    - Confusion matrix (C x C)
    """
    num_classes = len(idx_to_class)
    probs = softmax_numpy(logits)
    preds = np.argmax(probs, axis=-1)
    max_probs = np.max(probs, axis=-1)

    top1_acc = float(np.mean(preds == targets)) if len(targets) > 0 else 0.0
    top3_acc = compute_top_k_accuracy(probs, targets, k=3)
    ece = compute_ece(probs, targets, n_bins=ece_bins)
    abstention_rate = float(np.mean(max_probs < confidence_threshold)) if len(targets) > 0 else 0.0

    labels_range = list(range(num_classes))
    precision_arr, recall_arr, f1_arr, support_arr = precision_recall_fscore_support(
        targets,
        preds,
        labels=labels_range,
        zero_division=0,
    )
    macro_p, macro_r, macro_f1, _ = precision_recall_fscore_support(
        targets,
        preds,
        average="macro",
        zero_division=0,
    )
    weighted_p, weighted_r, weighted_f1, _ = precision_recall_fscore_support(
        targets,
        preds,
        average="weighted",
        zero_division=0,
    )

    per_class: Dict[str, Dict[str, float | int]] = {}
    for idx in labels_range:
        cls_name = idx_to_class.get(idx, f"class_{idx}")
        per_class[cls_name] = {
            "precision": round(float(precision_arr[idx]), 4),
            "recall": round(float(recall_arr[idx]), 4),
            "f1": round(float(f1_arr[idx]), 4),
            "support": int(support_arr[idx]),
        }

    cm = confusion_matrix(targets, preds, labels=labels_range)

    metrics = {
        "num_samples": int(len(targets)),
        "top1_accuracy": round(top1_acc, 6),
        "top3_accuracy": round(top3_acc, 6),
        "macro_precision": round(float(macro_p), 6),
        "macro_recall": round(float(macro_r), 6),
        "macro_f1": round(float(macro_f1), 6),
        "weighted_precision": round(float(weighted_p), 6),
        "weighted_recall": round(float(weighted_r), 6),
        "weighted_f1": round(float(weighted_f1), 6),
        "ece": round(ece, 6),
        "ood_abstention_rate": round(abstention_rate, 6),
        "per_class_metrics": per_class,
    }
    return metrics, cm


# ---------------------------------------------------------------------------
# Confusion Matrix PNG Renderer (Zero External Plotting Dependency Required)
# ---------------------------------------------------------------------------
def save_confusion_matrix_png(
    cm_plantvillage: np.ndarray,
    cm_plantdoc: Optional[np.ndarray],
    output_path: str | Path = DEFAULT_CONFUSION_MATRIX_PNG,
) -> Path:
    """
    Render and save a clean side-by-side (PlantVillage vs. PlantDoc) confusion matrix
    heatmap image to `ml/experiments/confusion_matrix.png` using Pillow so it works
    reliably within the 8 GB RAM environment without requiring heavy GUI backends.
    """
    out_file = Path(output_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)

    matrices = [("PlantVillage (Lab Test Set)", cm_plantvillage)]
    if cm_plantdoc is not None:
        matrices.append(("PlantDoc (Field Evaluation Set)", cm_plantdoc))

    n_classes = cm_plantvillage.shape[0]
    cell_size = max(12, min(24, 560 // max(1, n_classes)))
    grid_px = n_classes * cell_size
    pad_top = 70
    pad_bottom = 60
    pad_side = 60
    gap_between = 70

    num_panels = len(matrices)
    total_width = pad_side * 2 + num_panels * grid_px + (num_panels - 1) * gap_between
    total_height = pad_top + grid_px + pad_bottom

    canvas = Image.new("RGB", (total_width, total_height), color=(250, 251, 252))
    draw = ImageDraw.Draw(canvas)

    draw.text(
        (pad_side, 16),
        "AgroSphere Phase 3.1 - Confusion Matrix Comparison (38 Classes)",
        fill=(20, 35, 25),
    )

    for panel_idx, (title, cm) in enumerate(matrices):
        x0 = pad_side + panel_idx * (grid_px + gap_between)
        y0 = pad_top

        draw.text((x0, y0 - 24), title, fill=(27, 67, 50))

        # Row-normalize confusion matrix for visual heatmap clarity
        row_sums = cm.sum(axis=1, keepdims=True).astype(np.float64)
        norm_cm = np.divide(cm.astype(np.float64), row_sums, out=np.zeros_like(cm, dtype=np.float64), where=row_sums > 0)
        max_val = max(float(np.max(norm_cm)), 1e-6)

        for r in range(n_classes):
            for c in range(n_classes):
                intensity = float(norm_cm[r, c]) / max_val
                # Interpolate from light mint (238, 247, 242) to deep forest green (27, 67, 50)
                red = int(238 - intensity * (238 - 27))
                green = int(247 - intensity * (247 - 67))
                blue = int(242 - intensity * (242 - 50))
                rx0 = x0 + c * cell_size
                ry0 = y0 + r * cell_size
                rx1 = rx0 + cell_size
                ry1 = ry0 + cell_size
                draw.rectangle([rx0, ry0, rx1, ry1], fill=(red, green, blue), outline=(220, 228, 224))

        # Outer border & axis labels
        draw.rectangle([x0, y0, x0 + grid_px, y0 + grid_px], outline=(45, 106, 79), width=2)
        draw.text((x0 + grid_px // 2 - 45, y0 + grid_px + 12), "Predicted Class Index", fill=(60, 60, 60))
        draw.text((x0, y0 + grid_px + 28), f"0 .. {n_classes - 1}", fill=(100, 100, 100))

    canvas.save(out_file, format="PNG")
    return out_file


# ---------------------------------------------------------------------------
# ONNX Dataset Evaluation Runner
# ---------------------------------------------------------------------------
def run_onnx_inference_on_loader(
    onnx_path: str | Path,
    loader: DataLoader,
) -> Tuple[np.ndarray, np.ndarray]:
    """Run ONNX Runtime CPU inference over all batches in a DataLoader."""
    session = create_ort_session(onnx_path)
    all_logits: List[np.ndarray] = []
    all_targets: List[np.ndarray] = []

    for images, targets in loader:
        input_np = images.numpy().astype(np.float32)
        logits = session.run(["logits"], {"input": input_np})[0]
        all_logits.append(logits)
        all_targets.append(targets.numpy().astype(np.int64))

    if not all_logits:
        return np.zeros((0, len(PLANTVILLAGE_CLASSES)), dtype=np.float32), np.zeros((0,), dtype=np.int64)

    return np.concatenate(all_logits, axis=0), np.concatenate(all_targets, axis=0)


def evaluate_model(
    onnx_path: str | Path = DEFAULT_ONNX_PATH,
    meta_path: str | Path = DEFAULT_META_PATH,
    plantvillage_dir: str | Path = "data/plantvillage",
    plantdoc_dir: Optional[str | Path] = "data/plantdoc",
    batch_size: int = DEFAULT_BATCH_SIZE,
    num_workers: int = DEFAULT_NUM_WORKERS,
    sample_fraction: float = 1.0,
    seed: int = DEFAULT_SEED,
    confidence_threshold: float = DEFAULT_CONFIDENCE_THRESHOLD,
    confusion_matrix_path: str | Path = DEFAULT_CONFUSION_MATRIX_PNG,
    report_json_path: str | Path = DEFAULT_EVAL_REPORT_JSON,
) -> Dict[str, Any]:
    """
    Evaluate the exported ONNX model on both the PlantVillage held-out test split
    and the PlantDoc field evaluation set, save `confusion_matrix.png`, and calculate
    the lab-to-field domain generalization drop.
    """
    set_seed(seed)
    onnx_file = Path(onnx_path)
    if not onnx_file.exists():
        logger.warning(
            "ONNX file '%s' not found; exporting from checkpoint or fresh model first.",
            onnx_file,
        )
        model, metadata = load_pytorch_checkpoint(allow_uninitialized=True)
        export_to_onnx(model=model, onnx_path=onnx_file, meta_path=meta_path, metadata=metadata)

    class_to_idx = {cls_name: i for i, cls_name in enumerate(PLANTVILLAGE_CLASSES)}
    idx_to_class = {i: cls_name for i, cls_name in enumerate(PLANTVILLAGE_CLASSES)}

    meta_file = Path(meta_path)
    if meta_file.exists():
        loaded_meta = json.loads(meta_file.read_text(encoding="utf-8"))
        if "class_to_idx" in loaded_meta:
            class_to_idx = {str(k): int(v) for k, v in loaded_meta["class_to_idx"].items()}
            idx_to_class = {int(v): str(k) for k, v in class_to_idx.items()}

    # 1. Evaluate on PlantVillage held-out 15% test split
    _, _, pv_test_loader, _ = create_dataloaders(
        data_dir=plantvillage_dir,
        dataset_type="plantvillage",
        image_size=DEFAULT_IMAGE_SIZE,
        batch_size=batch_size,
        num_workers=num_workers,
        sample_fraction=sample_fraction,
        seed=seed,
        class_to_idx=class_to_idx,
    )
    pv_logits, pv_targets = run_onnx_inference_on_loader(onnx_file, pv_test_loader)
    pv_metrics, pv_cm = compute_classification_metrics(
        logits=pv_logits,
        targets=pv_targets,
        idx_to_class=idx_to_class,
        confidence_threshold=confidence_threshold,
    )

    # 2. Evaluate on PlantDoc field dataset (if directory exists)
    pd_metrics: Optional[Dict[str, Any]] = None
    pd_cm: Optional[np.ndarray] = None
    domain_gap: Dict[str, Any] = {}

    if plantdoc_dir is not None and Path(plantdoc_dir).exists():
        pd_samples, _ = scan_image_directory(
            root_dir=plantdoc_dir,
            dataset_type="plantdoc",
            class_to_idx=class_to_idx,
        )
        if sample_fraction < 1.0 and len(pd_samples) > 1:
            k = max(1, int(round(len(pd_samples) * sample_fraction)))
            pd_samples = pd_samples[:k]

        pd_dataset = LeafDiseaseDataset(
            samples=pd_samples,
            class_to_idx=class_to_idx,
            transform=get_eval_transforms(image_size=DEFAULT_IMAGE_SIZE),
            dataset_name="plantdoc",
        )
        pd_loader = DataLoader(
            pd_dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
        )
        pd_logits, pd_targets = run_onnx_inference_on_loader(onnx_file, pd_loader)
        pd_metrics, pd_cm = compute_classification_metrics(
            logits=pd_logits,
            targets=pd_targets,
            idx_to_class=idx_to_class,
            confidence_threshold=confidence_threshold,
        )

        top1_drop = pv_metrics["top1_accuracy"] - pd_metrics["top1_accuracy"]
        top3_drop = pv_metrics["top3_accuracy"] - pd_metrics["top3_accuracy"]
        f1_drop = pv_metrics["macro_f1"] - pd_metrics["macro_f1"]
        ece_delta = pd_metrics["ece"] - pv_metrics["ece"]

        domain_gap = {
            "plantvillage_top1_accuracy": pv_metrics["top1_accuracy"],
            "plantdoc_top1_accuracy": pd_metrics["top1_accuracy"],
            "top1_accuracy_drop": round(float(top1_drop), 6),
            "top1_accuracy_drop_percentage_points": round(float(top1_drop * 100.0), 2),
            "top3_accuracy_drop": round(float(top3_drop), 6),
            "macro_f1_drop": round(float(f1_drop), 6),
            "ece_increase_in_field": round(float(ece_delta), 6),
            "analysis": (
                "PlantVillage images are captured indoors on uniform lab backgrounds, "
                "whereas PlantDoc contains real-world field images with complex foliage, "
                "soil/sky clutter, variable daylight, and occlusion. The reported accuracy "
                "drop quantifies this lab-to-field covariate shift and motivates our OOD "
                "abstention gate (< 0.60) and Phase 3.2 Ensemble Decision Engine."
            ),
        }

    # 3. Save confusion matrix visualization
    cm_png_path = save_confusion_matrix_png(
        cm_plantvillage=pv_cm,
        cm_plantdoc=pd_cm,
        output_path=confusion_matrix_path,
    )

    report = {
        "onnx_model_path": str(onnx_file),
        "confidence_threshold": confidence_threshold,
        "confusion_matrix_png": str(cm_png_path),
        "plantvillage_test": pv_metrics,
        "plantdoc_field": pd_metrics,
        "lab_to_field_domain_generalization": domain_gap,
    }

    report_file = Path(report_json_path)
    report_file.parent.mkdir(parents=True, exist_ok=True)
    report_file.write_text(json.dumps(report, indent=2), encoding="utf-8")

    return report


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------
def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="AgroSphere Phase 3.1 ONNX Evaluation Harness (PlantVillage vs. PlantDoc)"
    )
    parser.add_argument("--onnx_path", type=str, default=str(DEFAULT_ONNX_PATH))
    parser.add_argument("--meta_path", type=str, default=str(DEFAULT_META_PATH))
    parser.add_argument("--plantvillage_dir", type=str, default="data/plantvillage")
    parser.add_argument("--plantdoc_dir", type=str, default="data/plantdoc")
    parser.add_argument("--batch_size", type=int, default=DEFAULT_BATCH_SIZE)
    parser.add_argument("--num_workers", type=int, default=DEFAULT_NUM_WORKERS)
    parser.add_argument("--sample_fraction", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument(
        "--confidence_threshold",
        type=float,
        default=DEFAULT_CONFIDENCE_THRESHOLD,
    )
    parser.add_argument(
        "--confusion_matrix_path",
        type=str,
        default=str(DEFAULT_CONFUSION_MATRIX_PNG),
    )
    parser.add_argument(
        "--report_json_path",
        type=str,
        default=str(DEFAULT_EVAL_REPORT_JSON),
    )
    parser.add_argument(
        "--generate_toy_if_missing",
        action="store_true",
        help="Generate synthetic PlantVillage & PlantDoc toy directories if missing.",
    )
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    args = parse_args(argv)

    pv_path = Path(args.plantvillage_dir)
    pd_path = Path(args.plantdoc_dir)

    if not pv_path.exists():
        if args.generate_toy_if_missing:
            logger.info("Generating synthetic PlantVillage dataset at %s...", pv_path)
            generate_toy_dataset_on_disk(
                target_dir=pv_path,
                classes=PLANTVILLAGE_CLASSES,
                images_per_class=8,
                image_size=DEFAULT_IMAGE_SIZE,
                seed=args.seed,
            )
        else:
            logger.error(
                "PlantVillage directory '%s' not found. Pass --generate_toy_if_missing for smoke testing.",
                pv_path,
            )
            return 1

    if not pd_path.exists() and args.generate_toy_if_missing:
        logger.info("Generating synthetic PlantDoc field dataset at %s...", pd_path)
        generate_toy_dataset_on_disk(
            target_dir=pd_path,
            classes=list(PLANTDOC_TO_PLANTVILLAGE_MAP.keys())[:10],
            images_per_class=4,
            image_size=DEFAULT_IMAGE_SIZE,
            seed=args.seed + 1,
        )

    report = evaluate_model(
        onnx_path=args.onnx_path,
        meta_path=args.meta_path,
        plantvillage_dir=pv_path,
        plantdoc_dir=pd_path if pd_path.exists() else None,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        sample_fraction=args.sample_fraction,
        seed=args.seed,
        confidence_threshold=args.confidence_threshold,
        confusion_matrix_path=args.confusion_matrix_path,
        report_json_path=args.report_json_path,
    )

    # Print concise summary without dumping all 38 per-class dicts twice to stdout
    concise_summary = {
        "onnx_model_path": report["onnx_model_path"],
        "confusion_matrix_png": report["confusion_matrix_png"],
        "plantvillage_test_summary": {
            k: v for k, v in report["plantvillage_test"].items() if k != "per_class_metrics"
        },
        "plantdoc_field_summary": (
            {k: v for k, v in report["plantdoc_field"].items() if k != "per_class_metrics"}
            if report["plantdoc_field"]
            else None
        ),
        "lab_to_field_domain_generalization": report["lab_to_field_domain_generalization"],
    }
    print(json.dumps(concise_summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
