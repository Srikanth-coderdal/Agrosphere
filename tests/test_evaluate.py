"""Unit and smoke tests for Phase 3.1 Task 3: ml/evaluate.py and docs/MODEL_CARD.md."""

import sys
from pathlib import Path

import pytest

pytest.importorskip("torch")
pytest.importorskip("torchvision")
pytest.importorskip("sklearn")

import numpy as np
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ml.dataset import (
    PLANTDOC_TO_PLANTVILLAGE_MAP,
    PLANTVILLAGE_CLASSES,
    generate_toy_dataset_on_disk,
)
from ml.evaluate import (
    compute_classification_metrics,
    compute_ece,
    compute_top_k_accuracy,
    evaluate_model,
)


def test_ece_and_topk_metrics():
    """Verify Expected Calibration Error (ECE) and Top-3 accuracy math."""
    # 3 samples, 4 classes: high confidence and 100% wrong -> high ECE
    probs_wrong = np.array(
        [
            [0.90, 0.05, 0.03, 0.02],
            [0.05, 0.90, 0.03, 0.02],
            [0.05, 0.03, 0.90, 0.02],
        ],
        dtype=np.float64,
    )
    targets_wrong = np.array([1, 2, 0], dtype=np.int64)
    ece_val = compute_ece(probs_wrong, targets_wrong, n_bins=10)
    assert abs(ece_val - 0.90) < 1e-5

    # Top-1 is 0.0, but true targets are in Top-3 for all 3 samples -> Top-3 is 1.0
    assert compute_top_k_accuracy(probs_wrong, targets_wrong, k=1) == 0.0
    assert compute_top_k_accuracy(probs_wrong, targets_wrong, k=3) == 1.0


def test_compute_classification_metrics_per_class():
    """Verify per-class precision, recall, F1, ECE, and confusion matrix shapes."""
    idx_to_class = {i: c for i, c in enumerate(PLANTVILLAGE_CLASSES[:4])}
    logits = np.array(
        [
            [8.0, -1.0, -1.0, -1.0],
            [-1.0, 8.0, -1.0, -1.0],
            [-1.0, -1.0, 8.0, -1.0],
            [-1.0, -1.0, -1.0, 8.0],
        ],
        dtype=np.float32,
    )
    targets = np.array([0, 1, 2, 3], dtype=np.int64)

    metrics, cm = compute_classification_metrics(
        logits=logits,
        targets=targets,
        idx_to_class=idx_to_class,
        confidence_threshold=0.60,
    )
    assert metrics["top1_accuracy"] == 1.0
    assert metrics["top3_accuracy"] == 1.0
    assert metrics["macro_f1"] == 1.0
    assert len(metrics["per_class_metrics"]) == 4
    assert cm.shape == (4, 4)
    assert np.trace(cm) == 4


def test_evaluate_model_plantvillage_vs_plantdoc_and_confusion_matrix(tmp_path: Path):
    """
    Verify evaluate_model runs ONNX inference on both PlantVillage and PlantDoc,
    saves ml/experiments/confusion_matrix.png, and computes the lab-to-field drop.
    """
    pv_dir = tmp_path / "plantvillage"
    pd_dir = tmp_path / "plantdoc"

    generate_toy_dataset_on_disk(
        target_dir=pv_dir,
        classes=PLANTVILLAGE_CLASSES[:6],
        images_per_class=6,
        image_size=224,
        seed=42,
    )
    generate_toy_dataset_on_disk(
        target_dir=pd_dir,
        classes=list(PLANTDOC_TO_PLANTVILLAGE_MAP.keys())[:4],
        images_per_class=3,
        image_size=224,
        seed=43,
    )

    cm_png = tmp_path / "confusion_matrix.png"
    report_json = tmp_path / "evaluation_report.json"

    report = evaluate_model(
        plantvillage_dir=pv_dir,
        plantdoc_dir=pd_dir,
        batch_size=8,
        num_workers=0,
        confusion_matrix_path=cm_png,
        report_json_path=report_json,
    )

    assert cm_png.exists()
    with Image.open(cm_png) as img:
        assert img.format == "PNG"
        assert img.width > 200 and img.height > 200

    assert report_json.exists()
    assert "plantvillage_test" in report
    assert "plantdoc_field" in report
    gap = report["lab_to_field_domain_generalization"]
    assert "top1_accuracy_drop" in gap
    assert "top1_accuracy_drop_percentage_points" in gap
    assert "ece_increase_in_field" in gap


def test_model_card_exists_and_complete():
    """Verify docs/MODEL_CARD.md exists and documents required sections."""
    card_path = REPO_ROOT / "docs" / "MODEL_CARD.md"
    assert card_path.exists()
    text = card_path.read_text(encoding="utf-8")
    for required_term in [
        "MobileNetV3-Small",
        "PlantVillage",
        "PlantDoc",
        "Expected Calibration Error",
        "Out-of-Distribution",
        "0.60",
        "224",
    ]:
        assert required_term in text
