"""Unit tests for ml/experiments/train_leaf_classifier.py utilities, splits, ECE, abstention, and smoke run."""
import csv
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image
import pytest
torch = pytest.importorskip("torch")
nn = pytest.importorskip("torch.nn")
pytest.importorskip("torchvision")
pytest.importorskip("sklearn")

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ml.experiments.train_leaf_classifier import (  # noqa: E402
    ABSTAIN_LABEL,
    build_eval_transforms,
    build_model,
    build_train_transforms,
    compute_ece,
    evaluate_logits,
    predict_with_abstention,
    set_seed,
    stratified_split_indices,
    train_and_evaluate,
)


def _create_synthetic_image_folder(root: Path, classes: list[str], per_class: int, seed: int = 0) -> None:
    rng = np.random.default_rng(seed)
    for cls_idx, cls_name in enumerate(classes):
        cls_dir = root / cls_name
        cls_dir.mkdir(parents=True, exist_ok=True)
        for i in range(per_class):
            arr = rng.integers(0, 255, size=(32, 32, 3), dtype=np.uint8)
            arr[..., cls_idx % 3] = 200
            Image.fromarray(arr).save(cls_dir / f"sample_{i}.jpg")


def test_stratified_split_is_deterministic_and_balanced():
    # 3 classes x 20 samples = 60 total -> 70/15/15 = 42 / 9 / 9 (14 / 3 / 3 per class)
    targets = [0] * 20 + [1] * 20 + [2] * 20
    tr1, va1, te1 = stratified_split_indices(targets, seed=42)
    tr2, va2, te2 = stratified_split_indices(targets, seed=42)

    assert (tr1, va1, te1) == (tr2, va2, te2)
    assert len(tr1) == 42
    assert len(va1) == 9
    assert len(te1) == 9

    # Disjoint and complete coverage
    assert set(tr1).isdisjoint(va1)
    assert set(tr1).isdisjoint(te1)
    assert set(va1).isdisjoint(te1)
    assert set(tr1) | set(va1) | set(te1) == set(range(60))

    # Each class preserves 14 / 3 / 3 counts
    for cls in (0, 1, 2):
        assert sum(1 for i in tr1 if targets[i] == cls) == 14
        assert sum(1 for i in va1 if targets[i] == cls) == 3
        assert sum(1 for i in te1 if targets[i] == cls) == 3


def test_ece_and_predict_with_abstention():
    classes = ["Tomato___healthy", "Tomato___Early_blight", "Potato___Late_blight"]

    # Perfectly calibrated toy predictions: confidence 0.80 and 4/5 = 0.80 accuracy -> ECE = 0.0
    probs_cal = np.array([
        [0.80, 0.10, 0.10],
        [0.80, 0.10, 0.10],
        [0.80, 0.10, 0.10],
        [0.80, 0.10, 0.10],
        [0.80, 0.10, 0.10],
    ])
    targets_cal = np.array([0, 0, 0, 0, 1])
    assert compute_ece(probs_cal, targets_cal, n_bins=10) == pytest.approx(0.0, abs=1e-9)

    # Completely overconfident wrong predictions -> confidence 0.90, acc 0.0 -> ECE = 0.90
    probs_bad = np.array([[0.90, 0.05, 0.05], [0.90, 0.05, 0.05]])
    targets_bad = np.array([1, 2])
    assert compute_ece(probs_bad, targets_bad, n_bins=10) == pytest.approx(0.90, abs=1e-9)

    # Single low-confidence vector (< 0.65) -> abstain
    low_conf = np.array([0.50, 0.30, 0.20])
    res_low = predict_with_abstention(low_conf, classes, confidence_threshold=0.65)
    assert res_low["status"] == "abstain"
    assert res_low["label"] == ABSTAIN_LABEL
    assert res_low["predicted_index"] == -1
    assert res_low["confidence"] == pytest.approx(0.50)

    # Single high-confidence vector (>= 0.65) -> confident
    high_conf = np.array([0.10, 0.82, 0.08])
    res_high = predict_with_abstention(high_conf, classes, confidence_threshold=0.65)
    assert res_high["status"] == "confident"
    assert res_high["label"] == "Tomato___Early_blight"
    assert res_high["predicted_index"] == 1
    assert res_high["confidence"] == pytest.approx(0.82)

    # Batch mode
    batch_res = predict_with_abstention(np.vstack([low_conf, high_conf]), classes, confidence_threshold=0.65)
    assert len(batch_res) == 2
    assert batch_res[0]["status"] == "abstain"
    assert batch_res[1]["status"] == "confident"

    # evaluate_logits smoke check
    logits = np.array([[5.0, 0.0, 0.0], [0.1, 0.2, 0.0]])
    metrics = evaluate_logits(logits, [0, 2], classes, confidence_threshold=0.65)
    assert metrics["top1_accuracy"] == pytest.approx(0.5)
    assert metrics["abstention_rate"] == pytest.approx(0.5)
    assert len(metrics["confusion_matrix"]) == 3


def test_supported_architectures_and_transforms():
    set_seed(42)
    for arch in ("mobilenet_v3_small", "mobilenet_v3_large", "efficientnet_b0"):
        model = build_model(arch=arch, num_classes=4, pretrained=False)
        assert isinstance(model.classifier[-1], nn.Linear)
        assert model.classifier[-1].out_features == 4

    train_tf = build_train_transforms(224)
    eval_tf = build_eval_transforms(224)
    img = Image.new("RGB", (64, 64), color=(10, 120, 30))
    assert train_tf(img).shape == (3, 224, 224)
    assert eval_tf(img).shape == (3, 224, 224)


def test_train_and_evaluate_smoke_and_onnx_export(tmp_path: Path):
    classes = ["class_a", "class_b", "class_c"]
    data_dir = tmp_path / "plantvillage_toy"
    field_dir = tmp_path / "plantdoc_toy"
    out_dir = tmp_path / "run_out"

    _create_synthetic_image_folder(data_dir, classes, per_class=10, seed=1)
    _create_synthetic_image_folder(field_dir, classes, per_class=3, seed=2)

    report = train_and_evaluate(
        data_dir=data_dir,
        eval_field_dir=field_dir,
        out_dir=out_dir,
        arch="mobilenet_v3_small",
        epochs=1,
        batch_size=8,
        lr=1e-3,
        seed=42,
        num_workers=0,
        pretrained=False,
        export_onnx=True,
        device_str="cpu",
    )

    assert (out_dir / "metrics.csv").is_file()
    assert (out_dir / "test_report.json").is_file()
    assert (out_dir / "best_leaf_classifier.pt").is_file()
    assert (out_dir / "leaf_classifier.onnx").is_file()

    with (out_dir / "metrics.csv").open("r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 1
    for col in ("epoch", "train_loss", "train_acc", "val_acc"):
        assert col in rows[0]

    loaded_report = json.loads((out_dir / "test_report.json").read_text(encoding="utf-8"))
    assert "test" in loaded_report
    assert "field_eval" in loaded_report
    assert "generalization_gap" in loaded_report
    for key in ("top1_accuracy", "macro_f1", "per_class", "confusion_matrix", "ece"):
        assert key in loaded_report["test"]
        assert key in loaded_report["field_eval"]


def test_no_api_scan_or_backend_wiring():
    """Ensure train_leaf_classifier.py is not wired into /api/scan or backend production code."""
    import ast

    backend_main = (REPO_ROOT / "backend" / "main.py").read_text(encoding="utf-8")
    ensemble_svc = (REPO_ROOT / "backend" / "services" / "ensemble_service.py").read_text(encoding="utf-8")
    script_src = (REPO_ROOT / "ml" / "experiments" / "train_leaf_classifier.py").read_text(encoding="utf-8")

    assert "train_leaf_classifier" not in backend_main
    assert "train_leaf_classifier" not in ensemble_svc
    assert "/api/scan" not in script_src

    tree = ast.parse(script_src)
    imported_roots: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imported_roots.add(alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported_roots.add(node.module.split(".")[0])

    assert imported_roots.isdisjoint({"backend", "services", "routers", "fastapi"})
