"""Unit and smoke tests for Phase 3.1 Task 2: ml/train.py and ml/export_onnx.py."""

import csv
import sys
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
nn = pytest.importorskip("torch.nn")
pytest.importorskip("torchvision")
pytest.importorskip("sklearn")
pytest.importorskip("onnx")
pytest.importorskip("onnxscript")

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ml.dataset import PLANTVILLAGE_CLASSES, generate_toy_dataset_on_disk
from ml.export_onnx import (
    export_to_onnx,
    load_pytorch_checkpoint,
    verify_and_benchmark_onnx,
)
from ml.train import (
    DEFAULT_CONFIDENCE_THRESHOLD,
    NUM_CLASSES,
    OOD_ABSTAIN_LABEL,
    EarlyStopping,
    apply_ood_abstention_gate,
    build_classifier,
    run_training,
)


def test_build_classifier_architectures():
    """Verify MobileNetV3-Small and EfficientNet-B0 replace final linear layer with 38 classes."""
    assert NUM_CLASSES == 38

    mbv3 = build_classifier(arch="mobilenet_v3_small", num_classes=38, pretrained=False)
    assert isinstance(mbv3.classifier[-1], nn.Linear)
    assert mbv3.classifier[-1].out_features == 38

    effb0 = build_classifier(arch="efficientnet_b0", num_classes=38, pretrained=False)
    assert isinstance(effb0.classifier[-1], nn.Linear)
    assert effb0.classifier[-1].out_features == 38


def test_early_stopping_patience_5():
    """Verify EarlyStopping monitors validation loss with a patience of 5 epochs."""
    stopper = EarlyStopping(patience=5)
    assert stopper.step(1.50) is True
    assert stopper.should_stop is False

    # 4 non-improving epochs -> should not stop yet
    for loss in [1.55, 1.60, 1.52, 1.51]:
        assert stopper.step(loss) is False
        assert stopper.should_stop is False

    # 5th consecutive non-improving epoch -> triggers early stop
    assert stopper.step(1.53) is False
    assert stopper.should_stop is True


def test_ood_abstention_gate_confidence_and_energy():
    """
    Verify OOD gate abstains ('Uncertain / Non-plant leaf') when max softmax
    probability < 0.60 or when energy score > calibrated threshold.
    """
    assert DEFAULT_CONFIDENCE_THRESHOLD == 0.60

    # Uniform logits across 38 classes -> max prob = 1/38 (~0.0263) < 0.60 -> Abstain
    uniform_logits = torch.zeros(1, 38)
    res_uniform = apply_ood_abstention_gate(uniform_logits, confidence_threshold=0.60)[0]
    assert res_uniform.abstained is True
    assert res_uniform.predicted_label == OOD_ABSTAIN_LABEL
    assert res_uniform.predicted_index == -1
    assert res_uniform.confidence < 0.60

    # Peaked logits on class index 2 -> max prob > 0.99 >= 0.60 -> Confident diagnosis
    peaked_logits = torch.full((1, 38), -5.0)
    peaked_logits[0, 2] = 10.0
    res_peaked = apply_ood_abstention_gate(peaked_logits, confidence_threshold=0.60)[0]
    assert res_peaked.abstained is False
    assert res_peaked.predicted_label == PLANTVILLAGE_CLASSES[2]
    assert res_peaked.predicted_index == 2
    assert res_peaked.confidence >= 0.60

    # Energy threshold gate: force abstention if energy_score exceeds threshold
    res_energy_gated = apply_ood_abstention_gate(
        peaked_logits,
        confidence_threshold=0.60,
        energy_threshold=-20.0,  # peaked_logits has energy ~ -10.0 > -20.0
    )[0]
    assert res_energy_gated.abstained is True
    assert res_energy_gated.predicted_label == OOD_ABSTAIN_LABEL


def test_training_csv_logging_and_onnx_export(tmp_path: Path):
    """
    Run a fast smoke test of training, CSV history logging, checkpoint saving,
    ONNX export with dynamic batch axes, and CPU latency benchmarking.
    """
    toy_dir = tmp_path / "toy_pv"
    subset_classes = PLANTVILLAGE_CLASSES[:4]
    generate_toy_dataset_on_disk(
        target_dir=toy_dir,
        classes=subset_classes,
        images_per_class=6,
        image_size=224,
        seed=42,
    )

    history_csv = tmp_path / "experiments" / "training_history.csv"
    ckpt_path = tmp_path / "models" / "best_leaf_classifier.pt"
    onnx_path = tmp_path / "models" / "leaf_classifier.onnx"
    meta_path = tmp_path / "models" / "leaf_classifier_meta.json"

    summary = run_training(
        data_dir=toy_dir,
        arch="mobilenet_v3_small",
        epochs=2,
        batch_size=8,
        num_workers=0,
        lr=1e-3,
        patience=5,
        pretrained=False,
        device_str="cpu",
        history_csv=history_csv,
        checkpoint_path=ckpt_path,
    )

    assert summary["epochs_completed"] == 2
    assert history_csv.exists()
    assert ckpt_path.exists()

    with history_csv.open("r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 2
    for col in ("epoch", "train_loss", "train_acc", "val_loss", "val_acc", "learning_rate"):
        assert col in rows[0]

    model, metadata = load_pytorch_checkpoint(checkpoint_path=ckpt_path)
    export_to_onnx(
        model=model,
        onnx_path=onnx_path,
        meta_path=meta_path,
        metadata=metadata,
    )
    assert onnx_path.exists()
    assert meta_path.exists()

    bench = verify_and_benchmark_onnx(
        model=model,
        onnx_path=onnx_path,
        warmup_runs=2,
        benchmark_runs=5,
    )
    assert bench["dynamic_batch_verified"]["batch_1_shape"] == [1, 38]
    assert bench["dynamic_batch_verified"]["batch_4_shape"] == [4, 38]
    assert bench["latency_benchmark_cpu_ms"]["onnxruntime_cpu"]["mean_ms"] > 0
    assert bench["latency_benchmark_cpu_ms"]["pytorch_cpu"]["mean_ms"] > 0
