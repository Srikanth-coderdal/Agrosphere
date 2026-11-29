"""
Phase 3.2 — Dummy ONNX Exporter & Class Mapping Generator (ml/export_dummy_onnx.py)

Generates a minimal dummy ONNX model (`models/leaf_classifier.onnx`) and companion
class mappings (`models/leaf_classifier_meta.json` and `models/class_indices.json`)
matching the exact contract of `backend/services/ensemble_service.py`:
- ONNX model path: `models/leaf_classifier.onnx`
- Input tensor name: `"input"`, shape: `[batch_size, 3, 224, 224]`, dtype: `float32`
- Output tensor name: `"logits"`, shape: `[batch_size, 38]`, dtype: `float32`
- Class mapping files: `models/leaf_classifier_meta.json` and `models/class_indices.json`
"""

from __future__ import annotations

import argparse
import inspect
import io
import json
import sys
import warnings
from pathlib import Path
from typing import Dict, Optional, Sequence

import torch
import torch.nn as nn
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parent.parent
BACKEND_DIR = REPO_ROOT / "backend"
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from ml.dataset import DEFAULT_IMAGE_SIZE, DEFAULT_SEED, PLANTVILLAGE_CLASSES, set_seed
from ml.train import DEFAULT_CONFIDENCE_THRESHOLD, OOD_ABSTAIN_LABEL

DEFAULT_ONNX_PATH = REPO_ROOT / "models" / "leaf_classifier.onnx"
DEFAULT_META_PATH = REPO_ROOT / "models" / "leaf_classifier_meta.json"
DEFAULT_CLASS_INDICES_PATH = REPO_ROOT / "models" / "class_indices.json"


class MinimalLeafClassifierNet(nn.Module):
    """
    Ultra-lightweight CNN (`AdaptiveAvgPool2d` + `Linear`) that accepts
    `[batch_size, 3, 224, 224]` float32 tensors and outputs `[batch_size, 38]` logits.
    Suitable for rapid CI/local dummy ONNX verification within an 8 GB RAM budget.
    """

    def __init__(self, num_classes: int = 38) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=3, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
        )
        self.classifier = nn.Linear(16, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feats = self.features(x)
        return self.classifier(feats)


def export_dummy_onnx(
    onnx_path: str | Path = DEFAULT_ONNX_PATH,
    meta_path: str | Path = DEFAULT_META_PATH,
    class_indices_path: str | Path = DEFAULT_CLASS_INDICES_PATH,
    image_size: int = DEFAULT_IMAGE_SIZE,
    seed: int = DEFAULT_SEED,
) -> Dict[str, str]:
    """
    Export the minimal dummy ONNX model and class index mappings, and verify
    execution via `LocalONNXClassifier`.
    """
    set_seed(seed)
    num_classes = len(PLANTVILLAGE_CLASSES)
    model = MinimalLeafClassifierNet(num_classes=num_classes).cpu().eval()

    onnx_file = Path(onnx_path)
    meta_file = Path(meta_path)
    indices_file = Path(class_indices_path)

    onnx_file.parent.mkdir(parents=True, exist_ok=True)
    meta_file.parent.mkdir(parents=True, exist_ok=True)
    indices_file.parent.mkdir(parents=True, exist_ok=True)

    dummy_input = torch.randn(1, 3, image_size, image_size, dtype=torch.float32)

    export_kwargs = {
        "export_params": True,
        "opset_version": 17,
        "do_constant_folding": True,
        "input_names": ["input"],
        "output_names": ["logits"],
        "dynamic_axes": {
            "input": {0: "batch_size"},
            "logits": {0: "batch_size"},
        },
    }
    sig = inspect.signature(torch.onnx.export)
    if "dynamo" in sig.parameters:
        export_kwargs["dynamo"] = False

    with warnings.catch_warnings(), torch.no_grad():
        warnings.filterwarnings("ignore", category=DeprecationWarning)
        torch.onnx.export(model, dummy_input, str(onnx_file), **export_kwargs)

    class_to_idx = {cls_name: i for i, cls_name in enumerate(PLANTVILLAGE_CLASSES)}
    idx_to_class = {str(i): cls_name for i, cls_name in enumerate(PLANTVILLAGE_CLASSES)}

    metadata = {
        "arch": "minimal_dummy_cnn",
        "num_classes": num_classes,
        "input_name": "input",
        "input_shape": [1, 3, image_size, image_size],
        "input_dtype": "float32",
        "output_name": "logits",
        "output_shape": [1, num_classes],
        "class_to_idx": class_to_idx,
        "idx_to_class": idx_to_class,
        "confidence_threshold": DEFAULT_CONFIDENCE_THRESHOLD,
        "energy_threshold": None,
        "ood_abstain_label": OOD_ABSTAIN_LABEL,
    }
    meta_file.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    indices_file.write_text(json.dumps(idx_to_class, indent=2), encoding="utf-8")

    # Smoke-verify with LocalONNXClassifier from backend/services/ensemble_service.py
    from services.ensemble_service import LocalONNXClassifier

    clf = LocalONNXClassifier(
        onnx_path=onnx_file,
        meta_path=meta_file,
        class_indices_path=indices_file,
    )
    buf = io.BytesIO()
    Image.new("RGB", (image_size, image_size), color=(50, 160, 50)).save(buf, format="JPEG")
    pred = clf.predict(buf.getvalue())

    return {
        "onnx_path": str(onnx_file),
        "meta_path": str(meta_file),
        "class_indices_path": str(indices_file),
        "model_ready": str(clf.is_ready()),
        "sample_prediction_label": pred.label,
        "sample_confidence": f"{pred.confidence:.4f}",
    }


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate a minimal dummy ONNX leaf classifier and class mappings."
    )
    parser.add_argument("--onnx_path", type=str, default=str(DEFAULT_ONNX_PATH))
    parser.add_argument("--meta_path", type=str, default=str(DEFAULT_META_PATH))
    parser.add_argument(
        "--class_indices_path",
        type=str,
        default=str(DEFAULT_CLASS_INDICES_PATH),
    )
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    result = export_dummy_onnx(
        onnx_path=args.onnx_path,
        meta_path=args.meta_path,
        class_indices_path=args.class_indices_path,
    )
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
