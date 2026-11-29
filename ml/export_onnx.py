"""
Phase 3.1 — Task 2: ONNX Export & CPU Latency Benchmark (ml/export_onnx.py)

Key Features:
- Loads the best PyTorch checkpoint (default: models/best_leaf_classifier.pt)
  and exports it to models/leaf_classifier.onnx with dynamic batch axes (batch_size).
- Saves companion metadata (models/leaf_classifier_meta.json) with class mappings
  and OOD abstention gate thresholds.
- Verifies ONNX model execution and dynamic batching (batch_size=1, batch_size=4)
  using onnxruntime on CPU, checking numerical parity with PyTorch.
- Benchmarks and reports CPU inference latency (mean, p50, p95 in ms, and speedup)
  comparing PyTorch vs. onnxruntime CPUExecutionProvider.
"""

from __future__ import annotations

import argparse
import inspect
import json
import logging
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import onnxruntime as ort
import torch
import torch.nn as nn

from ml.dataset import DEFAULT_IMAGE_SIZE, DEFAULT_SEED, PLANTVILLAGE_CLASSES, set_seed
from ml.train import (
    DEFAULT_CHECKPOINT_PATH,
    DEFAULT_CONFIDENCE_THRESHOLD,
    DEFAULT_ENERGY_THRESHOLD,
    NUM_CLASSES,
    OOD_ABSTAIN_LABEL,
    apply_ood_abstention_gate,
    build_classifier,
)

logger = logging.getLogger(__name__)

DEFAULT_ONNX_PATH: Path = Path("models/leaf_classifier.onnx")
DEFAULT_META_PATH: Path = Path("models/leaf_classifier_meta.json")


def load_pytorch_checkpoint(
    checkpoint_path: str | Path = DEFAULT_CHECKPOINT_PATH,
    arch: str = "mobilenet_v3_small",
    num_classes: int = NUM_CLASSES,
    allow_uninitialized: bool = False,
) -> Tuple[nn.Module, Dict[str, Any]]:
    """
    Load a trained PyTorch classifier checkpoint on CPU in eval mode.
    If `allow_uninitialized=True` and the checkpoint does not exist yet, builds a
    fresh model for smoke testing the ONNX export pipeline.
    """
    ckpt_file = Path(checkpoint_path)
    if ckpt_file.exists():
        ckpt = torch.load(ckpt_file, map_location="cpu", weights_only=False)
        ckpt_arch = str(ckpt.get("arch", arch))
        ckpt_num_classes = int(ckpt.get("num_classes", num_classes))
        model = build_classifier(
            arch=ckpt_arch,
            num_classes=ckpt_num_classes,
            pretrained=False,
        )
        model.load_state_dict(ckpt["state_dict"])
        model.eval()
        metadata = {
            "arch": ckpt_arch,
            "num_classes": ckpt_num_classes,
            "class_to_idx": ckpt.get(
                "class_to_idx",
                {c: i for i, c in enumerate(PLANTVILLAGE_CLASSES[:ckpt_num_classes])},
            ),
            "idx_to_class": {
                int(k): str(v)
                for k, v in ckpt.get(
                    "idx_to_class",
                    {i: c for i, c in enumerate(PLANTVILLAGE_CLASSES[:ckpt_num_classes])},
                ).items()
            },
            "confidence_threshold": float(
                ckpt.get("confidence_threshold", DEFAULT_CONFIDENCE_THRESHOLD)
            ),
            "energy_threshold": ckpt.get("energy_threshold", DEFAULT_ENERGY_THRESHOLD),
            "ood_abstain_label": str(ckpt.get("ood_abstain_label", OOD_ABSTAIN_LABEL)),
            "best_val_loss": ckpt.get("best_val_loss"),
            "best_val_acc": ckpt.get("best_val_acc"),
            "epoch": ckpt.get("epoch"),
        }
        return model, metadata

    if not allow_uninitialized:
        raise FileNotFoundError(
            f"Checkpoint not found at '{ckpt_file}'. Train a model first with ml/train.py "
            "or pass --allow_uninitialized for smoke testing."
        )

    logger.warning(
        "Checkpoint '%s' not found; building fresh '%s' model for ONNX export verification.",
        ckpt_file,
        arch,
    )
    model = build_classifier(arch=arch, num_classes=num_classes, pretrained=False)
    model.eval()
    classes = PLANTVILLAGE_CLASSES[:num_classes]
    metadata = {
        "arch": arch,
        "num_classes": num_classes,
        "class_to_idx": {c: i for i, c in enumerate(classes)},
        "idx_to_class": {i: c for i, c in enumerate(classes)},
        "confidence_threshold": DEFAULT_CONFIDENCE_THRESHOLD,
        "energy_threshold": DEFAULT_ENERGY_THRESHOLD,
        "ood_abstain_label": OOD_ABSTAIN_LABEL,
        "best_val_loss": None,
        "best_val_acc": None,
        "epoch": 0,
    }
    return model, metadata


def export_to_onnx(
    model: nn.Module,
    onnx_path: str | Path = DEFAULT_ONNX_PATH,
    meta_path: Optional[str | Path] = DEFAULT_META_PATH,
    metadata: Optional[Dict[str, Any]] = None,
    image_size: int = DEFAULT_IMAGE_SIZE,
    opset_version: int = 17,
) -> Path:
    """
    Export PyTorch classifier to ONNX with dynamic batch_size axis on both
    input ('input') and output ('logits').
    """
    out_file = Path(onnx_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)

    model = model.cpu().eval()
    dummy_input = torch.randn(1, 3, image_size, image_size, dtype=torch.float32)

    export_kwargs: Dict[str, Any] = {
        "export_params": True,
        "opset_version": opset_version,
        "do_constant_folding": True,
        "input_names": ["input"],
        "output_names": ["logits"],
        "dynamic_axes": {
            "input": {0: "batch_size"},
            "logits": {0: "batch_size"},
        },
    }
    # In PyTorch 2.5+, explicitly set dynamo=False to use the self-contained
    # single-file exporter with dynamic_axes compatibility.
    sig = inspect.signature(torch.onnx.export)
    if "dynamo" in sig.parameters:
        export_kwargs["dynamo"] = False

    import warnings

    with warnings.catch_warnings(), torch.no_grad():
        warnings.filterwarnings("ignore", category=DeprecationWarning)
        torch.onnx.export(model, dummy_input, str(out_file), **export_kwargs)

    if meta_path is not None and metadata is not None:
        meta_file = Path(meta_path)
        meta_file.parent.mkdir(parents=True, exist_ok=True)
        serializable_meta = dict(metadata)
        if "idx_to_class" in serializable_meta:
            serializable_meta["idx_to_class"] = {
                str(k): str(v) for k, v in serializable_meta["idx_to_class"].items()
            }
        meta_file.write_text(json.dumps(serializable_meta, indent=2), encoding="utf-8")

    return out_file


def create_ort_session(onnx_path: str | Path = DEFAULT_ONNX_PATH) -> ort.InferenceSession:
    """Create an optimized CPU ONNX Runtime InferenceSession bounded for 8 GB RAM."""
    sess_options = ort.SessionOptions()
    sess_options.intra_op_num_threads = 2
    sess_options.inter_op_num_threads = 1
    sess_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    return ort.InferenceSession(
        str(onnx_path),
        sess_options=sess_options,
        providers=["CPUExecutionProvider"],
    )


def verify_and_benchmark_onnx(
    model: nn.Module,
    onnx_path: str | Path = DEFAULT_ONNX_PATH,
    image_size: int = DEFAULT_IMAGE_SIZE,
    warmup_runs: int = 5,
    benchmark_runs: int = 25,
    seed: int = DEFAULT_SEED,
) -> Dict[str, Any]:
    """
    Verify dynamic batch inference (batch_size=1 and batch_size=4), numerical parity
    between PyTorch and ONNX Runtime, OOD gate integration, and CPU latency benchmarks.
    """
    set_seed(seed)
    model = model.cpu().eval()
    session = create_ort_session(onnx_path)

    # 1. Verify dynamic batch axis (batch_size = 1 and batch_size = 4)
    input_b1 = torch.randn(1, 3, image_size, image_size, dtype=torch.float32)
    input_b4 = torch.randn(4, 3, image_size, image_size, dtype=torch.float32)

    with torch.no_grad():
        pt_out_b1 = model(input_b1).numpy()
        pt_out_b4 = model(input_b4).numpy()

    ort_out_b1 = session.run(["logits"], {"input": input_b1.numpy()})[0]
    ort_out_b4 = session.run(["logits"], {"input": input_b4.numpy()})[0]

    max_abs_diff_b1 = float(np.max(np.abs(pt_out_b1 - ort_out_b1)))
    max_abs_diff_b4 = float(np.max(np.abs(pt_out_b4 - ort_out_b4)))

    if not np.allclose(pt_out_b1, ort_out_b1, atol=1e-4, rtol=1e-3):
        raise RuntimeError(f"ONNX parity check failed for batch_size=1: max_diff={max_abs_diff_b1}")
    if not np.allclose(pt_out_b4, ort_out_b4, atol=1e-4, rtol=1e-3):
        raise RuntimeError(f"ONNX parity check failed for batch_size=4: max_diff={max_abs_diff_b4}")

    # Verify OOD gate works seamlessly on ONNX Runtime output logits
    ood_preds = apply_ood_abstention_gate(ort_out_b1)

    # 2. Warmup runs (single-image latency, batch_size=1)
    bench_input_pt = torch.randn(1, 3, image_size, image_size, dtype=torch.float32)
    bench_input_np = bench_input_pt.numpy()

    with torch.no_grad():
        for _ in range(warmup_runs):
            _ = model(bench_input_pt)
    for _ in range(warmup_runs):
        _ = session.run(["logits"], {"input": bench_input_np})

    # 3. Timed PyTorch CPU inference
    pt_latencies_ms: List[float] = []
    with torch.no_grad():
        for _ in range(benchmark_runs):
            t0 = time.perf_counter()
            _ = model(bench_input_pt)
            pt_latencies_ms.append((time.perf_counter() - t0) * 1000.0)

    # 4. Timed ONNX Runtime CPU inference
    ort_latencies_ms: List[float] = []
    for _ in range(benchmark_runs):
        t0 = time.perf_counter()
        _ = session.run(["logits"], {"input": bench_input_np})
        ort_latencies_ms.append((time.perf_counter() - t0) * 1000.0)

    pt_mean = float(np.mean(pt_latencies_ms))
    pt_p50 = float(np.percentile(pt_latencies_ms, 50))
    pt_p95 = float(np.percentile(pt_latencies_ms, 95))

    ort_mean = float(np.mean(ort_latencies_ms))
    ort_p50 = float(np.percentile(ort_latencies_ms, 50))
    ort_p95 = float(np.percentile(ort_latencies_ms, 95))

    speedup = pt_mean / max(ort_mean, 1e-6)

    return {
        "onnx_path": str(Path(onnx_path)),
        "onnx_size_mb": round(Path(onnx_path).stat().st_size / (1024 * 1024), 3),
        "providers": session.get_providers(),
        "dynamic_batch_verified": {
            "batch_1_shape": list(ort_out_b1.shape),
            "batch_4_shape": list(ort_out_b4.shape),
            "max_abs_diff_b1": round(max_abs_diff_b1, 7),
            "max_abs_diff_b4": round(max_abs_diff_b4, 7),
        },
        "sample_ood_gate_result": {
            "predicted_label": ood_preds[0].predicted_label,
            "confidence": ood_preds[0].confidence,
            "energy_score": ood_preds[0].energy_score,
            "abstained": ood_preds[0].abstained,
        },
        "latency_benchmark_cpu_ms": {
            "runs": benchmark_runs,
            "pytorch_cpu": {
                "mean_ms": round(pt_mean, 3),
                "p50_ms": round(pt_p50, 3),
                "p95_ms": round(pt_p95, 3),
            },
            "onnxruntime_cpu": {
                "mean_ms": round(ort_mean, 3),
                "p50_ms": round(ort_p50, 3),
                "p95_ms": round(ort_p95, 3),
            },
            "speedup_factor": round(speedup, 2),
        },
    }


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Export trained leaf disease classifier to ONNX and benchmark CPU latency."
    )
    parser.add_argument(
        "--checkpoint_path",
        type=str,
        default=str(DEFAULT_CHECKPOINT_PATH),
        help="Path to PyTorch model checkpoint.",
    )
    parser.add_argument(
        "--onnx_path",
        type=str,
        default=str(DEFAULT_ONNX_PATH),
        help="Destination path for exported ONNX model (default: models/leaf_classifier.onnx).",
    )
    parser.add_argument(
        "--meta_path",
        type=str,
        default=str(DEFAULT_META_PATH),
        help="Destination path for companion JSON metadata.",
    )
    parser.add_argument(
        "--arch",
        type=str,
        default="mobilenet_v3_small",
        choices=["mobilenet_v3_small", "efficientnet_b0"],
    )
    parser.add_argument("--image_size", type=int, default=DEFAULT_IMAGE_SIZE)
    parser.add_argument("--warmup_runs", type=int, default=5)
    parser.add_argument("--benchmark_runs", type=int, default=25)
    parser.add_argument(
        "--allow_uninitialized",
        action="store_true",
        help="Allow exporting a freshly initialized model if checkpoint does not exist yet.",
    )
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    args = parse_args(argv)

    model, metadata = load_pytorch_checkpoint(
        checkpoint_path=args.checkpoint_path,
        arch=args.arch,
        allow_uninitialized=args.allow_uninitialized,
    )

    export_to_onnx(
        model=model,
        onnx_path=args.onnx_path,
        meta_path=args.meta_path,
        metadata=metadata,
        image_size=args.image_size,
    )

    report = verify_and_benchmark_onnx(
        model=model,
        onnx_path=args.onnx_path,
        image_size=args.image_size,
        warmup_runs=args.warmup_runs,
        benchmark_runs=args.benchmark_runs,
    )
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
