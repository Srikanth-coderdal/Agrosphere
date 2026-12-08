"""
Phase 3.1 — Reproducible PyTorch Training, Evaluation & ONNX Export Script
for the AgroSphere Plant-Disease Classifier (ml/experiments/train_leaf_classifier.py).

Designed to run standalone on Kaggle GPU or locally on CPU (8 GB RAM safe via lazy PIL loading).
Does NOT make external network calls and does NOT modify or wire production routes.
"""
from __future__ import annotations

import argparse
import copy
import csv
import json
import logging
import os
import random
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
from PIL import Image
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support
from sklearn.model_selection import train_test_split
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from torchvision import datasets, models, transforms

logger = logging.getLogger(__name__)

SUPPORTED_ARCHS: Tuple[str, ...] = (
    "mobilenet_v3_small",
    "mobilenet_v3_large",
    "efficientnet_b0",
)
IMAGENET_MEAN: Tuple[float, float, float] = (0.485, 0.456, 0.406)
IMAGENET_STD: Tuple[float, float, float] = (0.229, 0.224, 0.225)
DEFAULT_IMAGE_SIZE: int = 224
DEFAULT_CONFIDENCE_THRESHOLD: float = 0.65
ABSTAIN_LABEL: str = "unsure_or_not_leaf"

# Optional mapping for common PlantDoc folder names to canonical PlantVillage class names
PLANTDOC_TO_PLANTVILLAGE: Dict[str, str] = {
    "Apple Scab Leaf": "Apple___Apple_scab",
    "Apple leaf": "Apple___healthy",
    "Apple rust leaf": "Apple___Cedar_apple_rust",
    "Bell_pepper leaf": "Pepper,_bell___healthy",
    "Bell_pepper leaf spot": "Pepper,_bell___Bacterial_spot",
    "Blueberry leaf": "Blueberry___healthy",
    "Cherry leaf": "Cherry_(including_sour)___healthy",
    "Corn Gray leaf spot": "Corn_(maize)___Cercospora_leaf_spot_Gray_leaf_spot",
    "Corn leaf blight": "Corn_(maize)___Northern_Leaf_Blight",
    "Corn rust leaf": "Corn_(maize)___Common_rust_",
    "Peach leaf": "Peach___healthy",
    "Potato leaf early blight": "Potato___Early_blight",
    "Potato leaf late blight": "Potato___Late_blight",
    "Potato leaf": "Potato___healthy",
    "Raspberry leaf": "Raspberry___healthy",
    "Soyabean leaf": "Soybean___healthy",
    "Soybean leaf": "Soybean___healthy",
    "Squash Powdery mildew leaf": "Squash___Powdery_mildew",
    "Strawberry leaf": "Strawberry___healthy",
    "Tomato Early blight leaf": "Tomato___Early_blight",
    "Tomato Septoria leaf spot": "Tomato___Septoria_leaf_spot",
    "Tomato leaf": "Tomato___healthy",
    "Tomato leaf bacterial spot": "Tomato___Bacterial_spot",
    "Tomato leaf late blight": "Tomato___Late_blight",
    "Tomato leaf mosaic virus": "Tomato___Tomato_mosaic_virus",
    "Tomato leaf yellow virus": "Tomato___Tomato_Yellow_Leaf_Curl_Virus",
    "Tomato mold leaf": "Tomato___Leaf_Mold",
    "Tomato two spotted spider mites leaf": "Tomato___Spider_mites_Two-spotted_spider_mite",
    "grape leaf": "Grape___healthy",
    "grape leaf black rot": "Grape___Black_rot",
}


def set_seed(seed: int = 42) -> None:
    """Enforce deterministic seeding across Python, NumPy, PyTorch CPU, and CUDA."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def stratified_split_indices(
    targets: Sequence[int],
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seed: int = 42,
) -> Tuple[List[int], List[int], List[int]]:
    """
    Create deterministic stratified train / val / test index splits (default 70/15/15).
    """
    if abs((train_ratio + val_ratio + test_ratio) - 1.0) > 1e-6:
        raise ValueError("train_ratio + val_ratio + test_ratio must sum to 1.0")
    if min(train_ratio, val_ratio, test_ratio) <= 0:
        raise ValueError("All split ratios must be strictly positive.")

    n_samples = len(targets)
    if n_samples < 3:
        raise ValueError("Need at least 3 samples for a 3-way stratified split.")

    indices = np.arange(n_samples)
    targets_arr = np.asarray(targets, dtype=np.int64)

    holdout_ratio = val_ratio + test_ratio
    train_idx, holdout_idx = train_test_split(
        indices,
        test_size=holdout_ratio,
        stratify=targets_arr,
        random_state=seed,
    )

    relative_test_ratio = test_ratio / holdout_ratio
    holdout_targets = targets_arr[holdout_idx]
    val_idx, test_idx = train_test_split(
        holdout_idx,
        test_size=relative_test_ratio,
        stratify=holdout_targets,
        random_state=seed,
    )

    return train_idx.tolist(), val_idx.tolist(), test_idx.tolist()


def compute_class_weights(targets: Sequence[int], num_classes: int) -> torch.Tensor:
    """Compute inverse-frequency class weights for CrossEntropyLoss."""
    counts = np.bincount(np.asarray(targets, dtype=np.int64), minlength=num_classes)
    total = float(len(targets))
    weights = np.array(
        [total / (num_classes * max(int(c), 1)) for c in counts],
        dtype=np.float32,
    )
    return torch.from_numpy(weights)


def build_train_transforms(image_size: int = DEFAULT_IMAGE_SIZE) -> transforms.Compose:
    """Phone-photo augmentations applied exclusively to the training split."""
    return transforms.Compose([
        transforms.RandomResizedCrop(image_size, scale=(0.75, 1.0)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.ColorJitter(brightness=0.25, contrast=0.25, saturation=0.25, hue=0.05),
        transforms.RandomApply(
            [transforms.GaussianBlur(kernel_size=3, sigma=(0.1, 1.5))],
            p=0.3,
        ),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])


def build_eval_transforms(image_size: int = DEFAULT_IMAGE_SIZE) -> transforms.Compose:
    """Deterministic resize, center crop, and normalization for val/test/field splits."""
    resize_size = int(round(image_size * 256 / 224))
    return transforms.Compose([
        transforms.Resize(resize_size),
        transforms.CenterCrop(image_size),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])


class PathTargetDataset(Dataset):
    """Lazy-loading RGB image dataset backed by (path, target) pairs."""

    def __init__(
        self,
        samples: Sequence[Tuple[Union[str, Path], int]],
        transform: Optional[transforms.Compose] = None,
    ) -> None:
        self.samples = [(str(p), int(t)) for p, t in samples]
        self.transform = transform

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        path, target = self.samples[idx]
        with Image.open(path) as img:
            rgb = img.convert("RGB")
        tensor = self.transform(rgb) if self.transform is not None else transforms.ToTensor()(rgb)
        return tensor, target


def build_model(
    arch: str = "mobilenet_v3_small",
    num_classes: int = 38,
    pretrained: bool = True,
) -> nn.Module:
    """
    Build MobileNetV3-Small, MobileNetV3-Large, or EfficientNet-B0 with an adapted
    classification head. Falls back cleanly to uninitialized weights if pretrained
    weights are not locally cached.
    """
    arch_norm = arch.strip().lower()
    if arch_norm not in SUPPORTED_ARCHS:
        raise ValueError(f"Unsupported arch '{arch}'. Expected one of {SUPPORTED_ARCHS}.")

    def _load(factory, weights_enum):
        if pretrained:
            try:
                return factory(weights=weights_enum)
            except Exception as exc:
                logger.warning(
                    "Pretrained weights unavailable locally for %s (%s); using weights=None.",
                    arch_norm,
                    exc,
                )
        return factory(weights=None)

    if arch_norm == "mobilenet_v3_small":
        model = _load(models.mobilenet_v3_small, models.MobileNet_V3_Small_Weights.DEFAULT)
    elif arch_norm == "mobilenet_v3_large":
        model = _load(models.mobilenet_v3_large, models.MobileNet_V3_Large_Weights.DEFAULT)
    else:
        model = _load(models.efficientnet_b0, models.EfficientNet_B0_Weights.DEFAULT)

    in_features = model.classifier[-1].in_features
    model.classifier[-1] = nn.Linear(in_features, num_classes)
    return model


def compute_ece(
    probs: Union[np.ndarray, torch.Tensor],
    targets: Union[np.ndarray, Sequence[int]],
    n_bins: int = 15,
) -> float:
    """
    Compute Expected Calibration Error (ECE) over `n_bins` equal-width confidence bins:
        ECE = sum_m (|B_m| / N) * |acc(B_m) - conf(B_m)|
    """
    probs_arr = probs.detach().cpu().numpy() if isinstance(probs, torch.Tensor) else np.asarray(probs, dtype=np.float64)
    targets_arr = np.asarray(targets, dtype=np.int64)
    if len(probs_arr) == 0:
        return 0.0
    if len(probs_arr) != len(targets_arr):
        raise ValueError("probs and targets must have the same number of samples.")

    confidences = np.max(probs_arr, axis=-1)
    predictions = np.argmax(probs_arr, axis=-1)
    accuracies = (predictions == targets_arr).astype(np.float64)

    bin_boundaries = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = float(len(targets_arr))

    for i in range(n_bins):
        low = bin_boundaries[i]
        high = bin_boundaries[i + 1]
        if i == 0:
            in_bin = (confidences >= low) & (confidences <= high)
        else:
            in_bin = (confidences > low) & (confidences <= high)

        count = int(np.sum(in_bin))
        if count > 0:
            avg_acc = float(np.mean(accuracies[in_bin]))
            avg_conf = float(np.mean(confidences[in_bin]))
            ece += (count / n) * abs(avg_acc - avg_conf)

    return float(ece)


def predict_with_abstention(
    probs: Union[np.ndarray, torch.Tensor, Sequence[float], Sequence[Sequence[float]]],
    classes: Sequence[str],
    confidence_threshold: float = DEFAULT_CONFIDENCE_THRESHOLD,
) -> Union[Dict[str, Any], List[Dict[str, Any]]]:
    """
    Confidence-based abstention helper for inference.
    When max probability < confidence_threshold, returns:
        status="abstain", label="unsure_or_not_leaf".
    Accepts either a 1D probability vector (returns dict) or 2D batch (returns list of dicts).
    """
    if not 0.0 <= confidence_threshold <= 1.0:
        raise ValueError(f"confidence_threshold must be in [0, 1], got {confidence_threshold}")
    if not classes:
        raise ValueError("classes must be a non-empty sequence of class labels.")

    arr = probs.detach().cpu().numpy() if isinstance(probs, torch.Tensor) else np.asarray(probs, dtype=np.float64)
    if arr.ndim == 1:
        rows = [arr]
        single = True
    elif arr.ndim == 2:
        rows = list(arr)
        single = False
    else:
        raise ValueError(f"Expected 1D or 2D probability array, got shape {arr.shape}.")

    results: List[Dict[str, Any]] = []
    for row in rows:
        if len(row) != len(classes):
            raise ValueError(f"Expected {len(classes)} class probabilities, got {len(row)}.")
        pred_idx = int(np.argmax(row))
        max_prob = float(row[pred_idx])
        if max_prob < confidence_threshold:
            results.append({
                "status": "abstain",
                "label": ABSTAIN_LABEL,
                "confidence": max_prob,
                "predicted_index": -1,
                "raw_top1_label": str(classes[pred_idx]),
                "threshold": float(confidence_threshold),
            })
        else:
            results.append({
                "status": "confident",
                "label": str(classes[pred_idx]),
                "confidence": max_prob,
                "predicted_index": pred_idx,
                "raw_top1_label": str(classes[pred_idx]),
                "threshold": float(confidence_threshold),
            })

    return results[0] if single else results


def evaluate_logits(
    logits: Union[np.ndarray, torch.Tensor],
    targets: Sequence[int],
    classes: Sequence[str],
    confidence_threshold: float = DEFAULT_CONFIDENCE_THRESHOLD,
    n_bins: int = 15,
) -> Dict[str, Any]:
    """Compute top-1 accuracy, macro F1, per-class P/R/F1, confusion matrix, ECE, and abstention rate."""
    logits_tensor = logits.detach().cpu().float() if isinstance(logits, torch.Tensor) else torch.from_numpy(np.asarray(logits)).float()
    probs = torch.softmax(logits_tensor, dim=-1).numpy()
    targets_arr = np.asarray(targets, dtype=np.int64)
    preds = np.argmax(probs, axis=-1)
    max_probs = np.max(probs, axis=-1)

    num_classes = len(classes)
    labels_range = list(range(num_classes))

    top1_acc = float(np.mean(preds == targets_arr)) if len(targets_arr) > 0 else 0.0
    precision_arr, recall_arr, f1_arr, support_arr = precision_recall_fscore_support(
        targets_arr,
        preds,
        labels=labels_range,
        zero_division=0,
    )
    _, _, macro_f1, _ = precision_recall_fscore_support(
        targets_arr,
        preds,
        average="macro",
        zero_division=0,
    )
    cm = confusion_matrix(targets_arr, preds, labels=labels_range).tolist()
    ece = compute_ece(probs, targets_arr, n_bins=n_bins)
    abstention_rate = float(np.mean(max_probs < confidence_threshold)) if len(targets_arr) > 0 else 0.0

    per_class = {
        str(classes[i]): {
            "precision": float(precision_arr[i]),
            "recall": float(recall_arr[i]),
            "f1": float(f1_arr[i]),
            "support": int(support_arr[i]),
        }
        for i in range(num_classes)
    }

    return {
        "num_samples": int(len(targets_arr)),
        "top1_accuracy": top1_acc,
        "macro_f1": float(macro_f1),
        "ece": ece,
        "abstention_rate": abstention_rate,
        "per_class": per_class,
        "confusion_matrix": cm,
    }


def _collect_logits_and_targets(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
) -> Tuple[np.ndarray, np.ndarray]:
    model.eval()
    all_logits: List[np.ndarray] = []
    all_targets: List[np.ndarray] = []
    with torch.no_grad():
        for inputs, targets in loader:
            inputs = inputs.to(device, non_blocking=torch.cuda.is_available())
            logits = model(inputs)
            all_logits.append(logits.cpu().numpy())
            all_targets.append(targets.numpy())
    if not all_logits:
        return np.empty((0, 0), dtype=np.float32), np.empty((0,), dtype=np.int64)
    return np.concatenate(all_logits, axis=0), np.concatenate(all_targets, axis=0)


def _load_mapped_field_samples(
    field_dir: Union[str, Path],
    class_to_idx: Mapping[str, int],
) -> Tuple[List[Tuple[str, int]], List[str]]:
    """
    Load an ImageFolder field directory and map folder names onto training class indices.
    Supports exact class name matches and PLANTDOC_TO_PLANTVILLAGE aliases.
    """
    field_folder = datasets.ImageFolder(root=str(field_dir))
    mapped_samples: List[Tuple[str, int]] = []
    unmapped_classes: set[str] = set()

    for path, raw_idx in field_folder.samples:
        raw_name = field_folder.classes[raw_idx]
        canonical_name = (
            raw_name if raw_name in class_to_idx else PLANTDOC_TO_PLANTVILLAGE.get(raw_name)
        )
        if canonical_name and canonical_name in class_to_idx:
            mapped_samples.append((path, class_to_idx[canonical_name]))
        else:
            unmapped_classes.add(raw_name)

    return mapped_samples, sorted(unmapped_classes)


def export_to_onnx(
    model: nn.Module,
    onnx_path: Union[str, Path],
    image_size: int = DEFAULT_IMAGE_SIZE,
    opset_version: int = 17,
) -> Path:
    """Export a trained PyTorch classifier to ONNX with dynamic batch size."""
    out_path = Path(onnx_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    cpu_model = copy.deepcopy(model).to("cpu").eval()
    dummy_input = torch.randn(1, 3, image_size, image_size, dtype=torch.float32)

    torch.onnx.export(
        cpu_model,
        (dummy_input,),
        str(out_path),
        export_params=True,
        opset_version=opset_version,
        do_constant_folding=True,
        input_names=["input"],
        output_names=["logits"],
        dynamic_axes={"input": {0: "batch_size"}, "logits": {0: "batch_size"}},
        dynamo=False,
    )
    return out_path


def train_and_evaluate(
    *,
    data_dir: Union[str, Path],
    out_dir: Union[str, Path],
    eval_field_dir: Optional[Union[str, Path]] = None,
    arch: str = "mobilenet_v3_small",
    epochs: int = 15,
    batch_size: int = 32,
    lr: float = 3e-4,
    seed: int = 42,
    patience: int = 5,
    num_workers: int = 2,
    image_size: int = DEFAULT_IMAGE_SIZE,
    confidence_threshold: float = DEFAULT_CONFIDENCE_THRESHOLD,
    pretrained: bool = True,
    export_onnx: bool = False,
    device_str: Optional[str] = None,
) -> Dict[str, Any]:
    """Run deterministic stratified training, evaluation, and optional ONNX export."""
    set_seed(seed)
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    if device_str:
        device = torch.device(device_str)
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    pin_memory = device.type == "cuda"

    folder = datasets.ImageFolder(root=str(data_dir))
    classes = list(folder.classes)
    class_to_idx = dict(folder.class_to_idx)
    idx_to_class = {idx: name for name, idx in class_to_idx.items()}
    targets = list(folder.targets)

    train_idx, val_idx, test_idx = stratified_split_indices(targets, seed=seed)

    train_samples = [folder.samples[i] for i in train_idx]
    val_samples = [folder.samples[i] for i in val_idx]
    test_samples = [folder.samples[i] for i in test_idx]

    train_ds = PathTargetDataset(train_samples, transform=build_train_transforms(image_size))
    val_ds = PathTargetDataset(val_samples, transform=build_eval_transforms(image_size))
    test_ds = PathTargetDataset(test_samples, transform=build_eval_transforms(image_size))

    generator = torch.Generator().manual_seed(seed)
    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_memory,
        generator=generator,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )

    model = build_model(arch=arch, num_classes=len(classes), pretrained=pretrained).to(device)
    train_targets = [t for _, t in train_samples]
    class_weights = compute_class_weights(train_targets, num_classes=len(classes)).to(device)
    criterion = nn.CrossEntropyLoss(weight=class_weights)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(epochs, 1))

    metrics_csv_path = out_path / "metrics.csv"
    ckpt_path = out_path / "best_leaf_classifier.pt"

    best_val_acc = -1.0
    best_epoch = 0
    epochs_no_improve = 0
    history_rows: List[Dict[str, Any]] = []

    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0

        for inputs, batch_targets in train_loader:
            inputs = inputs.to(device, non_blocking=pin_memory)
            batch_targets = batch_targets.to(device, non_blocking=pin_memory)

            optimizer.zero_grad(set_to_none=True)
            logits = model(inputs)
            loss = criterion(logits, batch_targets)
            loss.backward()
            optimizer.step()

            batch_len = batch_targets.size(0)
            running_loss += float(loss.item()) * batch_len
            preds = torch.argmax(logits, dim=-1)
            correct += int((preds == batch_targets).sum().item())
            total += batch_len

        scheduler.step()
        train_loss = running_loss / max(total, 1)
        train_acc = correct / max(total, 1)

        val_logits, val_targets = _collect_logits_and_targets(model, val_loader, device)
        val_preds = np.argmax(val_logits, axis=-1) if len(val_targets) > 0 else np.array([])
        val_acc = float(np.mean(val_preds == val_targets)) if len(val_targets) > 0 else 0.0

        current_lr = float(optimizer.param_groups[0]["lr"])
        history_rows.append({
            "epoch": epoch,
            "train_loss": round(train_loss, 6),
            "train_acc": round(train_acc, 6),
            "val_acc": round(val_acc, 6),
            "lr": current_lr,
        })

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_epoch = epoch
            epochs_no_improve = 0
            torch.save(
                {
                    "arch": arch,
                    "num_classes": len(classes),
                    "classes": classes,
                    "class_to_idx": class_to_idx,
                    "idx_to_class": idx_to_class,
                    "state_dict": model.state_dict(),
                    "best_val_acc": best_val_acc,
                    "epoch": epoch,
                    "seed": seed,
                    "confidence_threshold": confidence_threshold,
                },
                ckpt_path,
            )
        else:
            epochs_no_improve += 1
            if patience > 0 and epochs_no_improve >= patience:
                logger.info("Early stopping triggered at epoch %d (best epoch %d).", epoch, best_epoch)
                break

    with metrics_csv_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["epoch", "train_loss", "train_acc", "val_acc", "lr"])
        writer.writeheader()
        writer.writerows(history_rows)

    best_ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    model.load_state_dict(best_ckpt["state_dict"])

    test_logits, test_targets = _collect_logits_and_targets(model, test_loader, device)
    test_metrics = evaluate_logits(
        test_logits,
        test_targets,
        classes,
        confidence_threshold=confidence_threshold,
    )

    report: Dict[str, Any] = {
        "arch": arch,
        "seed": seed,
        "epochs_completed": len(history_rows),
        "best_epoch": best_epoch,
        "best_val_acc": float(best_val_acc),
        "confidence_threshold": float(confidence_threshold),
        "classes": classes,
        "splits": {
            "train": len(train_samples),
            "val": len(val_samples),
            "test": len(test_samples),
        },
        "checkpoint_path": str(ckpt_path),
        "metrics_csv_path": str(metrics_csv_path),
        "test": test_metrics,
    }

    if eval_field_dir is not None:
        field_samples, unmapped = _load_mapped_field_samples(eval_field_dir, class_to_idx)
        if field_samples:
            field_ds = PathTargetDataset(field_samples, transform=build_eval_transforms(image_size))
            field_loader = DataLoader(
                field_ds,
                batch_size=batch_size,
                shuffle=False,
                num_workers=num_workers,
                pin_memory=pin_memory,
            )
            field_logits, field_targets = _collect_logits_and_targets(model, field_loader, device)
            field_metrics = evaluate_logits(
                field_logits,
                field_targets,
                classes,
                confidence_threshold=confidence_threshold,
            )
            field_metrics["unmapped_classes"] = unmapped
            report["field_eval"] = field_metrics
            report["generalization_gap"] = float(
                test_metrics["top1_accuracy"] - field_metrics["top1_accuracy"]
            )
        else:
            report["field_eval"] = {
                "num_samples": 0,
                "unmapped_classes": unmapped,
            }

    if export_onnx:
        onnx_out = out_path / "leaf_classifier.onnx"
        export_to_onnx(model, onnx_out, image_size=image_size)
        report["onnx_path"] = str(onnx_out)

    report_path = out_path / "test_report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train and evaluate AgroSphere plant-disease classifier (Phase 3.1)."
    )
    parser.add_argument("--data-dir", required=True, help="Path to ImageFolder training dataset (e.g., PlantVillage).")
    parser.add_argument(
        "--eval-field-dir",
        default=None,
        help="Optional ImageFolder path (e.g., PlantDoc) to measure field generalization gap without training on it.",
    )
    parser.add_argument("--out-dir", default="ml/experiments/runs/latest", help="Output directory for checkpoints & reports.")
    parser.add_argument("--arch", choices=SUPPORTED_ARCHS, default="mobilenet_v3_small", help="Backbone architecture.")
    parser.add_argument("--epochs", type=int, default=15, help="Maximum training epochs.")
    parser.add_argument("--batch-size", type=int, default=32, help="Mini-batch size.")
    parser.add_argument("--lr", type=float, default=3e-4, help="Initial learning rate.")
    parser.add_argument("--seed", type=int, default=42, help="Deterministic random seed.")
    parser.add_argument("--patience", type=int, default=5, help="Early stopping patience on validation accuracy.")
    parser.add_argument("--num-workers", type=int, default=2, help="DataLoader worker processes.")
    parser.add_argument("--confidence-threshold", type=float, default=DEFAULT_CONFIDENCE_THRESHOLD, help="Abstention threshold.")
    parser.add_argument("--no-pretrained", action="store_true", help="Disable ImageNet pretrained initialization.")
    parser.add_argument("--export-onnx", action="store_true", help="Export best model checkpoint to ONNX.")
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    args = parse_args(argv)
    report = train_and_evaluate(
        data_dir=args.data_dir,
        eval_field_dir=args.eval_field_dir,
        out_dir=args.out_dir,
        arch=args.arch,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        seed=args.seed,
        patience=args.patience,
        num_workers=args.num_workers,
        confidence_threshold=args.confidence_threshold,
        pretrained=not args.no_pretrained,
        export_onnx=args.export_onnx,
    )
    print(json.dumps({
        "arch": report["arch"],
        "best_epoch": report["best_epoch"],
        "best_val_acc": report["best_val_acc"],
        "test_top1_accuracy": report["test"]["top1_accuracy"],
        "test_macro_f1": report["test"]["macro_f1"],
        "test_ece": report["test"]["ece"],
        "generalization_gap": report.get("generalization_gap"),
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
