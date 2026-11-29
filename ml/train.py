"""
Phase 3.1 — Task 2: Model Architecture, Training & OOD Abstention Gate (ml/train.py)

Key Features:
- Architecture: MobileNetV3-Small (default) or EfficientNet-B0 initialized with ImageNet
  pre-trained weights, replacing the final linear layer with 38 PlantVillage classes.
- Device Support: Automatic GPU (CUDA) detection for Colab/Kaggle with CPU fallback for
  local 8 GB RAM Windows machines.
- Training Discipline:
  - Inverse class weights for dataset imbalance via CrossEntropyLoss(weight=...)
  - AdamW optimizer + CosineAnnealingLR scheduler
  - EarlyStopping monitoring validation loss with patience = 5 epochs
  - Per-epoch CSV logging (loss, validation accuracy, learning rate) to
    ml/experiments/training_history.csv
- Out-of-Distribution (OOD) Abstention Gate:
  - Confidence threshold gate (max softmax probability < 0.60) and optional energy score
    threshold to classify low-confidence or non-leaf inputs as "Uncertain / Non-plant leaf".
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import models

from ml.dataset import (
    DEFAULT_BATCH_SIZE,
    DEFAULT_IMAGE_SIZE,
    DEFAULT_NUM_WORKERS,
    DEFAULT_SEED,
    PLANTVILLAGE_CLASSES,
    create_dataloaders,
    generate_toy_dataset_on_disk,
    set_seed,
)

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
NUM_CLASSES: int = len(PLANTVILLAGE_CLASSES)  # 38
OOD_ABSTAIN_LABEL: str = "Uncertain / Non-plant leaf"
DEFAULT_CONFIDENCE_THRESHOLD: float = 0.60
DEFAULT_ENERGY_THRESHOLD: Optional[float] = None  # Optional calibrated free-energy ceiling
DEFAULT_PATIENCE: int = 5
DEFAULT_HISTORY_CSV: Path = Path("ml/experiments/training_history.csv")
DEFAULT_CHECKPOINT_PATH: Path = Path("models/best_leaf_classifier.pt")


# ---------------------------------------------------------------------------
# Model Architecture Builder
# ---------------------------------------------------------------------------
def build_classifier(
    arch: str = "mobilenet_v3_small",
    num_classes: int = NUM_CLASSES,
    pretrained: bool = True,
    dropout: float = 0.2,
) -> nn.Module:
    """
    Initialize MobileNetV3-Small or EfficientNet-B0 with ImageNet pre-trained weights
    and replace the final classifier linear layer with `num_classes` (38).
    Falls back cleanly to random initialization if pretrained weights cannot be downloaded
    (e.g., in air-gapped CI environments).
    """
    arch_Normalized = arch.strip().lower()

    if arch_Normalized == "mobilenet_v3_small":
        weights = models.MobileNet_V3_Small_Weights.IMAGENET1K_V1 if pretrained else None
        try:
            model = models.mobilenet_v3_small(weights=weights, dropout=dropout)
        except Exception as exc:
            logger.warning(
                "Could not load pretrained weights for %s (%s); falling back to weights=None.",
                arch_Normalized,
                exc,
            )
            model = models.mobilenet_v3_small(weights=None, dropout=dropout)

        in_features = model.classifier[-1].in_features
        model.classifier[-1] = nn.Linear(in_features, num_classes)
        return model

    if arch_Normalized == "efficientnet_b0":
        weights = models.EfficientNet_B0_Weights.IMAGENET1K_V1 if pretrained else None
        try:
            model = models.efficientnet_b0(weights=weights, dropout=dropout)
        except Exception as exc:
            logger.warning(
                "Could not load pretrained weights for %s (%s); falling back to weights=None.",
                arch_Normalized,
                exc,
            )
            model = models.efficientnet_b0(weights=None, dropout=dropout)

        in_features = model.classifier[-1].in_features
        model.classifier[-1] = nn.Linear(in_features, num_classes)
        return model

    raise ValueError(
        f"Unsupported architecture '{arch}'. Choose from ('mobilenet_v3_small', 'efficientnet_b0')."
    )


# ---------------------------------------------------------------------------
# Out-of-Distribution (OOD) Abstention Gate
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class PredictionResult:
    """Structured output of classifier inference with OOD abstention gating."""

    predicted_label: str
    predicted_index: int
    confidence: float
    energy_score: float
    abstained: bool
    raw_top1_label: str
    raw_top1_index: int


def compute_energy_score(logits: torch.Tensor, temperature: float = 1.0) -> torch.Tensor:
    """
    Compute Helmholtz free energy score E(x; T) = -T * log(sum_i exp(z_i / T)).
    Lower (more negative) energy corresponds to higher in-distribution certainty;
    higher energy indicates potential Out-of-Distribution (OOD) inputs.
    """
    if temperature <= 0:
        raise ValueError(f"temperature must be > 0, got {temperature}")
    return -temperature * torch.logsumexp(logits / temperature, dim=-1)


def apply_ood_abstention_gate(
    logits: torch.Tensor | np.ndarray,
    idx_to_class: Optional[Dict[int, str]] = None,
    confidence_threshold: float = DEFAULT_CONFIDENCE_THRESHOLD,
    energy_threshold: Optional[float] = DEFAULT_ENERGY_THRESHOLD,
    temperature: float = 1.0,
) -> List[PredictionResult]:
    """
    Evaluate classifier logits against the OOD Abstention Gate:
    - If max softmax probability < confidence_threshold (default 0.60), OR
    - If energy_threshold is set and energy_score > energy_threshold:
      -> Classify as "Uncertain / Non-plant leaf" (abstained = True, predicted_index = -1).
    """
    if isinstance(logits, np.ndarray):
        logits_tensor = torch.from_numpy(logits).float()
    else:
        logits_tensor = logits.detach().cpu().float()

    if logits_tensor.ndim == 1:
        logits_tensor = logits_tensor.unsqueeze(0)

    if idx_to_class is None:
        idx_to_class = {i: cls_name for i, cls_name in enumerate(PLANTVILLAGE_CLASSES)}

    scaled_logits = logits_tensor / max(temperature, 1e-6)
    probs = F.softmax(scaled_logits, dim=-1)
    max_probs, max_indices = torch.max(probs, dim=-1)
    energies = compute_energy_score(logits_tensor, temperature=temperature)

    results: List[PredictionResult] = []
    for i in range(logits_tensor.size(0)):
        conf = float(max_probs[i].item())
        top_idx = int(max_indices[i].item())
        energy = float(energies[i].item())
        raw_label = idx_to_class.get(top_idx, f"class_{top_idx}")

        low_conf = conf < confidence_threshold
        high_energy = energy_threshold is not None and energy > energy_threshold
        abstain = bool(low_conf or high_energy)

        results.append(
            PredictionResult(
                predicted_label=OOD_ABSTAIN_LABEL if abstain else raw_label,
                predicted_index=-1 if abstain else top_idx,
                confidence=round(conf, 6),
                energy_score=round(energy, 6),
                abstained=abstain,
                raw_top1_label=raw_label,
                raw_top1_index=top_idx,
            )
        )

    return results


# ---------------------------------------------------------------------------
# Early Stopping
# ---------------------------------------------------------------------------
class EarlyStopping:
    """
    Monitors validation loss and stops training when no improvement greater than
    `min_delta` is observed for `patience` consecutive epochs (default: 5).
    """

    def __init__(self, patience: int = DEFAULT_PATIENCE, min_delta: float = 0.0) -> None:
        if patience < 1:
            raise ValueError(f"patience must be >= 1, got {patience}")
        self.patience = int(patience)
        self.min_delta = float(min_delta)
        self.best_loss: float = float("inf")
        self.counter: int = 0
        self.should_stop: bool = False

    def step(self, val_loss: float) -> bool:
        """
        Update early stopping state with the latest validation loss.
        Returns True if `val_loss` improved (new best model), False otherwise.
        """
        if val_loss < (self.best_loss - self.min_delta):
            self.best_loss = float(val_loss)
            self.counter = 0
            return True

        self.counter += 1
        if self.counter >= self.patience:
            self.should_stop = True
        return False


# ---------------------------------------------------------------------------
# Training & Validation Loops
# ---------------------------------------------------------------------------
@dataclass
class EpochMetrics:
    epoch: int
    train_loss: float
    train_acc: float
    val_loss: float
    val_acc: float
    learning_rate: float
    elapsed_sec: float


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
) -> Tuple[float, float]:
    """Run one training epoch and return (average_loss, top1_accuracy)."""
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0

    for images, targets in loader:
        images = images.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        logits = model(images)
        loss = criterion(logits, targets)
        loss.backward()
        optimizer.step()

        batch_size = targets.size(0)
        running_loss += float(loss.item()) * batch_size
        preds = torch.argmax(logits, dim=-1)
        correct += int((preds == targets).sum().item())
        total += int(batch_size)

    avg_loss = running_loss / max(1, total)
    accuracy = correct / max(1, total)
    return avg_loss, accuracy


@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> Tuple[float, float]:
    """Evaluate model on validation/test DataLoader and return (average_loss, top1_accuracy)."""
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0

    for images, targets in loader:
        images = images.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)

        logits = model(images)
        loss = criterion(logits, targets)

        batch_size = targets.size(0)
        running_loss += float(loss.item()) * batch_size
        preds = torch.argmax(logits, dim=-1)
        correct += int((preds == targets).sum().item())
        total += int(batch_size)

    avg_loss = running_loss / max(1, total)
    accuracy = correct / max(1, total)
    return avg_loss, accuracy


def append_history_csv(csv_path: str | Path, metrics: EpochMetrics, write_header: bool = False) -> None:
    """Log epoch training metrics to ml/experiments/training_history.csv."""
    path = Path(csv_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    mode = "w" if write_header or not path.exists() else "a"

    fieldnames = [
        "epoch",
        "train_loss",
        "train_acc",
        "val_loss",
        "val_acc",
        "learning_rate",
        "elapsed_sec",
    ]
    with path.open(mode, newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        if mode == "w":
            writer.writeheader()
        writer.writerow(
            {
                "epoch": metrics.epoch,
                "train_loss": f"{metrics.train_loss:.6f}",
                "train_acc": f"{metrics.train_acc:.6f}",
                "val_loss": f"{metrics.val_loss:.6f}",
                "val_acc": f"{metrics.val_acc:.6f}",
                "learning_rate": f"{metrics.learning_rate:.8f}",
                "elapsed_sec": f"{metrics.elapsed_sec:.3f}",
            }
        )


def save_checkpoint(
    checkpoint_path: str | Path,
    model: nn.Module,
    arch: str,
    class_to_idx: Dict[str, int],
    best_val_loss: float,
    best_val_acc: float,
    epoch: int,
    confidence_threshold: float = DEFAULT_CONFIDENCE_THRESHOLD,
    energy_threshold: Optional[float] = DEFAULT_ENERGY_THRESHOLD,
) -> Path:
    """Save best model weights and metadata for ONNX export and inference."""
    path = Path(checkpoint_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    idx_to_class = {int(v): str(k) for k, v in class_to_idx.items()}
    payload: Dict[str, Any] = {
        "arch": arch,
        "num_classes": len(class_to_idx),
        "state_dict": model.state_dict(),
        "class_to_idx": class_to_idx,
        "idx_to_class": idx_to_class,
        "best_val_loss": float(best_val_loss),
        "best_val_acc": float(best_val_acc),
        "epoch": int(epoch),
        "confidence_threshold": float(confidence_threshold),
        "energy_threshold": energy_threshold,
        "ood_abstain_label": OOD_ABSTAIN_LABEL,
    }
    torch.save(payload, path)
    return path


# ---------------------------------------------------------------------------
# High-Level Training Orchestrator
# ---------------------------------------------------------------------------
def run_training(
    data_dir: str | Path,
    arch: str = "mobilenet_v3_small",
    epochs: int = 20,
    batch_size: int = DEFAULT_BATCH_SIZE,
    num_workers: int = DEFAULT_NUM_WORKERS,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    patience: int = DEFAULT_PATIENCE,
    sample_fraction: float = 1.0,
    seed: int = DEFAULT_SEED,
    pretrained: bool = True,
    device_str: Optional[str] = None,
    history_csv: str | Path = DEFAULT_HISTORY_CSV,
    checkpoint_path: str | Path = DEFAULT_CHECKPOINT_PATH,
    confidence_threshold: float = DEFAULT_CONFIDENCE_THRESHOLD,
) -> Dict[str, Any]:
    """
    Execute full training pipeline with inverse class weighting, AdamW, CosineAnnealingLR,
    EarlyStopping (patience=5), and CSV experiment logging.
    """
    set_seed(seed)
    if device_str:
        device = torch.device(device_str)
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    logger.info("Using device: %s | Architecture: %s", device, arch)

    train_loader, val_loader, test_loader, splits = create_dataloaders(
        data_dir=data_dir,
        dataset_type="plantvillage",
        image_size=DEFAULT_IMAGE_SIZE,
        batch_size=batch_size,
        num_workers=num_workers,
        sample_fraction=sample_fraction,
        seed=seed,
        pin_memory=(device.type == "cuda"),
    )

    num_classes = len(splits.class_to_idx)
    model = build_classifier(arch=arch, num_classes=num_classes, pretrained=pretrained)
    model = model.to(device)

    # Inverse class weights for handling class imbalance
    class_weights = splits.class_weights.to(device)
    criterion = nn.CrossEntropyLoss(weight=class_weights)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(1, epochs), eta_min=1e-6
    )
    early_stopping = EarlyStopping(patience=patience)

    history: List[EpochMetrics] = []
    best_epoch = 0
    best_val_acc = 0.0

    for epoch in range(1, epochs + 1):
        t0 = time.perf_counter()
        current_lr = float(optimizer.param_groups[0]["lr"])

        train_loss, train_acc = train_one_epoch(
            model=model,
            loader=train_loader,
            criterion=criterion,
            optimizer=optimizer,
            device=device,
        )
        val_loss, val_acc = evaluate(
            model=model,
            loader=val_loader,
            criterion=criterion,
            device=device,
        )
        scheduler.step()
        elapsed = time.perf_counter() - t0

        metrics = EpochMetrics(
            epoch=epoch,
            train_loss=train_loss,
            train_acc=train_acc,
            val_loss=val_loss,
            val_acc=val_acc,
            learning_rate=current_lr,
            elapsed_sec=elapsed,
        )
        history.append(metrics)
        append_history_csv(history_csv, metrics, write_header=(epoch == 1))

        improved = early_stopping.step(val_loss)
        if improved:
            best_epoch = epoch
            best_val_acc = val_acc
            save_checkpoint(
                checkpoint_path=checkpoint_path,
                model=model,
                arch=arch,
                class_to_idx=splits.class_to_idx,
                best_val_loss=early_stopping.best_loss,
                best_val_acc=best_val_acc,
                epoch=epoch,
                confidence_threshold=confidence_threshold,
            )

        logger.info(
            "Epoch %02d/%02d | train_loss=%.4f train_acc=%.4f | val_loss=%.4f val_acc=%.4f | lr=%.6f | best=%s",
            epoch,
            epochs,
            train_loss,
            train_acc,
            val_loss,
            val_acc,
            current_lr,
            "*" if improved else f"(wait {early_stopping.counter}/{early_stopping.patience})",
        )

        if early_stopping.should_stop:
            logger.info(
                "Early stopping triggered at epoch %d (patience=%d). Best epoch: %d (val_loss=%.4f).",
                epoch,
                patience,
                best_epoch,
                early_stopping.best_loss,
            )
            break

    # Load best checkpoint and evaluate on held-out test split
    ckpt_file = Path(checkpoint_path)
    if ckpt_file.exists():
        ckpt = torch.load(ckpt_file, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["state_dict"])

    test_loss, test_acc = evaluate(
        model=model,
        loader=test_loader,
        criterion=criterion,
        device=device,
    )

    return {
        "arch": arch,
        "device": str(device),
        "num_classes": num_classes,
        "epochs_completed": len(history),
        "early_stopped": early_stopping.should_stop,
        "best_epoch": best_epoch,
        "best_val_loss": round(float(early_stopping.best_loss), 6),
        "best_val_acc": round(float(best_val_acc), 6),
        "test_loss": round(float(test_loss), 6),
        "test_acc": round(float(test_acc), 6),
        "history_csv": str(Path(history_csv)),
        "checkpoint_path": str(ckpt_file),
        "history": [asdict(m) for m in history],
    }


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------
def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="AgroSphere Phase 3.1 Classifier Training (MobileNetV3-Small / EfficientNet-B0)"
    )
    parser.add_argument("--data_dir", type=str, default="data/plantvillage")
    parser.add_argument(
        "--arch",
        type=str,
        default="mobilenet_v3_small",
        choices=["mobilenet_v3_small", "efficientnet_b0"],
    )
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch_size", type=int, default=DEFAULT_BATCH_SIZE)
    parser.add_argument("--num_workers", type=int, default=DEFAULT_NUM_WORKERS)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--patience", type=int, default=DEFAULT_PATIENCE)
    parser.add_argument("--sample_fraction", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--device", type=str, default=None, help="Force 'cpu' or 'cuda'.")
    parser.add_argument(
        "--no_pretrained",
        action="store_true",
        help="Disable downloading ImageNet weights (for offline smoke testing).",
    )
    parser.add_argument(
        "--history_csv",
        type=str,
        default=str(DEFAULT_HISTORY_CSV),
    )
    parser.add_argument(
        "--checkpoint_path",
        type=str,
        default=str(DEFAULT_CHECKPOINT_PATH),
    )
    parser.add_argument(
        "--confidence_threshold",
        type=float,
        default=DEFAULT_CONFIDENCE_THRESHOLD,
    )
    parser.add_argument(
        "--generate_toy_if_missing",
        action="store_true",
        help="Generate synthetic toy dataset if --data_dir does not exist.",
    )
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    args = parse_args(argv)

    data_path = Path(args.data_dir)
    if not data_path.exists():
        if args.generate_toy_if_missing:
            logger.info("Generating synthetic toy dataset at %s...", data_path)
            generate_toy_dataset_on_disk(
                target_dir=data_path,
                images_per_class=8,
                image_size=DEFAULT_IMAGE_SIZE,
                seed=args.seed,
            )
        else:
            logger.error(
                "Dataset directory '%s' not found. Use --generate_toy_if_missing for local smoke test.",
                data_path,
            )
            return 1

    summary = run_training(
        data_dir=data_path,
        arch=args.arch,
        epochs=args.epochs,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        lr=args.lr,
        weight_decay=args.weight_decay,
        patience=args.patience,
        sample_fraction=args.sample_fraction,
        seed=args.seed,
        pretrained=not args.no_pretrained,
        device_str=args.device,
        history_csv=args.history_csv,
        checkpoint_path=args.checkpoint_path,
        confidence_threshold=args.confidence_threshold,
    )
    print(json.dumps({k: v for k, v in summary.items() if k != "history"}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
