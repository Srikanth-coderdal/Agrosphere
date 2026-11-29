"""
Phase 3.1 — Task 1: Reproducible Dataset Pipeline & Preprocessing (ml/dataset.py)

Target Datasets:
1. PlantVillage: Lab-style leaf images across 38 classes for baseline training.
   Citation: Hughes, D. P., & Salathe, M. (2015). An open access repository of
   images on plant health to enable the development of mobile disease diagnostics.
   arXiv:1511.08060. (CC0 / Public Domain)
2. PlantDoc: Field-condition images to benchmark real-world domain generalization.
   Citation: Singh, D., Jain, N., Jain, P., Kayal, P., Kumawat, S., & Batra, N. (2020).
   PlantDoc: A Dataset for Visual Plant Disease Detection. ACM CoDS COMAD 2020.
   (CC BY 4.0)

Memory Safeguards (8 GB RAM Budget on Windows):
- Lazy on-disk image decoding via PIL (1 image per __getitem__, never preloading into RAM)
- Fixed resolution: 224 x 224
- Default batch_size = 16, num_workers = 2, pin_memory = False on CPU
- Deterministic stratified splitting (70% train, 15% val, 15% test) with seed = 42
- Supports --sample_fraction for rapid local smoke testing
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from PIL import Image
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from torchvision.transforms import functional as TF

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants & Memory Safeguard Defaults
# ---------------------------------------------------------------------------
DEFAULT_SEED: int = 42
DEFAULT_IMAGE_SIZE: int = 224
DEFAULT_BATCH_SIZE: int = 16
DEFAULT_NUM_WORKERS: int = 2

TRAIN_SPLIT_RATIO: float = 0.70
VAL_SPLIT_RATIO: float = 0.15
TEST_SPLIT_RATIO: float = 0.15

IMAGENET_MEAN: Tuple[float, float, float] = (0.485, 0.456, 0.406)
IMAGENET_STD: Tuple[float, float, float] = (0.229, 0.224, 0.225)

VALID_IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".JPG", ".JPEG", ".PNG"}

# Canonical 38 PlantVillage Classes
PLANTVILLAGE_CLASSES: List[str] = [
    "Apple___Apple_scab",
    "Apple___Black_rot",
    "Apple___Cedar_apple_rust",
    "Apple___healthy",
    "Blueberry___healthy",
    "Cherry_(including_sour)___Powdery_mildew",
    "Cherry_(including_sour)___healthy",
    "Corn_(maize)___Cercospora_leaf_spot_Gray_leaf_spot",
    "Corn_(maize)___Common_rust_",
    "Corn_(maize)___Northern_Leaf_Blight",
    "Corn_(maize)___healthy",
    "Grape___Black_rot",
    "Grape___Esca_(Black_Measles)",
    "Grape___Leaf_blight_(Isariopsis_Leaf_Spot)",
    "Grape___healthy",
    "Orange___Haunglongbing_(Citrus_greening)",
    "Peach___Bacterial_spot",
    "Peach___healthy",
    "Pepper,_bell___Bacterial_spot",
    "Pepper,_bell___healthy",
    "Potato___Early_blight",
    "Potato___Late_blight",
    "Potato___healthy",
    "Raspberry___healthy",
    "Soybean___healthy",
    "Squash___Powdery_mildew",
    "Strawberry___Leaf_scorch",
    "Strawberry___healthy",
    "Tomato___Bacterial_spot",
    "Tomato___Early_blight",
    "Tomato___Late_blight",
    "Tomato___Leaf_Mold",
    "Tomato___Septoria_leaf_spot",
    "Tomato___Spider_mites_Two-spotted_spider_mite",
    "Tomato___Target_Spot",
    "Tomato___Tomato_Yellow_Leaf_Curl_Virus",
    "Tomato___Tomato_mosaic_virus",
    "Tomato___healthy",
]

# Mapping from common PlantDoc directory names to canonical PlantVillage 38-class names
PLANTDOC_TO_PLANTVILLAGE_MAP: Dict[str, str] = {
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

DATASET_METADATA: Dict[str, Dict[str, str]] = {
    "plantvillage": {
        "name": "PlantVillage",
        "num_classes": "38",
        "domain": "Lab-style homogeneous background leaf imagery",
        "license": "CC0 1.0 Universal (Public Domain)",
        "citation": "Hughes & Salathe (2015), arXiv:1511.08060",
    },
    "plantdoc": {
        "name": "PlantDoc",
        "num_classes": "27 (mapped to canonical PlantVillage taxonomy)",
        "domain": "Real-world field conditions, complex backgrounds, varied lighting",
        "license": "CC BY 4.0",
        "citation": "Singh et al. (2020), ACM CoDS COMAD",
    },
}


# ---------------------------------------------------------------------------
# Reproducibility Helpers
# ---------------------------------------------------------------------------
def set_seed(seed: int = DEFAULT_SEED) -> None:
    """Fix random seeds across Python, NumPy, and PyTorch for reproducible splits and training."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def seed_worker(worker_id: int) -> None:
    """Deterministic DataLoader worker initializer (picklable top-level function for Windows spawn)."""
    worker_seed = torch.initial_seed() % (2**32)
    np.random.seed(worker_seed)
    random.seed(worker_seed)


# ---------------------------------------------------------------------------
# Augmentation Pipeline
# ---------------------------------------------------------------------------
class RandomKernelGaussianBlur(torch.nn.Module):
    """
    Applies Gaussian blur with a randomly chosen odd kernel size (e.g., 3, 5, or 7)
    to simulate mobile camera focus variability in the field.
    Implemented as a top-level torch.nn.Module so it is safely picklable on Windows
    when DataLoader uses multiprocessing (num_workers > 0).
    """

    def __init__(
        self,
        kernel_sizes: Sequence[int] = (3, 5, 7),
        sigma: Tuple[float, float] = (0.1, 2.0),
        p: float = 0.5,
    ) -> None:
        super().__init__()
        for k in kernel_sizes:
            if k <= 0 or k % 2 == 0:
                raise ValueError(f"Kernel sizes must be positive odd integers, got {k}")
        self.kernel_sizes = tuple(int(k) for k in kernel_sizes)
        self.sigma = (float(sigma[0]), float(sigma[1]))
        self.p = float(p)

    def forward(self, img: Image.Image | torch.Tensor) -> Image.Image | torch.Tensor:
        if torch.rand(1).item() > self.p:
            return img
        idx = int(torch.randint(0, len(self.kernel_sizes), (1,)).item())
        k = self.kernel_sizes[idx]
        sigma_val = float(torch.empty(1).uniform_(self.sigma[0], self.sigma[1]).item())
        return TF.gaussian_blur(img, kernel_size=[k, k], sigma=[sigma_val, sigma_val])

    def __repr__(self) -> str:
        return (
            f"{self.__class__.__name__}(kernel_sizes={self.kernel_sizes}, "
            f"sigma={self.sigma}, p={self.p})"
        )


def get_train_transforms(image_size: int = DEFAULT_IMAGE_SIZE) -> transforms.Compose:
    """
    Training augmentation pipeline simulating real-world mobile phone leaf photos:
    - Resize to 224x224
    - Random rotation (+/- 20 degrees)
    - Random horizontal & vertical flips
    - ColorJitter (brightness, contrast, saturation)
    - Gaussian blur with random odd kernel size
    - ToTensor & ImageNet normalization
    """
    return transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.RandomRotation(degrees=20),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomVerticalFlip(p=0.5),
            transforms.ColorJitter(brightness=0.25, contrast=0.25, saturation=0.25),
            RandomKernelGaussianBlur(kernel_sizes=(3, 5, 7), sigma=(0.1, 2.0), p=0.5),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )


def get_eval_transforms(image_size: int = DEFAULT_IMAGE_SIZE) -> transforms.Compose:
    """
    Deterministic validation / test / inference preprocessing pipeline:
    - Resize to 224x224
    - ToTensor & ImageNet normalization
    """
    return transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )


# ---------------------------------------------------------------------------
# Dataset Classes & Stratified Splitting
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class DatasetSplits:
    """Container holding stratified train, validation, and test splits."""

    train_samples: List[Tuple[str, int]]
    val_samples: List[Tuple[str, int]]
    test_samples: List[Tuple[str, int]]
    class_to_idx: Dict[str, int]
    idx_to_class: Dict[int, str]
    class_weights: torch.Tensor


class LeafDiseaseDataset(Dataset):
    """
    Memory-safe PyTorch Dataset for PlantVillage and PlantDoc leaf images.
    Loads and decodes images lazily on-the-fly inside __getitem__ so memory footprint
    stays bounded well within the 8 GB RAM budget.
    """

    def __init__(
        self,
        samples: Sequence[Tuple[str, int]],
        class_to_idx: Dict[str, int],
        transform: Optional[Callable] = None,
        dataset_name: str = "plantvillage",
    ) -> None:
        self.samples: List[Tuple[str, int]] = list(samples)
        self.class_to_idx = dict(class_to_idx)
        self.idx_to_class = {idx: name for name, idx in self.class_to_idx.items()}
        self.transform = transform
        self.dataset_name = dataset_name

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> Tuple[torch.Tensor, int]:
        img_path, label = self.samples[index]
        with Image.open(img_path) as img:
            rgb_img = img.convert("RGB")
        if self.transform is not None:
            tensor_img = self.transform(rgb_img)
        else:
            tensor_img = transforms.ToTensor()(rgb_img)
        return tensor_img, int(label)

    @property
    def labels(self) -> List[int]:
        return [label for _, label in self.samples]


def _resolve_class_name(raw_folder_name: str, dataset_type: str = "plantvillage") -> Optional[str]:
    """Normalize raw folder name to canonical PlantVillage class name if applicable."""
    cleaned = raw_folder_name.strip()
    if dataset_type.lower() == "plantdoc":
        if cleaned in PLANTDOC_TO_PLANTVILLAGE_MAP:
            return PLANTDOC_TO_PLANTVILLAGE_MAP[cleaned]
        # Case-insensitive lookup
        lower_map = {k.lower(): v for k, v in PLANTDOC_TO_PLANTVILLAGE_MAP.items()}
        if cleaned.lower() in lower_map:
            return lower_map[cleaned.lower()]
    if cleaned in PLANTVILLAGE_CLASSES:
        return cleaned
    # Case-insensitive lookup against PlantVillage classes
    lower_pv = {c.lower(): c for c in PLANTVILLAGE_CLASSES}
    if cleaned.lower() in lower_pv:
        return lower_pv[cleaned.lower()]
    return cleaned


def scan_image_directory(
    root_dir: str | Path,
    dataset_type: str = "plantvillage",
    class_to_idx: Optional[Dict[str, int]] = None,
) -> Tuple[List[Tuple[str, int]], Dict[str, int]]:
    """
    Scan an ImageFolder-style directory structure (<root>/<class_name>/<image_file>)
    or nested train/test subdirectories (as often distributed in PlantDoc).
    Returns a sorted list of (file_path, label_idx) and the class_to_idx dictionary.
    """
    root_path = Path(root_dir)
    if not root_path.exists():
        raise FileNotFoundError(f"Dataset directory does not exist: {root_path}")

    # Check if root has train/test/val subfolders containing class folders
    candidate_roots: List[Path] = []
    subdirs = [d for d in sorted(root_path.iterdir()) if d.is_dir()]
    subdir_names_lower = {d.name.lower() for d in subdirs}
    if subdir_names_lower & {"train", "test", "val", "valid", "validation"}:
        for d in subdirs:
            if d.name.lower() in {"train", "test", "val", "valid", "validation"}:
                candidate_roots.append(d)
    else:
        candidate_roots.append(root_path)

    discovered_records: List[Tuple[str, str]] = []
    for base in candidate_roots:
        for class_dir in sorted(base.iterdir()):
            if not class_dir.is_dir() or class_dir.name.startswith("."):
                continue
            canonical_cls = _resolve_class_name(class_dir.name, dataset_type=dataset_type)
            if canonical_cls is None:
                continue
            for img_file in sorted(class_dir.rglob("*")):
                if img_file.is_file() and img_file.suffix in VALID_IMAGE_EXTENSIONS:
                    discovered_records.append((str(img_file.resolve()), canonical_cls))

    if not discovered_records:
        raise ValueError(f"No valid images found under {root_path}")

    if class_to_idx is None:
        # If all discovered classes are part of PLANTVILLAGE_CLASSES, use canonical ordering
        unique_classes = sorted({cls_name for _, cls_name in discovered_records})
        if set(unique_classes).issubset(set(PLANTVILLAGE_CLASSES)):
            class_to_idx = {cls_name: i for i, cls_name in enumerate(PLANTVILLAGE_CLASSES)}
        else:
            class_to_idx = {cls_name: i for i, cls_name in enumerate(unique_classes)}

    samples: List[Tuple[str, int]] = []
    for img_path, cls_name in discovered_records:
        if cls_name in class_to_idx:
            samples.append((img_path, class_to_idx[cls_name]))

    return samples, class_to_idx


def compute_class_weights(labels: Sequence[int], num_classes: int) -> torch.Tensor:
    """
    Compute inverse-frequency balanced class weights for CrossEntropyLoss.
    Classes with zero samples in a tiny smoke-test split receive weight 1.0.
    """
    counts = np.bincount(np.asarray(labels, dtype=np.int64), minlength=num_classes)
    total = float(len(labels))
    weights = np.ones(num_classes, dtype=np.float32)
    nonzero_mask = counts > 0
    num_present = int(np.sum(nonzero_mask))
    if num_present > 0 and total > 0:
        weights[nonzero_mask] = total / (num_present * counts[nonzero_mask].astype(np.float32))
    return torch.tensor(weights, dtype=torch.float32)


def _safe_stratified_split(
    items: List[Tuple[str, int]],
    test_size: float,
    seed: int,
) -> Tuple[List[Tuple[str, int]], List[Tuple[str, int]]]:
    """
    Perform a stratified split using sklearn.model_selection.train_test_split.
    Falls back gracefully to per-class deterministic proportional splitting when
    a toy dataset (--sample_fraction) has fewer than 2 samples in some classes.
    """
    labels = [lbl for _, lbl in items]
    unique, counts = np.unique(labels, return_counts=True)
    num_classes = len(unique)
    n_total = len(items)
    n_test = int(round(n_total * test_size))
    n_train = n_total - n_test

    if (
        len(unique) > 1
        and np.all(counts >= 2)
        and n_test >= num_classes
        and n_train >= num_classes
    ):
        train_part, test_part = train_test_split(
            items,
            test_size=test_size,
            random_state=seed,
            stratify=labels,
        )
        return list(train_part), list(test_part)

    # Deterministic per-class fallback for ultra-small toy subsets
    rng = random.Random(seed)
    by_class: Dict[int, List[Tuple[str, int]]] = {}
    for item in items:
        by_class.setdefault(item[1], []).append(item)

    train_part: List[Tuple[str, int]] = []
    test_part: List[Tuple[str, int]] = []
    singletons: List[Tuple[str, int]] = []
    for cls_id in sorted(by_class.keys()):
        cls_items = list(by_class[cls_id])
        rng.shuffle(cls_items)
        if len(cls_items) == 1:
            singletons.append(cls_items[0])
            continue
        k_test = int(round(len(cls_items) * test_size))
        k_test = max(1, min(len(cls_items) - 1, k_test))
        test_part.extend(cls_items[:k_test])
        train_part.extend(cls_items[k_test:])

    if singletons:
        rng.shuffle(singletons)
        target_total_test = int(round(len(items) * test_size))
        needed_test = max(0, min(len(singletons), target_total_test - len(test_part)))
        test_part.extend(singletons[:needed_test])
        train_part.extend(singletons[needed_test:])

    return train_part, test_part


def stratified_split_samples(
    samples: Sequence[Tuple[str, int]],
    class_to_idx: Dict[str, int],
    train_ratio: float = TRAIN_SPLIT_RATIO,
    val_ratio: float = VAL_SPLIT_RATIO,
    test_ratio: float = TEST_SPLIT_RATIO,
    sample_fraction: float = 1.0,
    seed: int = DEFAULT_SEED,
) -> DatasetSplits:
    """
    Deterministically subsample (if sample_fraction < 1.0) and split samples into
    70% train, 15% validation, and 15% test sets while preserving class stratification.
    """
    if not (0.0 < sample_fraction <= 1.0):
        raise ValueError(f"sample_fraction must be in (0.0, 1.0], got {sample_fraction}")

    total_ratio = train_ratio + val_ratio + test_ratio
    if abs(total_ratio - 1.0) > 1e-5:
        raise ValueError(
            f"Split ratios must sum to 1.0, got {train_ratio} + {val_ratio} + {test_ratio} = {total_ratio}"
        )

    set_seed(seed)
    working_samples = list(samples)

    # Optional stratified subsampling for rapid local smoke testing
    if sample_fraction < 1.0:
        _, working_samples = _safe_stratified_split(
            working_samples,
            test_size=sample_fraction,
            seed=seed,
        )

    # First split: 70% train vs 30% temp (val + test)
    holdout_ratio = val_ratio + test_ratio
    train_samples, temp_samples = _safe_stratified_split(
        working_samples,
        test_size=holdout_ratio,
        seed=seed,
    )

    # Second split: divide the 30% temp equally (50/50) into 15% val and 15% test
    relative_test_ratio = test_ratio / holdout_ratio
    val_samples, test_samples = _safe_stratified_split(
        temp_samples,
        test_size=relative_test_ratio,
        seed=seed,
    )

    idx_to_class = {idx: cls_name for cls_name, idx in class_to_idx.items()}
    train_labels = [lbl for _, lbl in train_samples]
    class_weights = compute_class_weights(train_labels, num_classes=len(class_to_idx))

    return DatasetSplits(
        train_samples=train_samples,
        val_samples=val_samples,
        test_samples=test_samples,
        class_to_idx=dict(class_to_idx),
        idx_to_class=idx_to_class,
        class_weights=class_weights,
    )


# ---------------------------------------------------------------------------
# Synthetic / Toy Dataset Generator for Local Smoke Testing
# ---------------------------------------------------------------------------
def generate_toy_dataset_on_disk(
    target_dir: str | Path,
    classes: Optional[Sequence[str]] = None,
    images_per_class: int = 10,
    image_size: int = DEFAULT_IMAGE_SIZE,
    seed: int = DEFAULT_SEED,
) -> Path:
    """
    Generates a lightweight synthetic ImageFolder dataset on disk for local smoke testing
    when the full 54,000-image PlantVillage or PlantDoc dataset is not yet present locally.
    """
    root = Path(target_dir)
    selected_classes = list(classes) if classes is not None else PLANTVILLAGE_CLASSES
    rng = np.random.default_rng(seed)

    for cls_idx, cls_name in enumerate(selected_classes):
        cls_dir = root / cls_name
        cls_dir.mkdir(parents=True, exist_ok=True)
        existing = list(cls_dir.glob("*.jpg"))
        if len(existing) >= images_per_class:
            continue
        for i in range(images_per_class):
            img_path = cls_dir / f"sample_{i:03d}.jpg"
            if img_path.exists():
                continue
            # Generate a deterministic leaf-like RGB patch
            base_green = int(80 + (cls_idx * 3) % 120)
            arr = rng.integers(low=20, high=230, size=(image_size, image_size, 3), dtype=np.uint8)
            arr[:, :, 1] = np.clip(arr[:, :, 1] // 2 + base_green, 0, 255).astype(np.uint8)
            img = Image.fromarray(arr, mode="RGB")
            img.save(img_path, format="JPEG", quality=85)

    return root


# ---------------------------------------------------------------------------
# DataLoader Factory
# ---------------------------------------------------------------------------
def create_dataloaders(
    data_dir: str | Path,
    dataset_type: str = "plantvillage",
    image_size: int = DEFAULT_IMAGE_SIZE,
    batch_size: int = DEFAULT_BATCH_SIZE,
    num_workers: int = DEFAULT_NUM_WORKERS,
    sample_fraction: float = 1.0,
    seed: int = DEFAULT_SEED,
    class_to_idx: Optional[Dict[str, int]] = None,
    pin_memory: bool = False,
) -> Tuple[DataLoader, DataLoader, DataLoader, DatasetSplits]:
    """
    Build reproducible train, validation, and test PyTorch DataLoaders with
    memory safeguards tailored for an 8 GB RAM Windows machine:
    - image_size = 224
    - batch_size = 16
    - num_workers = 2
    - seed = 42
    """
    set_seed(seed)
    samples, resolved_class_to_idx = scan_image_directory(
        root_dir=data_dir,
        dataset_type=dataset_type,
        class_to_idx=class_to_idx,
    )

    splits = stratified_split_samples(
        samples=samples,
        class_to_idx=resolved_class_to_idx,
        train_ratio=TRAIN_SPLIT_RATIO,
        val_ratio=VAL_SPLIT_RATIO,
        test_ratio=TEST_SPLIT_RATIO,
        sample_fraction=sample_fraction,
        seed=seed,
    )

    train_dataset = LeafDiseaseDataset(
        samples=splits.train_samples,
        class_to_idx=splits.class_to_idx,
        transform=get_train_transforms(image_size=image_size),
        dataset_name=dataset_type,
    )
    val_dataset = LeafDiseaseDataset(
        samples=splits.val_samples,
        class_to_idx=splits.class_to_idx,
        transform=get_eval_transforms(image_size=image_size),
        dataset_name=dataset_type,
    )
    test_dataset = LeafDiseaseDataset(
        samples=splits.test_samples,
        class_to_idx=splits.class_to_idx,
        transform=get_eval_transforms(image_size=image_size),
        dataset_name=dataset_type,
    )

    generator = torch.Generator()
    generator.manual_seed(seed)

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_memory,
        worker_init_fn=seed_worker if num_workers > 0 else None,
        generator=generator,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
        worker_init_fn=seed_worker if num_workers > 0 else None,
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
        worker_init_fn=seed_worker if num_workers > 0 else None,
    )

    return train_loader, val_loader, test_loader, splits


# ---------------------------------------------------------------------------
# CLI Entrypoint for Smoke Testing & Dataset Verification
# ---------------------------------------------------------------------------
def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="AgroSphere Phase 3.1 Dataset Pipeline & Preprocessing (PlantVillage & PlantDoc)"
    )
    parser.add_argument(
        "--data_dir",
        type=str,
        default="data/plantvillage",
        help="Path to dataset directory (ImageFolder layout).",
    )
    parser.add_argument(
        "--dataset_type",
        type=str,
        choices=["plantvillage", "plantdoc"],
        default="plantvillage",
        help="Target dataset type ('plantvillage' or 'plantdoc').",
    )
    parser.add_argument(
        "--sample_fraction",
        type=float,
        default=1.0,
        help="Fraction of dataset to sample in (0.0, 1.0] for rapid local smoke testing.",
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=DEFAULT_BATCH_SIZE,
        help="Mini-batch size (default: 16 for 8 GB RAM budget).",
    )
    parser.add_argument(
        "--num_workers",
        type=int,
        default=DEFAULT_NUM_WORKERS,
        help="Number of DataLoader worker processes (default: 2 for 8 GB RAM budget).",
    )
    parser.add_argument(
        "--image_size",
        type=int,
        default=DEFAULT_IMAGE_SIZE,
        help="Target image resolution (default: 224).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_SEED,
        help="Deterministic random seed (default: 42).",
    )
    parser.add_argument(
        "--generate_toy_if_missing",
        action="store_true",
        help="Generate a small synthetic toy dataset if --data_dir does not exist yet.",
    )
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    args = parse_args(argv)

    data_path = Path(args.data_dir)
    if not data_path.exists():
        if args.generate_toy_if_missing:
            logger.info("Generating synthetic toy dataset at %s for smoke testing...", data_path)
            generate_toy_dataset_on_disk(
                target_dir=data_path,
                images_per_class=20,
                image_size=args.image_size,
                seed=args.seed,
            )
        else:
            logger.error(
                "Dataset directory '%s' not found. Pass --generate_toy_if_missing for local smoke test.",
                data_path,
            )
            return 1

    train_loader, val_loader, test_loader, splits = create_dataloaders(
        data_dir=data_path,
        dataset_type=args.dataset_type,
        image_size=args.image_size,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        sample_fraction=args.sample_fraction,
        seed=args.seed,
    )

    total_samples = (
        len(splits.train_samples) + len(splits.val_samples) + len(splits.test_samples)
    )
    summary = {
        "dataset": args.dataset_type,
        "metadata": DATASET_METADATA.get(args.dataset_type, {}),
        "seed": args.seed,
        "sample_fraction": args.sample_fraction,
        "image_size": [args.image_size, args.image_size],
        "batch_size": args.batch_size,
        "num_workers": args.num_workers,
        "num_classes": len(splits.class_to_idx),
        "splits": {
            "total": total_samples,
            "train": len(splits.train_samples),
            "val": len(splits.val_samples),
            "test": len(splits.test_samples),
            "train_ratio_actual": round(len(splits.train_samples) / max(1, total_samples), 4),
            "val_ratio_actual": round(len(splits.val_samples) / max(1, total_samples), 4),
            "test_ratio_actual": round(len(splits.test_samples) / max(1, total_samples), 4),
        },
    }

    # Smoke-test fetching a single batch
    images, labels = next(iter(train_loader))
    summary["first_batch_shape"] = list(images.shape)
    summary["first_batch_dtype"] = str(images.dtype)
    summary["first_batch_labels_shape"] = list(labels.shape)

    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
