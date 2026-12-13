"""Unit and smoke tests for Phase 3.1 Task 1: ml/dataset.py."""

import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
transforms = pytest.importorskip("torchvision.transforms")
pytest.importorskip("sklearn")

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ml.dataset import (
    DEFAULT_BATCH_SIZE,
    DEFAULT_IMAGE_SIZE,
    DEFAULT_NUM_WORKERS,
    DEFAULT_SEED,
    IMAGENET_MEAN,
    IMAGENET_STD,
    PLANTVILLAGE_CLASSES,
    RandomKernelGaussianBlur,
    create_dataloaders,
    generate_toy_dataset_on_disk,
    get_eval_transforms,
    get_train_transforms,
    main,
    stratified_split_samples,
)


def test_constants_and_memory_safeguards():
    """Verify 8 GB RAM budget defaults and 38 PlantVillage classes."""
    assert len(PLANTVILLAGE_CLASSES) == 38
    assert DEFAULT_IMAGE_SIZE == 224
    assert DEFAULT_BATCH_SIZE == 16
    assert DEFAULT_NUM_WORKERS == 2
    assert DEFAULT_SEED == 42
    assert IMAGENET_MEAN == (0.485, 0.456, 0.406)
    assert IMAGENET_STD == (0.229, 0.224, 0.225)


def test_augmentation_pipeline_components():
    """Verify training and evaluation transforms contain required operations."""
    train_tf = get_train_transforms(image_size=224)
    eval_tf = get_eval_transforms(image_size=224)

    train_types = [type(t) for t in train_tf.transforms]
    assert transforms.Resize in train_types
    assert transforms.RandomRotation in train_types
    assert transforms.RandomHorizontalFlip in train_types
    assert transforms.RandomVerticalFlip in train_types
    assert transforms.ColorJitter in train_types
    assert RandomKernelGaussianBlur in train_types
    assert transforms.ToTensor in train_types
    assert transforms.Normalize in train_types

    # Verify rotation angle is (-20, 20)
    rot = next(t for t in train_tf.transforms if isinstance(t, transforms.RandomRotation))
    assert list(rot.degrees) == [-20.0, 20.0]

    # Verify ImageNet normalization parameters
    norm = next(t for t in train_tf.transforms if isinstance(t, transforms.Normalize))
    assert tuple(norm.mean) == IMAGENET_MEAN
    assert tuple(norm.std) == IMAGENET_STD

    eval_types = [type(t) for t in eval_tf.transforms]
    assert eval_types == [transforms.Resize, transforms.ToTensor, transforms.Normalize]


def test_stratified_split_determinism_and_ratios():
    """Verify 70/15/15 stratified splitting is deterministic with seed=42."""
    class_to_idx = {cls_name: i for i, cls_name in enumerate(PLANTVILLAGE_CLASSES[:5])}
    synthetic_samples = []
    for cls_idx in range(5):
        for i in range(40):
            synthetic_samples.append((f"fake_{cls_idx}_{i}.jpg", cls_idx))

    splits_a = stratified_split_samples(
        samples=synthetic_samples,
        class_to_idx=class_to_idx,
        seed=42,
    )
    splits_b = stratified_split_samples(
        samples=synthetic_samples,
        class_to_idx=class_to_idx,
        seed=42,
    )

    assert splits_a.train_samples == splits_b.train_samples
    assert splits_a.val_samples == splits_b.val_samples
    assert splits_a.test_samples == splits_b.test_samples

    # 200 total -> 140 train (70%), 30 val (15%), 30 test (15%)
    assert len(splits_a.train_samples) == 140
    assert len(splits_a.val_samples) == 30
    assert len(splits_a.test_samples) == 30

    # Check per-class stratification in train (28 per class), val (6 per class), test (6 per class)
    for cls_idx in range(5):
        assert sum(1 for _, lbl in splits_a.train_samples if lbl == cls_idx) == 28
        assert sum(1 for _, lbl in splits_a.val_samples if lbl == cls_idx) == 6
        assert sum(1 for _, lbl in splits_a.test_samples if lbl == cls_idx) == 6


def test_dataloader_and_sample_fraction_smoke(tmp_path: Path):
    """Verify create_dataloaders and CLI --sample_fraction on a synthetic dataset."""
    subset_classes = PLANTVILLAGE_CLASSES[:4]
    generate_toy_dataset_on_disk(
        target_dir=tmp_path,
        classes=subset_classes,
        images_per_class=20,
        image_size=224,
        seed=42,
    )

    train_loader, val_loader, test_loader, splits = create_dataloaders(
        data_dir=tmp_path,
        dataset_type="plantvillage",
        sample_fraction=0.5,
        batch_size=16,
        num_workers=0,  # fast in-process check for unit test
        seed=42,
    )

    total = len(splits.train_samples) + len(splits.val_samples) + len(splits.test_samples)
    assert total == 40  # 50% of 80 images
    batch_x, batch_y = next(iter(train_loader))
    assert batch_x.shape == (16, 3, 224, 224)
    assert batch_x.dtype == torch.float32
    assert batch_y.shape == (16,)

    # Verify CLI entrypoint with --sample_fraction
    rc = main(
        [
            "--data_dir",
            str(tmp_path),
            "--sample_fraction",
            "0.5",
            "--num_workers",
            "0",
        ]
    )
    assert rc == 0
