import ast
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
BACKEND_DIR = REPO_ROOT / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from services.ensemble_service import LocalONNXClassifier, PLANTVILLAGE_CLASSES


def test_classifier_initializes_without_ml_package_or_model_files(monkeypatch, tmp_path):
    monkeypatch.setitem(sys.modules, "ml", None)
    classifier = LocalONNXClassifier(
        onnx_path=tmp_path / "missing.onnx",
        meta_path=tmp_path / "missing_meta.json",
        class_indices_path=tmp_path / "missing_class_indices.json",
    )

    assert classifier.is_ready() is False


def test_backend_plantvillage_classes_match_training_taxonomy():
    dataset = pytest.importorskip("ml.dataset")

    assert PLANTVILLAGE_CLASSES == dataset.PLANTVILLAGE_CLASSES


def test_backend_python_files_do_not_import_ml():
    excluded_parts = {"venv", ".chroma", "__pycache__"}
    offenders = []

    for path in BACKEND_DIR.rglob("*.py"):
        if excluded_parts.intersection(path.parts):
            continue
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import) and any(
                alias.name == "ml" or alias.name.startswith("ml.") for alias in node.names
            ):
                offenders.append(f"{path.relative_to(REPO_ROOT)}:{node.lineno}")
            elif isinstance(node, ast.ImportFrom) and node.module and (
                node.module == "ml" or node.module.startswith("ml.")
            ):
                offenders.append(f"{path.relative_to(REPO_ROOT)}:{node.lineno}")

    assert offenders == []
