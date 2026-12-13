import hashlib
import json

import pytest
from pypdf import PdfWriter

from backend.ingest_pdfs import assign_chunk_ids, validate_pdf_manifest


def make_pdf(path):
    writer = PdfWriter()
    writer.add_blank_page(width=72, height=72)
    with path.open("wb") as output:
        writer.write(output)


def record(filename, start, sha="0" * 64):
    return {
        "file": filename,
        "source_name": filename,
        "source_type": "prose",
        "url": None,
        "downloaded": None,
        "sha256": sha,
        "licence_note": "test",
        "language": "en",
        "crops": [],
        "id_start": start,
    }


def test_second_source_starts_after_first():
    first, second = record("a.pdf", 0), record("b.pdf", 182)
    ids, _ = assign_chunk_ids([(first, "a1"), (first, "a2"), (second, "b1")])
    assert ids == ["doc_0", "doc_1", "doc_182"]


def test_adding_second_source_does_not_change_existing_ids():
    first, second = record("a.pdf", 0), record("b.pdf", 182)
    original, _ = assign_chunk_ids([(first, "a1"), (first, "a2")])
    combined, _ = assign_chunk_ids([(first, "a1"), (first, "a2"), (second, "b1")])
    assert combined[:len(original)] == original


def test_pdf_missing_from_manifest_raises(tmp_path):
    make_pdf(tmp_path / "unlisted.pdf")
    with pytest.raises(ValueError, match="missing from corpus manifest"):
        validate_pdf_manifest(tmp_path, [])


def test_changed_sha256_is_detected(tmp_path):
    from backend.ingest_pdfs import verify_corpus

    pdf_path = tmp_path / "TNAU Major Diseases of Horticultural Crops Book.pdf"
    make_pdf(pdf_path)
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(json.dumps([record(pdf_path.name, 0)]), encoding="utf-8")
    assert hashlib.sha256(pdf_path.read_bytes()).hexdigest() != "0" * 64
    assert verify_corpus(tmp_path, manifest_path) is False
