import hashlib
import json

import pytest
from pypdf import PdfWriter

from backend.ingest_pdfs import assign_chunk_ids, load_manifest, validate_pdf_manifest, _metadata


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
    first = record("a.pdf", 0)
    second = record("b.pdf", 182)
    second.update(source_type="table", language="en", crops=["tamil_nadu_general"])
    ids, _ = assign_chunk_ids([(first, "a1"), (first, "a2"), (second, "b1")])
    assert ids == ["doc_0", "doc_1", "doc_182"]
    metadata = _metadata(second, "b.pdf", 1)
    assert metadata["source_type"] == "table"
    assert metadata["crops"] == "tamil_nadu_general"


def test_adding_second_source_does_not_change_existing_ids():
    first, second = record("a.pdf", 0), record("b.pdf", 182)
    original_chunks = [(first, f"chunk {index}") for index in range(182)]
    original, _ = assign_chunk_ids(original_chunks)
    combined, _ = assign_chunk_ids(original_chunks + [(second, "later source")])
    assert original == [f"doc_{index}" for index in range(182)]
    assert combined[:182] == original
    assert combined[182] == "doc_182"


def test_field_crop_manifest_and_overlapping_source_chunks_raise(tmp_path):
    field_crops = {
        **record("TNAU Crop Production Guide Field Crops.pdf", 2000, sha=None),
        "source_name": "TNAU Crop Production Guide (Field Crops)",
        "crops": ["paddy", "groundnut", "cotton"],
        "url": "https://agritech.tnau.ac.in/crop_protection/crop_prot.html",
        "licence_note": "TNAU Agritech Portal copyright; keep source PDF out of repository unless redistribution permission is confirmed",
    }
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(json.dumps([record("a.pdf", 0), record("b.pdf", 182), field_crops]), encoding="utf-8")
    manifest = load_manifest(manifest_path)
    assert manifest[2]["id_start"] == 2000
    assert manifest[2]["crops"] == ["paddy", "groundnut", "cotton"]

    first, second = record("first.pdf", 0), record("second.pdf", 2)
    with pytest.raises(ValueError, match="overlap id_start 2 of second.pdf"):
        assign_chunk_ids([(first, "chunk 1"), (first, "chunk 2"), (first, "chunk 3")], [first, second])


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
