"""Manifest registration, deterministic IDs, and manual-only PHI tests."""
import re
from pathlib import Path

from backend.ingest_pdfs import assign_chunk_ids, load_manifest, verify_corpus
from backend.services import extension_db, rag_guardrail


REPO_ROOT = Path(__file__).resolve().parents[1]
MANIFEST_PATH = REPO_ROOT / "backend" / "data" / "corpus_manifest.json"
PDF_DIR = REPO_ROOT / "backend" / "data" / "pdfs"


def test_fungicide_manifest_order_hashes_and_existing_entries_are_preserved():
    manifest = load_manifest(MANIFEST_PATH)

    assert [entry["id_start"] for entry in manifest] == [0, 182, 2000, 5000, 6000]
    assert [entry["file"] for entry in manifest[:3]] == [
        "TNAU Major Diseases of Horticultural Crops Book.pdf",
        "MUP (insecticide)  30.09.2026.pdf",
        "AGRICULTURE.pdf",
    ]
    assert [entry["sha256"] for entry in manifest[:3]] == [
        "25d4f6389e1af8e2aa27e9866de4376c046989e7925ee2953bbdf5cadc5bcd1e",
        "e0aaa0826d1134361ccba09ae649dbbda442ef8773c35af70e14282fe4d6ced1",
        "adbb66a8efc7bc24cb6b4afc99782519cf41d8b1ca0414c486db6627d7bc5c7f",
    ]
    assert all(re.fullmatch(r"[0-9a-f]{64}", str(entry["sha256"])) for entry in manifest)
    assert manifest[3]["file"] == "Fungicide MUP  as on 30.09.2026.pdf"
    assert manifest[4]["file"] == "3. bio fungicides MUP as on 30.09.2026.pdf"


def test_verify_corpus_hashes_and_preserves_tnau_doc_ids(capsys):
    assert verify_corpus(PDF_DIR, MANIFEST_PATH) is True
    assert "TNAU produces exactly doc_0..doc_181 (182 IDs)" in capsys.readouterr().out


def test_fungicide_sources_receive_disjoint_manifest_id_ranges():
    manifest = load_manifest(MANIFEST_PATH)
    fungicide, bio_fungicide = manifest[3], manifest[4]
    source_chunks = [
        (fungicide, "synthetic chemical fungicide table row 1"),
        (fungicide, "synthetic chemical fungicide table row 2"),
        (bio_fungicide, "synthetic bio-fungicide table row 1"),
        (bio_fungicide, "synthetic bio-fungicide table row 2"),
    ]

    ids, _ = assign_chunk_ids(source_chunks, manifest)
    assert ids == ["doc_5000", "doc_5001", "doc_6000", "doc_6001"]
    assert set(ids).isdisjoint({f"doc_{index}" for index in range(182)})


def test_extractive_safe_dosage_phi_is_set_only_when_explicit_in_passage():
    examples = [
        ("PHI: 5 days", 5),
        ("waiting period 7 days", 7),
        ("No pre-harvest interval is stated.", None),
    ]
    for index, (phi_text, expected_phi) in enumerate(examples, start=1):
        passage = f"Tomato early blight. Mancozeb 2 g/L. {phi_text}"
        chunk = extension_db.ScoredChunk(
            "doc_manual", passage, 0.92,
            chunk_id=f"chunk_{index}", source_pdf="Fungicide MUP.pdf", page=1,
        )
        result = rag_guardrail.build_extractive_rag_answer(
            crop_type="Tomato",
            farmer_comment="early blight",
            scored_chunks=[chunk],
        )

        assert len(result.safe_dosages) == 1
        dosage = result.safe_dosages[0]
        assert dosage.chemical_name.lower() == "mancozeb"
        assert dosage.dosage == "2"
        assert dosage.unit.lower() == "g/l"
        assert dosage.pre_harvest_interval_days == expected_phi
