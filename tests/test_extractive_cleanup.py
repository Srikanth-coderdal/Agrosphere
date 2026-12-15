"""
Phase 2/3 Verification: Layer 3 Extractive Cleanup Test (tests/test_extractive_cleanup.py).

Verifies:
- Page headers, running titles, and page numbers are removed from the extracted text
  (e.g. '315 DISEASES OF TOMATO (refer previous page for ...').
- Chemical dosages and Pre-Harvest Interval (PHI) survive unchanged and grounded.
- Extracted templated response formats Disease Name, Treatment & Dosage, Pre-Harvest Interval,
  and Source Citation on separate lines.
"""
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parent.parent
BACKEND_DIR = REPO_ROOT / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

import pytest
from services.rag_guardrail import build_extractive_rag_answer


def test_extractive_answer_cleans_headers_and_preserves_dosage():
    """Prove page headers and page numbers are stripped and dosage survives unchanged."""
    # Made-up chunk text containing a page header, running cross-reference, a page number, and a dosage
    made_up_chunk = (
        "315 DISEASES OF TOMATO (refer previous page for symptoms)\n"
        "1. Early Blight : Alternaria solani\n"
        "Symptoms: Dark brown concentric spots on leaflets.\n"
        "Management: Spray Mancozeb 2.5 g/lit twice at 15-day intervals. Pre-harvest interval is 7 days.\n"
        "315\n"
    )

    scored_chunks = [("doc_test_101", made_up_chunk, 0.89)]

    response = build_extractive_rag_answer(
        crop_type="Tomato",
        farmer_comment="spots on leaves",
        scored_chunks=scored_chunks,
    )

    # 1. Prove page header is removed
    assert "DISEASES OF TOMATO" not in response.verified_treatment
    assert "refer previous page" not in response.verified_treatment
    assert "DISEASES OF TOMATO" not in response.pathogen

    # 2. Prove standalone page number 315 is removed
    lines = [line.strip() for line in response.verified_treatment.splitlines() if line.strip()]
    for line in lines:
        assert not line.startswith("315 ")
        assert line != "315"

    # 3. Prove dosage and PHI survive unchanged
    assert len(response.safe_dosages) >= 1
    mancozeb_entry = next(
        (d for d in response.safe_dosages if d.chemical_name.lower() == "mancozeb"),
        None,
    )
    assert mancozeb_entry is not None
    assert mancozeb_entry.chemical_name == "Mancozeb"
    assert mancozeb_entry.dosage == "2.5"
    assert "g/lit" in mancozeb_entry.unit
    assert mancozeb_entry.pre_harvest_interval_days == 7

    # Dosage must literally appear in the treatment text
    assert "Mancozeb" in response.verified_treatment
    assert "2.5" in response.verified_treatment
    assert "7 days" in response.verified_treatment

    # 4. Prove Disease Name, Treatment & Dosage, Pre-Harvest Interval (PHI) and Source Citation are on separate lines
    assert len(lines) >= 4  # The source excerpt follows the four summary lines.
    assert lines[0].startswith("Disease Name:")
    assert lines[1].startswith("Treatment & Dosage:")
    assert lines[2].startswith("Pre-Harvest Interval (PHI):")
    assert lines[3].startswith("Source Citation:")
