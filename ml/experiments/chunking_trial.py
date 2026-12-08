"""
ml/experiments/chunking_trial.py — Structure-aware, token-counted chunking experiment.

Builds a CANDIDATE index into ml/experiments/candidate_index/ without touching
backend/.chroma or backend/data/bm25_index.pkl, using only models already
installed locally (no downloads).

Chunking strategy:
  - Extracts all PDF pages cleanly, removing standalone page-number headers.
  - Splits on crop sections and disease headings so each disease's symptoms,
    favorable conditions, and management stay together in one chunk whenever
    they fit within MAX_TOKENS.
  - Counts chunk sizes in tokens using the locally cached all-MiniLM-L6-v2
    WordPiece tokenizer (matching ChromaDB's embedding model).
  - If a single disease section exceeds MAX_TOKENS, splits along line boundaries
    with OVERLAP_TOKENS overlap and prepends the crop + disease heading to each
    continuation chunk.
  - Computes read-only overlap against baseline chunks in backend/.chroma (if
    present) and stores `baseline_doc_ids` in candidate chunk metadata so
    eval_retrieval.py can evaluate eval_golden_questions.json against the
    candidate index without modifying eval_golden_questions.json.
"""

from __future__ import annotations

import argparse
import json
import os
import pickle
import re
import sys
from pathlib import Path
from typing import Any, Optional

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import chromadb
from pypdf import PdfReader
from rank_bm25 import BM25Okapi
from tokenizers import Tokenizer

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
BACKEND_DIR = REPO_ROOT / "backend"
DEFAULT_PDF_DIR = BACKEND_DIR / "data" / "pdfs"
PROD_CHROMA_DIR = BACKEND_DIR / ".chroma"
PROD_BM25_PATH = BACKEND_DIR / "data" / "bm25_index.pkl"

DEFAULT_CANDIDATE_DIR = Path(__file__).resolve().parent / "candidate_index"
DEFAULT_CHROMA_DIR = DEFAULT_CANDIDATE_DIR / "chroma"
DEFAULT_BM25_PATH = DEFAULT_CANDIDATE_DIR / "bm25_index.pkl"
COLLECTION_NAME = "agricultural_extension"

# Installed local MiniLM ONNX model path used by ChromaDB's default embedding function
LOCAL_MINILM_DIR = (
    Path.home() / ".cache" / "chroma" / "onnx_models" / "all-MiniLM-L6-v2" / "onnx"
)
LOCAL_MINILM_TOKENIZER = LOCAL_MINILM_DIR / "tokenizer.json"
LOCAL_MINILM_MODEL = LOCAL_MINILM_DIR / "model.onnx"

MAX_TOKENS = 380
OVERLAP_TOKENS = 40

_CROP_HEADER_RE = re.compile(
    r"^(?:(?:Major\s+)?Diseases\s+of\s+.+|DISEASES\s+OF\s+.+)$",
    re.IGNORECASE,
)
_FUNGICIDE_TABLE_START_RE = re.compile(
    r"^FUNGICIDES\s+AND\s+BACTERICIDES\s+FOR\s+PLANT\s+DISEASE",
    re.IGNORECASE,
)
_NUMBERED_DISEASE_RE = re.compile(r"^\d+\s*\.\s*[A-Za-z]")
_UNNUMBERED_DISEASE_RE = re.compile(
    r"^(?:"
    r"Damping\s+off\s*:"
    r"|Wilt\s*:"
    r"|Leaf\s+spots\s*:"
    r"|Virus\s+diseases\s*:"
    r"|Mosaic\s*:"
    r"|Leaf\s+curl\s*:"
    r"|Banana\s+Bunchy\s+Top\s+Disease\s*:"
    r"|Infectious\s+chlorosis\s*/"
    r"|Banana\s+Bract\s+Mosaic\s+Virus"
    r"|Banana\s+Streak\s+Virus"
    r"|Bacterial\s+wilt\s*:"
    r"|Little\s+leaf\s+of\s+Brinjal\s*:"
    r"|Downy\s+mildew\s*:"
    r"|Powdery\s+mildew\s*:"
    r"|Basal\s+Rot\s*:"
    r"|Bhendi\s+vein\s+clearing\s+virus\s*:"
    r"|Leaf\s+blotch\s*:"
    r"|Phytopthora\s+foot\s+rot\s*/"
    r"|Anthracnose\s*/\s*Pollu"
    r"|Botrytis\s+bud\s+and\s+twig\s+blight"
    r"|Phyllody\s*:"
    r"|Fusarium\s+Wilt\s*:"
    r"|Verticillium\s+Wilt\s*:"
    r")",
    re.IGNORECASE,
)
_TABLE_CATEGORY_RE = re.compile(
    r"^\d+\s*\.\s*(?:"
    r"SEED\s+TREATING|Damping\s+off|Anthracnose|Leaf\s+Blight|Late\s+blight|"
    r"Wilt\s+and\s+Root\s+Rot|Leaf\s+Spot|Powdery\s+Mildew|Rust|Smut|Blast|"
    r"Downy\s+Mildew|SCAB|Bacterial"
    r")\b",
    re.IGNORECASE,
)


def tokenize_bm25(text: str) -> list[str]:
    """Match backend/ingest_pdfs.py BM25 regex tokenization."""
    return re.findall(r"\b\w+(?:-\w+)*\b", text.lower())


def load_installed_tokenizer() -> Tokenizer:
    """Load the already-installed MiniLM WordPiece tokenizer offline; fail if missing."""
    if not LOCAL_MINILM_MODEL.is_file() or not LOCAL_MINILM_TOKENIZER.is_file():
        raise FileNotFoundError(
            "Required local embedding model 'all-MiniLM-L6-v2' not found at "
            f"{LOCAL_MINILM_DIR}. Stopping without downloading."
        )
    tok = Tokenizer.from_file(str(LOCAL_MINILM_TOKENIZER))
    tok.no_padding()
    tok.no_truncation()
    return tok


def count_tokens(text: str, tokenizer: Tokenizer) -> int:
    if not text:
        return 0
    return len(tokenizer.encode(text).ids)


def _assert_safe_output_paths(chroma_dir: Path, bm25_out: Path) -> None:
    """Refuse to write anywhere inside production backend/.chroma or backend/data/bm25_index.pkl."""
    resolved_chroma = chroma_dir.resolve()
    resolved_prod_chroma = PROD_CHROMA_DIR.resolve()
    if resolved_chroma == resolved_prod_chroma or resolved_prod_chroma in resolved_chroma.parents:
        raise ValueError(f"Refusing to write to production ChromaDB path: {resolved_chroma}")

    resolved_bm25 = bm25_out.resolve()
    if resolved_bm25 == PROD_BM25_PATH.resolve():
        raise ValueError(f"Refusing to overwrite production BM25 pickle: {resolved_bm25}")


def extract_clean_lines(pdf_dir: Path) -> list[tuple[str, int, str]]:
    """Extract (source_name, page_num, clean_line) tuples across all PDFs in pdf_dir."""
    pdf_files = sorted(pdf_dir.glob("*.pdf"))
    if not pdf_files:
        raise FileNotFoundError(f"No PDF files found in {pdf_dir}")

    lines_out: list[tuple[str, int, str]] = []
    for pdf_file in pdf_files:
        reader = PdfReader(str(pdf_file))
        for page_idx, page in enumerate(reader.pages, start=1):
            raw = page.extract_text() or ""
            for raw_line in raw.splitlines():
                stripped = re.sub(r"\s+", " ", raw_line).strip()
                if not stripped:
                    continue
                # Strip standalone printed book page numbers (e.g. "293".."353")
                if re.fullmatch(r"\d{3}", stripped):
                    continue
                lines_out.append((pdf_file.name, page_idx, stripped))
    return lines_out


def split_into_disease_sections(
    lines: list[tuple[str, int, str]],
) -> list[dict[str, Any]]:
    """
    Group lines into structure-aware sections split on crop & disease headings.

    Keeps each disease's heading, symptoms, favorable conditions, and management
    together as a single logical section.
    """
    sections: list[dict[str, Any]] = []
    current_crop = "Introduction"
    current_disease = "Introduction"
    current_lines: list[str] = []
    current_pages: list[int] = []
    current_source = lines[0][0] if lines else ""
    in_tables = False
    pending_group_header: Optional[str] = None

    def _flush() -> None:
        nonlocal current_lines, current_pages
        if not current_lines:
            return
        body = "\n".join(current_lines).strip()
        if not body:
            current_lines = []
            current_pages = []
            return
        sections.append({
            "source": current_source,
            "crop": current_crop,
            "disease": current_disease,
            "page_start": min(current_pages) if current_pages else 1,
            "page_end": max(current_pages) if current_pages else 1,
            "lines": list(current_lines),
        })
        current_lines = []
        current_pages = []

    for idx, (source, page_num, line) in enumerate(lines):
        current_source = source

        if _FUNGICIDE_TABLE_START_RE.match(line):
            _flush()
            in_tables = True
            current_crop = "FUNGICIDES AND BACTERICIDES FOR PLANT DISEASE MANAGEMENT"
            current_disease = current_crop
            pending_group_header = None
            current_lines = [line]
            current_pages = [page_num]
            continue

        if in_tables:
            if line.upper() == "MANAGEMENT" and not current_lines:
                continue
            if _TABLE_CATEGORY_RE.match(line):
                _flush()
                current_disease = line
                current_lines = [line]
                current_pages = [page_num]
            else:
                current_lines.append(line)
                current_pages.append(page_num)
            continue

        # Handle two-line crop header: "Major Diseases of Chillies, Tomato..." + "and water melon..."
        if _CROP_HEADER_RE.match(line):
            # Ignore a mid-sentence line like "diseases of National importance..."
            if line[0].islower():
                current_lines.append(line)
                current_pages.append(page_num)
                continue
            _flush()
            pending_group_header = None
            crop_title = line
            # Peek one line ahead if the crop title wraps onto the next line
            if idx + 1 < len(lines) and lines[idx + 1][2].startswith("and water melon"):
                crop_title = f"{line} {lines[idx + 1][2]}"
            current_crop = crop_title
            current_disease = crop_title
            continue

        if line.startswith("and water melon and their management") and current_crop.startswith("Major Diseases"):
            continue

        # Check for group headers that immediately precede individual disease headings
        if re.match(r"^(?:5\.\s*Viral\s+diseases\s+of\s+Banana|Virus\s+diseases:\s*Mosaic\s+and\s+Leaf\s+curl)$", line, re.I):
            _flush()
            pending_group_header = line
            continue

        is_disease_heading = bool(
            _NUMBERED_DISEASE_RE.match(line) or _UNNUMBERED_DISEASE_RE.match(line)
        )
        # Avoid splitting on sub-item inside Virus diseases if it's just a 1-line intro
        if is_disease_heading:
            _flush()
            current_disease = line
            if pending_group_header:
                current_lines = [pending_group_header, line]
                pending_group_header = None
            else:
                current_lines = [line]
            current_pages = [page_num]
            continue

        if pending_group_header:
            current_lines.append(pending_group_header)
            pending_group_header = None
        current_lines.append(line)
        current_pages.append(page_num)

    _flush()

    # Merge tiny header-only sections (e.g., "DISEASES OF FLOWERS AND THEIR MANAGEMENT")
    merged: list[dict[str, Any]] = []
    for sec in sections:
        if len(sec["lines"]) == 1 and sec["crop"] == sec["disease"]:
            continue
        merged.append(sec)
    return merged


def chunk_sections_by_tokens(
    sections: list[dict[str, Any]],
    tokenizer: Tokenizer,
    max_tokens: int = MAX_TOKENS,
    overlap_tokens: int = OVERLAP_TOKENS,
) -> list[dict[str, Any]]:
    """
    Convert disease sections into token-bounded chunks.

    Each disease section stays intact as a single chunk when <= max_tokens.
    Sections larger than max_tokens are split on line boundaries with
    overlap_tokens overlap, keeping the crop + disease header on every chunk.
    """
    chunks: list[dict[str, Any]] = []

    for sec in sections:
        crop = sec["crop"]
        disease = sec["disease"]
        sec_lines = list(sec["lines"])

        # Prepend crop header if not already present in the section's opening line
        header_prefix = ""
        if crop and crop != disease and crop.lower() not in sec_lines[0].lower():
            header_prefix = crop

        full_lines = ([header_prefix] if header_prefix else []) + sec_lines
        full_text = "\n".join(full_lines).strip()
        tok_len = count_tokens(full_text, tokenizer)

        if tok_len <= max_tokens:
            chunks.append({
                "text": full_text,
                "token_count": tok_len,
                "source": sec["source"],
                "crop": crop,
                "disease": disease,
                "page_start": sec["page_start"],
                "page_end": sec["page_end"],
                "part": 1,
                "total_parts": 1,
            })
            continue

        # Split long disease section along line boundaries, preserving header context
        context_header = (
            f"{crop} | {disease}"
            if crop and crop != disease
            else disease
        )
        header_tokens = count_tokens(context_header, tokenizer) + 1
        effective_limit = max(64, max_tokens - header_tokens)

        sub_chunks_lines: list[list[str]] = []
        current_group: list[str] = []
        current_toks = 0

        for line in sec_lines:
            line_toks = count_tokens(line, tokenizer)
            if current_group and (current_toks + line_toks > effective_limit):
                sub_chunks_lines.append(current_group)
                # Build token-bounded overlap tail from previous lines
                overlap_group: list[str] = []
                overlap_toks = 0
                for prev_line in reversed(current_group):
                    pt = count_tokens(prev_line, tokenizer)
                    if overlap_group and overlap_toks + pt > overlap_tokens:
                        break
                    overlap_group.insert(0, prev_line)
                    overlap_toks += pt
                    if overlap_toks >= overlap_tokens:
                        break
                current_group = overlap_group + [line]
                current_toks = sum(count_tokens(x, tokenizer) for x in current_group)
            else:
                current_group.append(line)
                current_toks += line_toks

        if current_group:
            sub_chunks_lines.append(current_group)

        total_parts = len(sub_chunks_lines)
        for part_idx, group_lines in enumerate(sub_chunks_lines, start=1):
            if part_idx == 1:
                body_lines = ([header_prefix] if header_prefix else []) + group_lines
            else:
                # Ensure continuation chunk begins with crop | disease context
                body_lines = [f"{context_header} (cont.)"] + group_lines
            text = "\n".join(body_lines).strip()
            chunks.append({
                "text": text,
                "token_count": count_tokens(text, tokenizer),
                "source": sec["source"],
                "crop": crop,
                "disease": disease,
                "page_start": sec["page_start"],
                "page_end": sec["page_end"],
                "part": part_idx,
                "total_parts": total_parts,
            })

    return chunks


def _word_shingles(text: str, n: int = 3) -> set[tuple[str, ...]]:
    words = re.findall(r"[a-z0-9]+", text.lower())
    if len(words) < n:
        return {tuple(words)} if words else set()
    return {tuple(words[i : i + n]) for i in range(len(words) - n + 1)}


def align_baseline_doc_ids(
    chunks: list[dict[str, Any]],
    prod_chroma_dir: Path = PROD_CHROMA_DIR,
) -> dict[int, list[str]]:
    """
    Read-only alignment from baseline backend/.chroma doc_ids to candidate chunk indices.

    Never writes to prod_chroma_dir. Returns {candidate_idx: [baseline_doc_id, ...]}.
    """
    if not prod_chroma_dir.exists():
        return {}

    client = chromadb.PersistentClient(path=str(prod_chroma_dir))
    try:
        collection = client.get_collection(name=COLLECTION_NAME)
    except Exception:
        return {}

    baseline = collection.get(include=["documents"])
    base_ids = baseline.get("ids") or []
    base_docs = baseline.get("documents") or []
    if not base_ids:
        return {}

    cand_shingles = [_word_shingles(c["text"], n=3) for c in chunks]
    cand_words = [set(re.findall(r"[a-z0-9]+", c["text"].lower())) for c in chunks]
    cand_to_base: dict[int, list[str]] = {}

    for base_id, base_text in zip(base_ids, base_docs):
        b_shingles = _word_shingles(base_text, n=3)
        b_words = set(re.findall(r"[a-z0-9]+", base_text.lower()))
        scores: list[tuple[int, float]] = []
        for idx in range(len(chunks)):
            if b_shingles:
                overlap = len(b_shingles & cand_shingles[idx]) / len(b_shingles)
            elif b_words:
                overlap = len(b_words & cand_words[idx]) / len(b_words)
            else:
                overlap = 0.0
            scores.append((idx, overlap))

        scores.sort(key=lambda pair: pair[1], reverse=True)
        if not scores or scores[0][1] <= 0.0:
            continue

        best_idx, _best_score = scores[0]
        matched_indices = [best_idx]
        for idx, score in scores[1:]:
            if score >= 0.28:
                matched_indices.append(idx)

        for idx in matched_indices:
            cand_to_base.setdefault(idx, []).append(str(base_id))

    return cand_to_base


def build_candidate_index(
    pdf_dir: Path = DEFAULT_PDF_DIR,
    chroma_dir: Path = DEFAULT_CHROMA_DIR,
    bm25_out: Path = DEFAULT_BM25_PATH,
    max_tokens: int = MAX_TOKENS,
    overlap_tokens: int = OVERLAP_TOKENS,
) -> dict[str, Any]:
    """Build the structure-aware token-counted candidate ChromaDB + BM25 index."""
    _assert_safe_output_paths(chroma_dir, bm25_out)
    tokenizer = load_installed_tokenizer()

    raw_lines = extract_clean_lines(pdf_dir)
    sections = split_into_disease_sections(raw_lines)
    chunks = chunk_sections_by_tokens(
        sections,
        tokenizer,
        max_tokens=max_tokens,
        overlap_tokens=overlap_tokens,
    )

    cand_to_base = align_baseline_doc_ids(chunks, prod_chroma_dir=PROD_CHROMA_DIR)

    doc_ids: list[str] = [f"cand_{i}" for i in range(len(chunks))]
    doc_texts: list[str] = [c["text"] for c in chunks]
    doc_metas: list[dict[str, Any]] = []
    for idx, c in enumerate(chunks):
        meta: dict[str, Any] = {
            "source": c["source"],
            "crop": c["crop"],
            "disease": c["disease"],
            "page_start": int(c["page_start"]),
            "page_end": int(c["page_end"]),
            "token_count": int(c["token_count"]),
            "part": int(c["part"]),
            "total_parts": int(c["total_parts"]),
        }
        if idx in cand_to_base:
            meta["baseline_doc_ids"] = json.dumps(cand_to_base[idx])
        doc_metas.append(meta)

    chroma_dir.mkdir(parents=True, exist_ok=True)
    client = chromadb.PersistentClient(path=str(chroma_dir))
    try:
        client.delete_collection(name=COLLECTION_NAME)
    except Exception:
        pass
    collection = client.get_or_create_collection(name=COLLECTION_NAME)

    batch_size = 200
    for start in range(0, len(doc_ids), batch_size):
        end = min(start + batch_size, len(doc_ids))
        collection.add(
            ids=doc_ids[start:end],
            documents=doc_texts[start:end],
            metadatas=doc_metas[start:end],
        )

    tokenized_corpus = [tokenize_bm25(text) for text in doc_texts]
    bm25_index = BM25Okapi(tokenized_corpus)
    bm25_out.parent.mkdir(parents=True, exist_ok=True)
    with open(bm25_out, "wb") as f:
        pickle.dump(
            {
                "bm25": bm25_index,
                "doc_ids": doc_ids,
                "doc_texts": doc_texts,
            },
            f,
        )

    token_counts = [c["token_count"] for c in chunks]
    return {
        "num_sections": len(sections),
        "num_chunks": len(chunks),
        "min_tokens": min(token_counts) if token_counts else 0,
        "max_tokens": max(token_counts) if token_counts else 0,
        "avg_tokens": (sum(token_counts) / len(token_counts)) if token_counts else 0.0,
        "chroma_dir": str(chroma_dir),
        "bm25_out": str(bm25_out),
    }


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Build structure-aware, token-counted candidate RAG index."
    )
    parser.add_argument("--pdf-dir", type=Path, default=DEFAULT_PDF_DIR)
    parser.add_argument("--chroma-dir", type=Path, default=DEFAULT_CHROMA_DIR)
    parser.add_argument("--bm25-out", type=Path, default=DEFAULT_BM25_PATH)
    parser.add_argument("--max-tokens", type=int, default=MAX_TOKENS)
    parser.add_argument("--overlap-tokens", type=int, default=OVERLAP_TOKENS)
    args = parser.parse_args(argv)

    summary = build_candidate_index(
        pdf_dir=args.pdf_dir,
        chroma_dir=args.chroma_dir,
        bm25_out=args.bm25_out,
        max_tokens=args.max_tokens,
        overlap_tokens=args.overlap_tokens,
    )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
