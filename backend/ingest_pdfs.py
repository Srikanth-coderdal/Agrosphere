"""Standalone CLI ingestion for AgroSphere's RAG corpus."""

from __future__ import annotations

import argparse
import hashlib
import json
import pickle
import re
import sys
from pathlib import Path
from typing import List, Optional

import chromadb
from rank_bm25 import BM25Okapi

try:
    from langchain_text_splitters import RecursiveCharacterTextSplitter
except ImportError:
    from langchain.text_splitter import RecursiveCharacterTextSplitter

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_PDF_DIR = BASE_DIR / "data" / "pdfs"
DEFAULT_CHROMA_DIR = BASE_DIR / ".chroma"
DEFAULT_BM25_PATH = BASE_DIR / "data" / "bm25_index.pkl"
DEFAULT_MANIFEST = BASE_DIR / "data" / "corpus_manifest.json"
COLLECTION_NAME = "agricultural_extension"
CHUNK_SIZE = 600
CHUNK_OVERLAP = 100


def tokenize(text: str) -> list[str]:
    """Tokenize corpus preserving hyphenated agronomic terms."""
    return re.findall(r"\b\w+(?:-\w+)*\b", text.lower())


def load_manifest(manifest_path: Path) -> list[dict]:
    with open(manifest_path, encoding="utf-8") as manifest_file:
        manifest = json.load(manifest_file)
    required = {"file", "source_name", "source_type", "url", "downloaded", "sha256", "licence_note", "language", "crops", "id_start"}
    if not isinstance(manifest, list):
        raise ValueError("Corpus manifest must be a list of source records")
    files = set()
    previous_id_start = None
    for record in manifest:
        if not isinstance(record, dict) or not required.issubset(record):
            raise ValueError("Each manifest record must contain all required source fields")
        if record["source_type"] not in {"prose", "table"}:
            raise ValueError(f"Invalid source_type for {record['file']}")
        if record["file"] in files:
            raise ValueError(f"Duplicate manifest file: {record['file']}")
        if not isinstance(record["id_start"], int) or record["id_start"] < 0:
            raise ValueError(f"Invalid id_start for {record['file']}")
        if previous_id_start is not None and record["id_start"] <= previous_id_start:
            raise ValueError("Manifest id_start values must be strictly increasing")
        previous_id_start = record["id_start"]
        files.add(record["file"])
    return manifest


def validate_pdf_manifest(pdf_dir: Path, manifest: list[dict]) -> list[tuple[dict, Path]]:
    pdf_files = {path.name: path for path in pdf_dir.glob("*.pdf")}
    manifest_files = {record["file"] for record in manifest}
    missing_records = sorted(set(pdf_files) - manifest_files)
    if missing_records:
        raise ValueError("PDF missing from corpus manifest: " + ", ".join(missing_records))
    unavailable = [record["file"] for record in manifest
                   if record["file"] not in pdf_files and record["sha256"] is not None]
    if unavailable:
        raise ValueError("Manifest PDF not found and has no null sha256: " + ", ".join(unavailable))
    return [(record, pdf_files[record["file"]]) for record in manifest if record["file"] in pdf_files]


def _metadata(record: dict, filename: str, page: int) -> dict:
    return {"source": filename, "page": int(page), "source_name": str(record["source_name"]),
            "source_type": str(record["source_type"]), "language": str(record["language"]),
            "crops": ",".join(map(str, record["crops"]))}


def _extract_sources(pdf_dir: Path, manifest: list[dict]):
    sources = validate_pdf_manifest(pdf_dir, manifest)
    try:
        from langchain_community.document_loaders import PyPDFLoader
    except ImportError:
        from pypdf import PdfReader
        from langchain_core.documents import Document
        for record, path in sources:
            print(f"[Extract] Loading PDF via pypdf: {path.name} ...")
            for page_idx, page in enumerate(PdfReader(str(path)).pages):
                text = page.extract_text() or ""
                if text.strip():
                    yield record, Document(page_content=text, metadata=_metadata(record, path.name, page_idx + 1))
    else:
        for record, path in sources:
            print(f"[Extract] Loading PDF: {path.name} ...")
            for doc in PyPDFLoader(str(path)).load():
                doc.metadata.update(_metadata(record, path.name, doc.metadata.get("page", 0)))
                yield record, doc


def assign_chunk_ids(
    source_chunks: list[tuple[dict, object]], manifest: Optional[list[dict]] = None
) -> tuple[list[str], list[object]]:
    """Assign sequential IDs within each source, anchored at manifest id_start."""
    next_id: dict[str, int] = {}
    bounds = {
        record["file"]: manifest[index + 1]["id_start"]
        for index, record in enumerate(manifest or [])
        if index + 1 < len(manifest or [])
    }
    next_files = {
        record["file"]: manifest[index + 1]["file"]
        for index, record in enumerate(manifest or [])
        if index + 1 < len(manifest or [])
    }
    ids, chunks = [], []
    for record, chunk in source_chunks:
        filename = record["file"]
        number = next_id.setdefault(filename, record["id_start"])
        if filename in bounds and number >= bounds[filename]:
            raise ValueError(
                f"Chunks for {filename} overlap id_start {bounds[filename]} "
                f"of {next_files[filename]}"
            )
        ids.append(f"doc_{number}")
        next_id[filename] = number + 1
        chunks.append(chunk)
    return ids, chunks


def verify_corpus(pdf_dir: Path, manifest_path: Path) -> bool:
    try:
        manifest = load_manifest(manifest_path)
        sources = validate_pdf_manifest(pdf_dir, manifest)
        for record, path in sources:
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            if digest.lower() != str(record["sha256"]).lower():
                raise ValueError(f"SHA-256 mismatch for {path.name}")
        tnau = [record for record, _ in sources if record["file"] == "TNAU Major Diseases of Horticultural Crops Book.pdf"]
        if len(tnau) != 1 or tnau[0]["id_start"] != 0:
            raise ValueError("TNAU source must be present with id_start 0")
        from pypdf import PdfReader
        from langchain_core.documents import Document
        pages = [Document(page_content=(page.extract_text() or ""), metadata=_metadata(tnau[0], tnau[0]["file"], index + 1))
                 for index, page in enumerate(PdfReader(str(next(path for record, path in sources if record is tnau[0]))).pages)]
        chunks = RecursiveCharacterTextSplitter(chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP).split_documents(pages)
        expected = [f"doc_{i}" for i in range(182)]
        actual = [f"doc_{tnau[0]['id_start'] + i}" for i in range(len(chunks))]
        if actual != expected:
            raise ValueError(f"TNAU IDs differ: expected 182 IDs doc_0..doc_181, produced {len(chunks)}")
        print("PASS: manifest hashes match and TNAU produces exactly doc_0..doc_181 (182 IDs).")
        return True
    except Exception as exc:
        print(f"FAIL: {exc}")
        return False


def ingest_pdfs(pdf_dir: Optional[Path] = None, chroma_dir: Optional[Path] = None,
                bm25_out: Optional[Path] = None, manifest_path: Optional[Path] = None) -> None:
    pdf_dir = Path(pdf_dir) if pdf_dir else DEFAULT_PDF_DIR
    chroma_dir = Path(chroma_dir) if chroma_dir else DEFAULT_CHROMA_DIR
    bm25_out = Path(bm25_out) if bm25_out else DEFAULT_BM25_PATH
    manifest_path = Path(manifest_path) if manifest_path else DEFAULT_MANIFEST
    print("=" * 60)
    print("AgroSphere RAG Corpus Ingestion")
    print("=" * 60)
    print(f"PDF Directory:       {pdf_dir}")
    print(f"ChromaDB Directory:  {chroma_dir}")
    print(f"BM25 Output Path:    {bm25_out}")
    print(f"Chunk Size:          {CHUNK_SIZE}")
    print(f"Chunk Overlap:       {CHUNK_OVERLAP}")
    print("=" * 60)
    if not pdf_dir.exists():
        print(f"Error: PDF directory not found at {pdf_dir}", file=sys.stderr)
        sys.exit(1)
    try:
        manifest = load_manifest(manifest_path)
        extracted = list(_extract_sources(pdf_dir, manifest))
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        sys.exit(1)
    if not extracted:
        print(f"No PDF documents found to ingest in {pdf_dir}", file=sys.stderr)
        sys.exit(1)
    splitter = RecursiveCharacterTextSplitter(chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP)
    split_by_source = []
    for record in manifest:
        docs = [doc for source, doc in extracted if source["file"] == record["file"]]
        split_by_source.extend((record, chunk) for chunk in splitter.split_documents(docs))
    doc_ids, splits = assign_chunk_ids(split_by_source, manifest=manifest)
    doc_texts = [doc.page_content for doc in splits]
    doc_metas = [doc.metadata for doc in splits]
    total_chunks = len(splits)
    print(f"[Chunking] Successfully generated {total_chunks} chunks.")
    chroma_dir.mkdir(parents=True, exist_ok=True)
    client = chromadb.PersistentClient(path=str(chroma_dir))
    try:
        client.delete_collection(name=COLLECTION_NAME)
    except Exception:
        pass
    collection = client.get_or_create_collection(name=COLLECTION_NAME)
    for i in range(0, total_chunks, 250):
        collection.add(ids=doc_ids[i:i + 250], documents=doc_texts[i:i + 250], metadatas=doc_metas[i:i + 250])
    print(f"[ChromaDB] Finished persisting {collection.count()} chunks.")
    bm25_index = BM25Okapi([tokenize(text) for text in doc_texts])
    bm25_out.parent.mkdir(parents=True, exist_ok=True)
    with open(bm25_out, "wb") as output_file:
        pickle.dump({"bm25": bm25_index, "doc_ids": doc_ids, "doc_texts": doc_texts}, output_file)
    print(f"[BM25] Pickled successfully ({len(doc_ids)} documents serialized).")
    print("Ingestion completed successfully.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Ingest PDFs into AgroSphere ChromaDB and BM25 index.")
    parser.add_argument("--pdf-dir", type=Path, default=DEFAULT_PDF_DIR, help=f"Directory containing PDF files (default: {DEFAULT_PDF_DIR})")
    parser.add_argument("--chroma-dir", type=Path, default=DEFAULT_CHROMA_DIR, help=f"ChromaDB persistent directory (default: {DEFAULT_CHROMA_DIR})")
    parser.add_argument("--out", "--bm25-out", dest="bm25_out", type=Path, default=DEFAULT_BM25_PATH, help=f"Path to write pickled BM25 index (default: {DEFAULT_BM25_PATH})")
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST, help=f"Source manifest (default: {DEFAULT_MANIFEST})")
    parser.add_argument("--verify", action="store_true", help="Verify source hashes and legacy TNAU IDs without writing indexes")
    args = parser.parse_args()
    if args.verify:
        if not verify_corpus(args.pdf_dir, args.manifest):
            sys.exit(1)
        return
    ingest_pdfs(pdf_dir=args.pdf_dir, chroma_dir=args.chroma_dir, bm25_out=args.bm25_out, manifest_path=args.manifest)


if __name__ == "__main__":
    main()
