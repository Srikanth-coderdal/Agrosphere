"""
eval_retrieval.py — Offline retrieval evaluation harness for AgroSphere.

Evaluates four retrieval modes on a provided JSON/JSONL question set or passed-in
records without making any Gemini API or external network calls:
  1. dense
  2. bm25
  3. hybrid (RRF over dense + bm25)
  4. hybrid+rerank (cross-encoder rescoring of the hybrid candidate pool)

Reports Hit@1, Hit@3, Hit@5, and MRR per mode (across in-corpus queries), plus
raw reranker score min, median, and max separated for in-corpus vs. out-of-corpus
queries.
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Optional, Sequence

from rank_bm25 import BM25Okapi

REPO_ROOT = Path(__file__).resolve().parent
BACKEND_DIR = REPO_ROOT / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from services.extension_db import (  # noqa: E402
    _get_bm25_index,
    _get_reranker,
    _reciprocal_rank_fusion,
    _tokenize,
    get_chroma_collection,
)

MODES: tuple[str, ...] = ("dense", "bm25", "hybrid", "hybrid+rerank")

DenseRetriever = Callable[[str, int], list[str]]
Bm25Retriever = Callable[[str, int], list[str]]
DocLookup = Callable[[Sequence[str]], dict[str, str]]
RerankScorer = Callable[[str, Sequence[str], Sequence[str]], Sequence[float]]


def load_eval_queries(dataset_path: str | Path) -> list[dict[str, Any]]:
    """Load evaluation query records from a .json or .jsonl file."""
    path = Path(dataset_path)
    if not path.is_file():
        raise FileNotFoundError(f"Evaluation dataset not found: {path}")

    raw_text = path.read_text(encoding="utf-8-sig").strip()
    if not raw_text:
        return []

    if path.suffix.lower() == ".jsonl":
        records = [json.loads(line) for line in raw_text.splitlines() if line.strip()]
    else:
        parsed = json.loads(raw_text)
        if isinstance(parsed, dict) and "queries" in parsed:
            records = parsed["queries"]
        elif isinstance(parsed, list):
            records = parsed
        else:
            raise ValueError(
                f"Expected a JSON list or {{\"queries\": [...]}} object in {path}"
            )

    return [dict(item) for item in records]


def load_corpus_file(corpus_path: str | Path) -> dict[str, str]:
    """Load a local JSON/JSONL corpus mapping doc_id -> text."""
    path = Path(corpus_path)
    if not path.is_file():
        raise FileNotFoundError(f"Corpus file not found: {path}")

    raw_text = path.read_text(encoding="utf-8-sig").strip()
    if not raw_text:
        return {}

    if path.suffix.lower() == ".jsonl":
        items = [json.loads(line) for line in raw_text.splitlines() if line.strip()]
    else:
        parsed = json.loads(raw_text)
        if isinstance(parsed, Mapping):
            return {str(k): str(v) for k, v in parsed.items()}
        if isinstance(parsed, list):
            items = parsed
        else:
            raise ValueError(f"Unsupported corpus structure in {path}")

    corpus: dict[str, str] = {}
    for idx, item in enumerate(items):
        doc_id = str(item.get("doc_id") or item.get("id") or f"doc_{idx}")
        text = str(item.get("text") or item.get("document") or item.get("content") or "")
        corpus[doc_id] = text
    return corpus


def build_bm25_retriever_from_corpus(corpus: Mapping[str, str]) -> Bm25Retriever:
    """Build an in-memory BM25 retriever using extension_db._tokenize."""
    doc_ids = list(corpus.keys())
    doc_texts = [corpus[doc_id] for doc_id in doc_ids]
    tokenized_corpus = [_tokenize(text) for text in doc_texts]
    bm25_index = BM25Okapi(tokenized_corpus) if tokenized_corpus else None

    def _retrieve(query_text: str, top_k: int) -> list[str]:
        if bm25_index is None or not doc_ids or top_k <= 0:
            return []
        scores = bm25_index.get_scores(_tokenize(query_text))
        ranked = sorted(zip(doc_ids, scores), key=lambda pair: pair[1], reverse=True)
        return [doc_id for doc_id, _score in ranked[:top_k]]

    return _retrieve


def _default_dense_retriever(query_text: str, top_k: int) -> list[str]:
    collection = get_chroma_collection()
    count = collection.count()
    if count == 0 or top_k <= 0:
        return []
    results = collection.query(query_texts=[query_text], n_results=min(top_k, count))
    ids = results.get("ids") or []
    return list(ids[0]) if ids else []


def _default_bm25_retriever(query_text: str, top_k: int) -> list[str]:
    bm25_index, bm25_ids = _get_bm25_index()
    if bm25_index is None or not bm25_ids or top_k <= 0:
        return []
    scores = bm25_index.get_scores(_tokenize(query_text))
    ranked = sorted(zip(bm25_ids, scores), key=lambda pair: pair[1], reverse=True)
    return [doc_id for doc_id, _score in ranked[:top_k]]


def _default_doc_lookup(doc_ids: Sequence[str]) -> dict[str, str]:
    if not doc_ids:
        return {}
    collection = get_chroma_collection()
    fetched = collection.get(ids=list(doc_ids))
    return dict(zip(fetched.get("ids") or [], fetched.get("documents") or []))


def _default_rerank_scorer(
    query_text: str, doc_ids: Sequence[str], doc_texts: Sequence[str]
) -> list[float]:
    if not doc_ids:
        return []
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    reranker = _get_reranker()
    pairs = [[query_text, text] for text in doc_texts]
    raw_scores = reranker.predict(pairs)
    return [float(score) for score in raw_scores]


def _extract_query_text(record: Mapping[str, Any]) -> str:
    query = record.get("question") if record.get("question") is not None else record.get("query")
    if not query or not str(query).strip():
        raise ValueError(f"Query record missing 'question'/'query' text: {record}")
    return str(query).strip()


def _extract_relevant_doc_ids(
    record: Mapping[str, Any],
    corpus: Optional[Mapping[str, str]] = None,
) -> set[str]:
    for key in ("relevant_doc_ids", "expected_doc_ids", "doc_ids"):
        val = record.get(key)
        if val is not None:
            return {str(item) for item in val}

    for key in ("relevant_doc_id", "expected_doc_id", "doc_id"):
        val = record.get(key)
        if val is not None:
            return {str(val)}

    ref_contexts = record.get("reference_contexts")
    if ref_contexts and corpus:
        matched: set[str] = set()
        needles = [str(snippet).strip().lower() for snippet in ref_contexts if str(snippet).strip()]
        for doc_id, text in corpus.items():
            haystack = text.lower()
            if any(needle in haystack or haystack in needle for needle in needles):
                matched.add(doc_id)
        return matched

    return set()


def _is_in_corpus_query(record: Mapping[str, Any], relevant_ids: set[str]) -> bool:
    if "in_corpus" in record:
        return bool(record["in_corpus"])
    if "is_in_corpus" in record:
        return bool(record["is_in_corpus"])
    category = str(record.get("category") or "").strip().lower()
    if category in {"out_of_corpus", "out-of-corpus", "ooc"}:
        return False
    if category in {"in_corpus", "in-corpus", "ic"}:
        return True
    return bool(relevant_ids or record.get("reference_contexts"))


def _compute_query_metrics(retrieved_ids: Sequence[str], relevant_ids: set[str]) -> dict[str, float]:
    if not relevant_ids:
        return {"Hit@1": 0.0, "Hit@3": 0.0, "Hit@5": 0.0, "MRR": 0.0}

    hit_1 = 1.0 if any(doc_id in relevant_ids for doc_id in retrieved_ids[:1]) else 0.0
    hit_3 = 1.0 if any(doc_id in relevant_ids for doc_id in retrieved_ids[:3]) else 0.0
    hit_5 = 1.0 if any(doc_id in relevant_ids for doc_id in retrieved_ids[:5]) else 0.0

    mrr = 0.0
    for rank, doc_id in enumerate(retrieved_ids, start=1):
        if doc_id in relevant_ids:
            mrr = 1.0 / rank
            break

    return {"Hit@1": hit_1, "Hit@3": hit_3, "Hit@5": hit_5, "MRR": mrr}


def _summarize_raw_scores(scores: Sequence[float]) -> dict[str, Any]:
    if not scores:
        return {"count": 0, "min": None, "median": None, "max": None, "scores": []}
    ordered = [float(s) for s in scores]
    return {
        "count": len(ordered),
        "min": min(ordered),
        "median": statistics.median(ordered),
        "max": max(ordered),
        "scores": ordered,
    }


def evaluate_retrieval(
    queries: Iterable[Mapping[str, Any]],
    *,
    corpus: Optional[Mapping[str, str]] = None,
    dense_retriever: Optional[DenseRetriever] = None,
    bm25_retriever: Optional[Bm25Retriever] = None,
    doc_lookup: Optional[DocLookup] = None,
    rerank_scorer: Optional[RerankScorer] = None,
    pool_size: int = 15,
    rerank_pool: int = 10,
    top_k: int = 5,
) -> dict[str, Any]:
    """
    Evaluate dense, bm25, hybrid, and hybrid+rerank retrieval over `queries`.

    Uses zero Gemini API calls and zero external network calls. When `corpus` or
    custom retriever/reranker callables are provided, runs strictly against those
    local/in-memory components without touching ChromaDB on disk.
    """
    query_list = [dict(q) for q in queries]
    if not query_list:
        raise ValueError("Evaluation query set is empty.")
    if top_k < 5:
        raise ValueError("top_k must be >= 5 to compute Hit@1, Hit@3, and Hit@5.")

    dense_fn = dense_retriever or _default_dense_retriever
    if bm25_retriever is not None:
        bm25_fn = bm25_retriever
    elif corpus is not None:
        bm25_fn = build_bm25_retriever_from_corpus(corpus)
    else:
        bm25_fn = _default_bm25_retriever

    if doc_lookup is not None:
        lookup_fn = doc_lookup
    elif corpus is not None:
        lookup_fn = lambda ids: {doc_id: corpus[doc_id] for doc_id in ids if doc_id in corpus}
    else:
        lookup_fn = _default_doc_lookup

    rerank_fn = rerank_scorer or _default_rerank_scorer

    per_mode_totals: dict[str, dict[str, float]] = {
        mode: {"Hit@1": 0.0, "Hit@3": 0.0, "Hit@5": 0.0, "MRR": 0.0}
        for mode in MODES
    }
    in_corpus_raw_scores: list[float] = []
    out_of_corpus_raw_scores: list[float] = []
    num_in_corpus = 0
    num_out_of_corpus = 0

    for record in query_list:
        query_text = _extract_query_text(record)
        relevant_ids = _extract_relevant_doc_ids(record, corpus=corpus)
        in_corpus = _is_in_corpus_query(record, relevant_ids)

        dense_pool = list(dense_fn(query_text, pool_size))
        bm25_pool = list(bm25_fn(query_text, pool_size))
        hybrid_pool = _reciprocal_rank_fusion([dense_pool, bm25_pool])[:rerank_pool]

        id_to_text = lookup_fn(hybrid_pool) if hybrid_pool else {}
        ordered_ids = [doc_id for doc_id in hybrid_pool if doc_id in id_to_text]
        ordered_texts = [id_to_text[doc_id] for doc_id in ordered_ids]

        if ordered_ids:
            raw_scores = [float(s) for s in rerank_fn(query_text, ordered_ids, ordered_texts)]
            if len(raw_scores) != len(ordered_ids):
                raise ValueError(
                    f"rerank_scorer returned {len(raw_scores)} scores for {len(ordered_ids)} candidates."
                )
            reranked_pairs = sorted(
                zip(ordered_ids, raw_scores), key=lambda pair: pair[1], reverse=True
            )
            reranked_ids = [doc_id for doc_id, _score in reranked_pairs[:top_k]]
            top_raw_score = reranked_pairs[0][1]
            if in_corpus:
                in_corpus_raw_scores.append(top_raw_score)
            else:
                out_of_corpus_raw_scores.append(top_raw_score)
        else:
            reranked_ids = []

        if in_corpus:
            num_in_corpus += 1
            mode_rankings = {
                "dense": dense_pool[:top_k],
                "bm25": bm25_pool[:top_k],
                "hybrid": hybrid_pool[:top_k],
                "hybrid+rerank": reranked_ids,
            }
            for mode, ranked_ids in mode_rankings.items():
                metrics = _compute_query_metrics(ranked_ids, relevant_ids)
                for metric_name, value in metrics.items():
                    per_mode_totals[mode][metric_name] += value
        else:
            num_out_of_corpus += 1

    averaged_modes: dict[str, dict[str, float]] = {}
    for mode in MODES:
        if num_in_corpus > 0:
            averaged_modes[mode] = {
                metric: per_mode_totals[mode][metric] / num_in_corpus
                for metric in ("Hit@1", "Hit@3", "Hit@5", "MRR")
            }
        else:
            averaged_modes[mode] = {"Hit@1": 0.0, "Hit@3": 0.0, "Hit@5": 0.0, "MRR": 0.0}

    return {
        "num_queries": len(query_list),
        "num_in_corpus": num_in_corpus,
        "num_out_of_corpus": num_out_of_corpus,
        "modes": averaged_modes,
        "reranker_raw_scores": {
            "in_corpus": _summarize_raw_scores(in_corpus_raw_scores),
            "out_of_corpus": _summarize_raw_scores(out_of_corpus_raw_scores),
        },
    }


def format_report(summary: Mapping[str, Any]) -> str:
    """Format retrieval evaluation metrics and raw reranker score splits as a readable report."""
    lines = [
        "=" * 68,
        f"{'AGROSPHERE OFFLINE RETRIEVAL EVALUATION':^68}",
        "=" * 68,
        (
            f"Queries: {summary['num_queries']} "
            f"(in-corpus: {summary['num_in_corpus']}, out-of-corpus: {summary['num_out_of_corpus']})"
        ),
        "-" * 68,
        f"{'Mode':<16} | {'Hit@1':>8} | {'Hit@3':>8} | {'Hit@5':>8} | {'MRR':>8}",
        "-" * 68,
    ]
    for mode in MODES:
        m = summary["modes"][mode]
        lines.append(
            f"{mode:<16} | {m['Hit@1']:>8.4f} | {m['Hit@3']:>8.4f} | {m['Hit@5']:>8.4f} | {m['MRR']:>8.4f}"
        )

    lines.extend([
        "-" * 68,
        "Raw Reranker Score Distribution (top candidate per query, pre-sigmoid):",
        f"{'Split':<16} | {'Count':>6} | {'Min':>10} | {'Median':>10} | {'Max':>10}",
        "-" * 68,
    ])
    for split_key, label in (("in_corpus", "in-corpus"), ("out_of_corpus", "out-of-corpus")):
        stats = summary["reranker_raw_scores"][split_key]
        fmt = lambda v: "N/A" if v is None else f"{v:.4f}"
        lines.append(
            f"{label:<16} | {stats['count']:>6} | {fmt(stats['min']):>10} | {fmt(stats['median']):>10} | {fmt(stats['max']):>10}"
        )
    lines.append("=" * 68)
    return "\n".join(lines)


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Evaluate dense, bm25, hybrid, and hybrid+rerank retrieval offline."
    )
    parser.add_argument(
        "--dataset",
        required=True,
        help="Path to JSON or JSONL evaluation queries file.",
    )
    parser.add_argument(
        "--corpus",
        default=None,
        help="Optional path to JSON/JSONL corpus file (defaults to local Chroma + BM25 index).",
    )
    parser.add_argument("--pool-size", type=int, default=15, help="Candidate pool size per retriever.")
    parser.add_argument("--rerank-pool", type=int, default=10, help="Hybrid RRF pool sent to reranker.")
    parser.add_argument("--top-k", type=int, default=5, help="Top-k cutoff (>= 5).")
    parser.add_argument("--json", action="store_true", help="Print JSON summary after the table.")

    args = parser.parse_args(argv)
    queries = load_eval_queries(args.dataset)
    corpus = load_corpus_file(args.corpus) if args.corpus else None

    summary = evaluate_retrieval(
        queries,
        corpus=corpus,
        pool_size=args.pool_size,
        rerank_pool=args.rerank_pool,
        top_k=args.top_k,
    )
    print(format_report(summary))
    if args.json:
        print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
