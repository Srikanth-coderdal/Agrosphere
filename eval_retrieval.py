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
import math
import os
import pickle
import statistics
import sys
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Optional, Sequence

import chromadb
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
METRICS: tuple[str, ...] = ("Hit@1", "Hit@3", "Hit@5", "MRR")
COLLECTION_NAME = "agricultural_extension"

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


def _extract_doc_id_map(collection: Any) -> dict[str, set[str]]:
    """Build baseline_doc_id -> {candidate_doc_id, ...} mapping if metadata contains baseline_doc_ids."""
    mapping: dict[str, set[str]] = {}
    fetched = collection.get(include=["metadatas"])
    ids = fetched.get("ids") or []
    metadatas = fetched.get("metadatas") or []
    for cand_id, meta in zip(ids, metadatas):
        if not isinstance(meta, Mapping):
            continue
        raw = meta.get("baseline_doc_ids")
        if not raw:
            continue
        if isinstance(raw, str):
            try:
                parsed = json.loads(raw)
                base_ids = parsed if isinstance(parsed, list) else [raw]
            except json.JSONDecodeError:
                base_ids = [part.strip() for part in raw.split(",") if part.strip()]
        elif isinstance(raw, (list, tuple, set)):
            base_ids = [str(item) for item in raw]
        else:
            continue
        for base_id in base_ids:
            mapping.setdefault(str(base_id), set()).add(str(cand_id))
    return mapping


def build_chroma_components(
    index_dir: str | Path,
    collection_name: str = COLLECTION_NAME,
) -> tuple[DenseRetriever, Bm25Retriever, DocLookup, dict[str, set[str]]]:
    """Open a ChromaDB directory and return dense, fallback-BM25, doc_lookup, and optional ID map."""
    index_path = Path(index_dir)
    if not index_path.exists():
        raise FileNotFoundError(f"ChromaDB index directory not found: {index_path}")

    client = chromadb.PersistentClient(path=str(index_path))
    collection = client.get_collection(name=collection_name)

    def _dense(query_text: str, top_k: int) -> list[str]:
        count = collection.count()
        if count == 0 or top_k <= 0:
            return []
        results = collection.query(query_texts=[query_text], n_results=min(top_k, count))
        ids = results.get("ids") or []
        return list(ids[0]) if ids else []

    def _lookup(doc_ids: Sequence[str]) -> dict[str, str]:
        if not doc_ids:
            return {}
        fetched = collection.get(ids=list(doc_ids))
        return dict(zip(fetched.get("ids") or [], fetched.get("documents") or []))

    all_docs = collection.get(include=["documents"])
    doc_corpus = dict(zip(all_docs.get("ids") or [], all_docs.get("documents") or []))
    fallback_bm25 = build_bm25_retriever_from_corpus(doc_corpus)
    doc_id_map = _extract_doc_id_map(collection)
    return _dense, fallback_bm25, _lookup, doc_id_map


def build_bm25_retriever_from_pickle(bm25_path: str | Path) -> Bm25Retriever:
    """Load a serialized BM25Okapi pickle from disk and return a retriever callable."""
    path = Path(bm25_path)
    if not path.is_file():
        raise FileNotFoundError(f"BM25 pickle not found: {path}")

    with open(path, "rb") as f:
        data = pickle.load(f)

    bm25_index = data.get("bm25")
    bm25_ids: list[str] = list(data.get("doc_ids") or [])

    def _retrieve(query_text: str, top_k: int) -> list[str]:
        if bm25_index is None or not bm25_ids or top_k <= 0:
            return []
        scores = bm25_index.get_scores(_tokenize(query_text))
        ranked = sorted(zip(bm25_ids, scores), key=lambda pair: pair[1], reverse=True)
        return [doc_id for doc_id, _score in ranked[:top_k]]

    return _retrieve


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


def _extract_language(record: Mapping[str, Any]) -> str:
    lang = record.get("language")
    if lang is None or not str(lang).strip():
        return "unknown"
    return str(lang).strip().lower()


def _is_hard_negative(record: Mapping[str, Any], in_corpus: bool) -> bool:
    return (not in_corpus) and bool(record.get("hard_negative"))


def _ordered_languages(langs: Iterable[str]) -> list[str]:
    priority = {"en": 0, "ta": 1}
    return sorted(set(langs), key=lambda lang: (priority.get(lang, 2), lang))


def _resolve_relevant_ids(
    relevant_ids: set[str],
    doc_id_map: Optional[Mapping[str, Iterable[str]]],
) -> set[str]:
    if not doc_id_map or not relevant_ids:
        return relevant_ids
    resolved: set[str] = set()
    for doc_id in relevant_ids:
        mapped = doc_id_map.get(doc_id)
        if mapped:
            resolved.update(str(item) for item in mapped)
        else:
            resolved.add(doc_id)
    return resolved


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
    doc_id_map: Optional[Mapping[str, Iterable[str]]] = None,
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
        mode: {metric: 0.0 for metric in METRICS} for mode in MODES
    }
    per_lang_mode_totals: dict[str, dict[str, dict[str, float]]] = {}
    per_lang_counts: dict[str, dict[str, int]] = {}

    in_corpus_raw_scores: list[float] = []
    out_of_corpus_raw_scores: list[float] = []
    hard_negative_raw_scores: list[float] = []
    num_in_corpus = 0
    num_out_of_corpus = 0
    num_hard_negatives = 0

    for record in query_list:
        query_text = _extract_query_text(record)
        language = _extract_language(record)
        relevant_ids = _resolve_relevant_ids(
            _extract_relevant_doc_ids(record, corpus=corpus),
            doc_id_map,
        )
        in_corpus = _is_in_corpus_query(record, relevant_ids)
        hard_negative = _is_hard_negative(record, in_corpus)

        if language not in per_lang_counts:
            per_lang_counts[language] = {"num_queries": 0, "num_in_corpus": 0, "num_out_of_corpus": 0}
            per_lang_mode_totals[language] = {
                mode: {metric: 0.0 for metric in METRICS} for mode in MODES
            }
        per_lang_counts[language]["num_queries"] += 1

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
                if hard_negative:
                    hard_negative_raw_scores.append(top_raw_score)
        else:
            reranked_ids = []

        if in_corpus:
            num_in_corpus += 1
            per_lang_counts[language]["num_in_corpus"] += 1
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
                    per_lang_mode_totals[language][mode][metric_name] += value
        else:
            num_out_of_corpus += 1
            per_lang_counts[language]["num_out_of_corpus"] += 1
            if hard_negative:
                num_hard_negatives += 1

    averaged_modes: dict[str, dict[str, float]] = {}
    for mode in MODES:
        if num_in_corpus > 0:
            averaged_modes[mode] = {
                metric: per_mode_totals[mode][metric] / num_in_corpus
                for metric in METRICS
            }
        else:
            averaged_modes[mode] = {metric: 0.0 for metric in METRICS}

    by_language: dict[str, dict[str, Any]] = {}
    for language in _ordered_languages(per_lang_counts.keys()):
        counts = per_lang_counts[language]
        lang_ic = counts["num_in_corpus"]
        lang_modes: dict[str, dict[str, float]] = {}
        for mode in MODES:
            if lang_ic > 0:
                lang_modes[mode] = {
                    metric: per_lang_mode_totals[language][mode][metric] / lang_ic
                    for metric in METRICS
                }
            else:
                lang_modes[mode] = {metric: 0.0 for metric in METRICS}
        by_language[language] = {
            "num_queries": counts["num_queries"],
            "num_in_corpus": lang_ic,
            "num_out_of_corpus": counts["num_out_of_corpus"],
            "modes": lang_modes,
        }

    return {
        "num_queries": len(query_list),
        "num_in_corpus": num_in_corpus,
        "num_out_of_corpus": num_out_of_corpus,
        "num_hard_negatives": num_hard_negatives,
        "modes": averaged_modes,
        "by_language": by_language,
        "reranker_raw_scores": {
            "in_corpus": _summarize_raw_scores(in_corpus_raw_scores),
            "out_of_corpus": _summarize_raw_scores(out_of_corpus_raw_scores),
            "hard_negative": _summarize_raw_scores(hard_negative_raw_scores),
        },
    }


def _safe_sigmoid(x: float) -> float:
    """Overflow-safe logistic sigmoid mapping raw logits into [0.0, 1.0]."""
    val = float(x)
    if val >= 0.0:
        return 1.0 / (1.0 + math.exp(-val))
    exp_val = math.exp(val)
    return exp_val / (1.0 + exp_val)


def analyze_reranker_thresholds(
    in_corpus_scores: Sequence[float],
    out_of_corpus_scores: Sequence[float],
    candidate_thresholds: Optional[Sequence[float]] = None,
    use_sigmoid: bool = False,
) -> dict[str, Any]:
    """
    Simulate candidate refusal threshold trade-offs on reranker scores.

    Decision rule at threshold `t`:
      - score >= t -> accepted (passed)
      - score <  t -> refused

    Refusal metrics treat out-of-corpus queries as the positive "should refuse" class:
      - out_of_corpus_accepted_count: out-of-corpus queries with score >= t (false accepts)
      - false_accept_rate: out_of_corpus_accepted_count / len(out_of_corpus_scores)
      - out_of_corpus_refused_count: out-of-corpus queries with score < t (true refusals)
      - in_corpus_passed_count: in-corpus queries with score >= t
      - in_corpus_below_threshold_count: in-corpus queries with score < t (false refusals)
      - refusal_precision: TP / (TP + FP), where TP = out_of_corpus_refused_count and
        FP = in_corpus_below_threshold_count (0.0 when zero queries are refused)
      - refusal_recall: TP / len(out_of_corpus_scores) (= 1.0 - false_accept_rate)
    """
    transform = _safe_sigmoid if use_sigmoid else float
    ic_scores = [transform(s) for s in in_corpus_scores]
    ooc_scores = [transform(s) for s in out_of_corpus_scores]

    if candidate_thresholds is None or len(candidate_thresholds) == 0:
        thresholds = (
            [0.05, 0.15, 0.25, 0.35, 0.50, 0.65, 0.75]
            if use_sigmoid
            else [-6.0, -4.0, -3.5, -3.0, -2.0, -1.0, 0.0, 1.0]
        )
    else:
        thresholds = [float(t) for t in candidate_thresholds]

    n_ic = len(ic_scores)
    n_ooc = len(ooc_scores)
    rows: list[dict[str, Any]] = []

    for threshold in thresholds:
        ooc_accepted = sum(1 for s in ooc_scores if s >= threshold)
        ooc_refused = n_ooc - ooc_accepted
        ic_passed = sum(1 for s in ic_scores if s >= threshold)
        ic_below = n_ic - ic_passed

        false_accept_rate = (ooc_accepted / n_ooc) if n_ooc > 0 else 0.0
        total_refused = ooc_refused + ic_below
        refusal_precision = (ooc_refused / total_refused) if total_refused > 0 else 0.0
        refusal_recall = (ooc_refused / n_ooc) if n_ooc > 0 else 0.0
        ic_pass_rate = (ic_passed / n_ic) if n_ic > 0 else 0.0

        rows.append({
            "threshold": threshold,
            "out_of_corpus_accepted_count": ooc_accepted,
            "false_accept_rate": false_accept_rate,
            "out_of_corpus_refused_count": ooc_refused,
            "refusal_precision": refusal_precision,
            "refusal_recall": refusal_recall,
            "in_corpus_passed_count": ic_passed,
            "in_corpus_below_threshold_count": ic_below,
            "in_corpus_pass_rate": ic_pass_rate,
        })

    return {
        "use_sigmoid": bool(use_sigmoid),
        "score_scale": "sigmoid" if use_sigmoid else "raw_logit",
        "num_in_corpus": n_ic,
        "num_out_of_corpus": n_ooc,
        "in_corpus_summary": _summarize_raw_scores(ic_scores),
        "out_of_corpus_summary": _summarize_raw_scores(ooc_scores),
        "thresholds": rows,
    }


def format_threshold_report(analysis: Mapping[str, Any]) -> str:
    """Format threshold calibration trade-offs as a readable table."""
    scale_label = "Sigmoid [0, 1]" if analysis.get("use_sigmoid") else "Raw Logit"
    lines = [
        f"Threshold Trade-off Simulation ({scale_label}):",
        "-" * 88,
        (
            f"{'Thresh':>8} | {'OOC Acc':>7} | {'FAR':>7} | {'OOC Ref':>7} | "
            f"{'Ref Prec':>8} | {'Ref Rec':>8} | {'IC Pass':>7} | {'IC Below':>8}"
        ),
        "-" * 88,
    ]
    for row in analysis["thresholds"]:
        lines.append(
            f"{row['threshold']:>8.4f} | "
            f"{row['out_of_corpus_accepted_count']:>7d} | "
            f"{row['false_accept_rate']:>7.4f} | "
            f"{row['out_of_corpus_refused_count']:>7d} | "
            f"{row['refusal_precision']:>8.4f} | "
            f"{row['refusal_recall']:>8.4f} | "
            f"{row['in_corpus_passed_count']:>7d} | "
            f"{row['in_corpus_below_threshold_count']:>8d}"
        )
    lines.append("=" * 88)
    return "\n".join(lines)


def format_report(summary: Mapping[str, Any]) -> str:
    """Format retrieval evaluation metrics (overall and per-language) and raw reranker score splits."""
    by_language: Mapping[str, Any] = summary.get("by_language") or {}
    display_langs = [
        lang
        for lang in _ordered_languages(by_language.keys())
        if not (len(by_language) == 1 and lang == "unknown")
    ]

    group_headers = [f"Overall (n={summary['num_in_corpus']})"]
    for lang in display_langs:
        lang_ic = by_language[lang]["num_in_corpus"]
        group_headers.append(f"{lang} (n={lang_ic})")

    col_width = 27
    total_width = max(68, 16 + len(group_headers) * (3 + col_width))
    sep_eq = "=" * total_width
    sep_dash = "-" * total_width

    hard_neg_count = summary.get("num_hard_negatives", 0)
    query_line = (
        f"Queries: {summary['num_queries']} "
        f"(in-corpus: {summary['num_in_corpus']}, out-of-corpus: {summary['num_out_of_corpus']}"
        + (f", hard-negatives: {hard_neg_count}" if hard_neg_count else "")
        + ")"
    )

    header_top = f"{'Mode':<16}" + "".join(f" | {hdr:<{col_width}}" for hdr in group_headers)
    sub_hdr = " Hit@1  Hit@3  Hit@5    MRR"
    header_sub = f"{'':<16}" + "".join(f" | {sub_hdr:<{col_width}}" for _ in group_headers)

    lines = [
        sep_eq,
        f"{'AGROSPHERE OFFLINE RETRIEVAL EVALUATION':^{total_width}}",
        sep_eq,
        query_line,
        sep_dash,
        header_top,
        header_sub,
        sep_dash,
    ]
    for mode in MODES:
        overall_m = summary["modes"][mode]
        parts = [
            f" {overall_m['Hit@1']:.3f}  {overall_m['Hit@3']:.3f}  {overall_m['Hit@5']:.3f}  {overall_m['MRR']:.3f}"
        ]
        for lang in display_langs:
            lm = by_language[lang]["modes"][mode]
            parts.append(
                f" {lm['Hit@1']:.3f}  {lm['Hit@3']:.3f}  {lm['Hit@5']:.3f}  {lm['MRR']:.3f}"
            )
        lines.append(f"{mode:<16}" + "".join(f" | {p:<{col_width}}" for p in parts))

    lines.extend([
        sep_dash,
        "Raw Reranker Score Distribution (top candidate per query, pre-sigmoid):",
        f"{'Split':<16} | {'Count':>6} | {'Min':>10} | {'Median':>10} | {'Max':>10}",
        sep_dash,
    ])
    for split_key, label in (
        ("in_corpus", "in-corpus"),
        ("out_of_corpus", "out-of-corpus"),
        ("hard_negative", "hard-negative"),
    ):
        stats = summary["reranker_raw_scores"].get(split_key) or _summarize_raw_scores([])
        fmt = lambda v: "N/A" if v is None else f"{v:.4f}"
        lines.append(
            f"{label:<16} | {stats['count']:>6} | {fmt(stats['min']):>10} | {fmt(stats['median']):>10} | {fmt(stats['max']):>10}"
        )
    lines.append(sep_eq)
    return "\n".join(lines)


def format_review_sheet(
    queries: Sequence[Mapping[str, Any]],
    doc_lookup: DocLookup,
    *,
    corpus: Optional[Mapping[str, str]] = None,
    doc_id_map: Optional[Mapping[str, Iterable[str]]] = None,
    preview_chars: int = 300,
) -> str:
    """Format a human-review sheet listing every question, expected chunk ID, and first 300 chars."""
    resolved_per_query: list[tuple[dict[str, Any], list[str]]] = []
    all_doc_ids: list[str] = []
    seen_ids: set[str] = set()

    for record in queries:
        item = dict(record)
        rel_ids = sorted(
            _resolve_relevant_ids(_extract_relevant_doc_ids(item, corpus=corpus), doc_id_map)
        )
        resolved_per_query.append((item, rel_ids))
        for doc_id in rel_ids:
            if doc_id not in seen_ids:
                seen_ids.add(doc_id)
                all_doc_ids.append(doc_id)

    id_to_text = doc_lookup(all_doc_ids) if all_doc_ids else {}

    lines = [
        "=" * 76,
        f"{'AGROSPHERE HUMAN LABEL REVIEW SHEET':^76}",
        "=" * 76,
    ]
    for idx, (item, rel_ids) in enumerate(resolved_per_query, start=1):
        qid = str(item.get("id") or f"q{idx:02d}")
        lang = _extract_language(item)
        in_corpus = _is_in_corpus_query(item, set(rel_ids))
        hard_neg = _is_hard_negative(item, in_corpus)
        question = _extract_query_text(item)

        flags = [f"lang={lang}", f"in_corpus={in_corpus}"]
        if hard_neg:
            flags.append("hard_negative=True")
        lines.append(f"[{qid}] ({', '.join(flags)}) {question}")

        if not rel_ids:
            lines.append("  Expected chunk: (none - out-of-corpus)")
        else:
            for doc_id in rel_ids:
                text = id_to_text.get(doc_id)
                lines.append(f"  Expected chunk: {doc_id}")
                if text is None:
                    lines.append("  Preview (300 chars): [NOT FOUND IN INDEX]")
                else:
                    lines.append(f"  Preview (300 chars): {text[:preview_chars]!r}")
        lines.append("-" * 76)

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
    parser.add_argument(
        "--index-dir",
        default=None,
        help="Optional ChromaDB directory for evaluating a candidate index (defaults to backend/.chroma).",
    )
    parser.add_argument(
        "--bm25-path",
        default=None,
        help="Optional BM25 pickle path for evaluating a candidate index (defaults to backend/data/bm25_index.pkl).",
    )
    parser.add_argument(
        "--review",
        action="store_true",
        help="Print every question with its expected chunk ID and first 300 characters for manual review.",
    )
    parser.add_argument("--pool-size", type=int, default=15, help="Candidate pool size per retriever.")
    parser.add_argument("--rerank-pool", type=int, default=10, help="Hybrid RRF pool sent to reranker.")
    parser.add_argument("--top-k", type=int, default=5, help="Top-k cutoff (>= 5).")
    parser.add_argument(
        "--thresholds",
        nargs="*",
        type=float,
        default=None,
        help="Optional candidate thresholds to simulate refusal trade-offs (uses defaults if no values given).",
    )
    parser.add_argument(
        "--sigmoid",
        action="store_true",
        help="Apply logistic sigmoid to raw reranker scores before threshold simulation.",
    )
    parser.add_argument("--json", action="store_true", help="Print JSON summary after the table.")

    args = parser.parse_args(argv)
    queries = load_eval_queries(args.dataset)
    corpus = load_corpus_file(args.corpus) if args.corpus else None

    dense_retriever: Optional[DenseRetriever] = None
    bm25_retriever: Optional[Bm25Retriever] = None
    doc_lookup: Optional[DocLookup] = None
    doc_id_map: Optional[dict[str, set[str]]] = None

    if args.index_dir is not None:
        dense_retriever, fallback_bm25, doc_lookup, mapped = build_chroma_components(args.index_dir)
        bm25_retriever = fallback_bm25
        if mapped:
            doc_id_map = mapped
    if args.bm25_path is not None:
        bm25_retriever = build_bm25_retriever_from_pickle(args.bm25_path)

    if args.review:
        review_lookup = doc_lookup or (
            (lambda ids: {doc_id: corpus[doc_id] for doc_id in ids if doc_id in corpus})
            if corpus is not None
            else _default_doc_lookup
        )
        print(format_review_sheet(queries, review_lookup, corpus=corpus, doc_id_map=doc_id_map))
        return 0

    summary = evaluate_retrieval(
        queries,
        corpus=corpus,
        dense_retriever=dense_retriever,
        bm25_retriever=bm25_retriever,
        doc_lookup=doc_lookup,
        doc_id_map=doc_id_map,
        pool_size=args.pool_size,
        rerank_pool=args.rerank_pool,
        top_k=args.top_k,
    )
    print(format_report(summary))

    if args.thresholds is not None:
        analysis = analyze_reranker_thresholds(
            summary["reranker_raw_scores"]["in_corpus"]["scores"],
            summary["reranker_raw_scores"]["out_of_corpus"]["scores"],
            candidate_thresholds=args.thresholds if len(args.thresholds) > 0 else None,
            use_sigmoid=args.sigmoid,
        )
        print(format_threshold_report(analysis))
        summary["threshold_analysis"] = analysis

    if args.json:
        print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
