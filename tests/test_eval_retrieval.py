"""Unit tests for eval_retrieval.py using a synthetic corpus and deterministic offline mocks."""
import json
import socket
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import eval_retrieval  # noqa: E402
from services.rag_guardrail import REFUSAL_THRESHOLD  # noqa: E402


SYNTHETIC_CORPUS = {
    "d1": "alpha crimson leaf spot protocol",
    "d2": "beta golden rust remedy",
    "d3": "gamma silver stem rot guide",
    "d4": "delta emerald root knot note",
    "d5": "epsilon violet wilt summary",
    "d6": "zeta amber pod blight manual",
}


SYNTHETIC_QUERIES = [
    {
        "question": "alpha crimson leaf spot",
        "relevant_doc_ids": ["d1"],
        "in_corpus": True,
    },
    {
        "question": "beta golden rust",
        "relevant_doc_ids": ["d2"],
        "in_corpus": True,
    },
    {
        "question": "gamma silver stem",
        "relevant_doc_ids": ["d3"],
        "in_corpus": True,
    },
    {
        "question": "orbital satellite telemetry calibration",
        "relevant_doc_ids": [],
        "in_corpus": False,
    },
    {
        "question": "quantum compiler register allocation",
        "relevant_doc_ids": [],
        "in_corpus": False,
    },
]


def _block_network(monkeypatch: pytest.MonkeyPatch) -> None:
    """Fail immediately if any external network socket or HTTP/Gemini client is invoked."""
    def _no_network(*_args, **_kwargs):
        raise AssertionError("External network call attempted during offline retrieval eval!")

    monkeypatch.setattr(socket, "create_connection", _no_network)
    monkeypatch.setattr(socket.socket, "connect", _no_network)

    try:
        import urllib.request
        monkeypatch.setattr(urllib.request, "urlopen", _no_network)
    except ImportError:
        pass

    try:
        import httpx
        monkeypatch.setattr(httpx.Client, "request", _no_network)
        monkeypatch.setattr(httpx.AsyncClient, "request", _no_network)
    except ImportError:
        pass

    try:
        from google import genai
        monkeypatch.setattr(genai, "Client", _no_network)
    except ImportError:
        pass


def test_eval_retrieval_all_modes_metrics_and_reranker_splits(monkeypatch: pytest.MonkeyPatch):
    _block_network(monkeypatch)

    # Craft deterministic dense rankings so dense, bm25, hybrid, and hybrid+rerank differ predictably:
    # - q1 (d1): dense=[d4, d5, d1, d2, d3] (rank 3), bm25=rank 1 -> hybrid=rank 1, rerank=rank 1
    # - q2 (d2): dense=[d5, d6, d3, d4, d2] (rank 5), bm25=rank 1 -> hybrid=rank 1, rerank=rank 1
    # - q3 (d3): dense=[d4, d5, d6, d1, d3] (rank 5), bm25 (via corpus)=rank 1 -> wait:
    #   Let's also inject a deterministic bm25 retriever or check real bm25:
    #   With real BM25 on SYNTHETIC_CORPUS, q3 hits d3 at rank 1.
    #   To test hybrid vs hybrid+rerank divergence, use a custom dense + real/custom bm25 or test both!
    dense_rankings = {
        "alpha crimson leaf spot": ["d4", "d5", "d1", "d2", "d3"],
        "beta golden rust": ["d5", "d6", "d3", "d4", "d2"],
        "gamma silver stem": ["d4", "d5", "d6", "d1", "d3"],
        "orbital satellite telemetry calibration": ["d4", "d5", "d6", "d1", "d2"],
        "quantum compiler register allocation": ["d6", "d5", "d4", "d2", "d1"],
    }

    def fake_dense(query: str, k: int) -> list[str]:
        return dense_rankings[query][:k]

    # Raw (pre-sigmoid) reranker scores:
    # In-corpus top raw scores: q1 -> 4.2, q2 -> 2.8, q3 -> 1.6  (min=1.6, median=2.8, max=4.2)
    # Out-of-corpus top raw scores: ooc1 -> -3.5, ooc2 -> -1.5 (min=-3.5, median=-2.5, max=-1.5)
    def fake_rerank(query: str, doc_ids: list[str], doc_texts: list[str]) -> list[float]:
        if query == "alpha crimson leaf spot":
            return [4.2 if did == "d1" else -0.5 for did in doc_ids]
        if query == "beta golden rust":
            return [2.8 if did == "d2" else -0.8 for did in doc_ids]
        if query == "gamma silver stem":
            return [1.6 if did == "d3" else 0.4 for did in doc_ids]
        if query == "orbital satellite telemetry calibration":
            return [-3.5 - 0.1 * idx for idx in range(len(doc_ids))]
        return [-1.5 - 0.2 * idx for idx in range(len(doc_ids))]

    # First run with built-in BM25 over SYNTHETIC_CORPUS (verifies real BM25Okapi path)
    summary_real_bm25 = eval_retrieval.evaluate_retrieval(
        SYNTHETIC_QUERIES,
        corpus=SYNTHETIC_CORPUS,
        dense_retriever=fake_dense,
        rerank_scorer=fake_rerank,
        pool_size=5,
        rerank_pool=5,
        top_k=5,
    )

    assert summary_real_bm25["num_queries"] == 5
    assert summary_real_bm25["num_in_corpus"] == 3
    assert summary_real_bm25["num_out_of_corpus"] == 2

    # Dense: q1 rank 3 (Hit@1=0, Hit@3=1, Hit@5=1, RR=1/3),
    #        q2 rank 5 (Hit@1=0, Hit@3=0, Hit@5=1, RR=1/5),
    #        q3 rank 5 (Hit@1=0, Hit@3=0, Hit@5=1, RR=1/5)
    dense_m = summary_real_bm25["modes"]["dense"]
    assert dense_m["Hit@1"] == pytest.approx(0.0)
    assert dense_m["Hit@3"] == pytest.approx(1.0 / 3.0)
    assert dense_m["Hit@5"] == pytest.approx(1.0)
    assert dense_m["MRR"] == pytest.approx((1.0 / 3.0 + 1.0 / 5.0 + 1.0 / 5.0) / 3.0)

    # Built-in BM25 hits d1, d2, d3 at rank 1 on all 3 queries
    bm25_m = summary_real_bm25["modes"]["bm25"]
    assert bm25_m["Hit@1"] == pytest.approx(1.0)
    assert bm25_m["Hit@3"] == pytest.approx(1.0)
    assert bm25_m["Hit@5"] == pytest.approx(1.0)
    assert bm25_m["MRR"] == pytest.approx(1.0)

    # Raw reranker score splits: in-corpus vs out-of-corpus
    ic_scores = summary_real_bm25["reranker_raw_scores"]["in_corpus"]
    assert ic_scores["count"] == 3
    assert ic_scores["min"] == pytest.approx(1.6)
    assert ic_scores["median"] == pytest.approx(2.8)
    assert ic_scores["max"] == pytest.approx(4.2)

    ooc_scores = summary_real_bm25["reranker_raw_scores"]["out_of_corpus"]
    assert ooc_scores["count"] == 2
    assert ooc_scores["min"] == pytest.approx(-3.5)
    assert ooc_scores["median"] == pytest.approx(-2.5)
    assert ooc_scores["max"] == pytest.approx(-1.5)

    # Second run with injected bm25_retriever where hybrid and hybrid+rerank also differ:
    # For q3: dense has d4@1, d3@5; bm25 has d4@1, d3@2 -> RRF ranks d4@1, d3@2 (Hit@1=0, RR=0.5),
    # then rerank scores d3=1.6 > d4=0.4 -> promotes d3@1 (Hit@1=1, RR=1.0).
    bm25_rankings = {
        "alpha crimson leaf spot": ["d1", "d2", "d3", "d4", "d5"],
        "beta golden rust": ["d5", "d2", "d4", "d1", "d3"],
        "gamma silver stem": ["d4", "d3", "d5", "d6", "d1"],
        "orbital satellite telemetry calibration": ["d1", "d2", "d3", "d4", "d5"],
        "quantum compiler register allocation": ["d2", "d3", "d4", "d5", "d6"],
    }
    summary_div = eval_retrieval.evaluate_retrieval(
        SYNTHETIC_QUERIES,
        corpus=SYNTHETIC_CORPUS,
        dense_retriever=fake_dense,
        bm25_retriever=lambda q, k: bm25_rankings[q][:k],
        rerank_scorer=fake_rerank,
        pool_size=5,
        rerank_pool=5,
        top_k=5,
    )

    # Check exact Hit@1 / MRR progression across all 4 modes:
    # dense:  q1@3, q2@5, q3@5 -> Hit@1=0/3, Hit@3=1/3, Hit@5=3/3, MRR=(1/3+1/5+1/5)/3
    # bm25:   q1@1, q2@2, q3@2 -> Hit@1=1/3, Hit@3=3/3, Hit@5=3/3, MRR=(1+1/2+1/2)/3 = 2/3
    # hybrid: q1@1, q2@2 (d5@1, d2=1/65+1/62 > d4=1/64+1/63), q3@3 (d4@1, d5=1/62+1/63 > d3=1/65+1/62)
    #         -> Hit@1=1/3, Hit@3=1.0, Hit@5=1.0, MRR=(1 + 1/2 + 1/3)/3 = 11/18
    # hybrid+rerank: q1@1, q2@1, q3@1 -> Hit@1=1.0, Hit@3=1.0, Hit@5=1.0, MRR=1.0
    assert summary_div["modes"]["dense"]["Hit@1"] == pytest.approx(0.0)
    assert summary_div["modes"]["bm25"]["Hit@1"] == pytest.approx(1.0 / 3.0)
    assert summary_div["modes"]["bm25"]["MRR"] == pytest.approx(2.0 / 3.0)
    assert summary_div["modes"]["hybrid"]["Hit@1"] == pytest.approx(1.0 / 3.0)
    assert summary_div["modes"]["hybrid"]["Hit@3"] == pytest.approx(1.0)
    assert summary_div["modes"]["hybrid"]["MRR"] == pytest.approx((1.0 + 1.0 / 2.0 + 1.0 / 3.0) / 3.0)
    assert summary_div["modes"]["hybrid+rerank"]["Hit@1"] == pytest.approx(1.0)
    assert summary_div["modes"]["hybrid+rerank"]["MRR"] == pytest.approx(1.0)

    report = eval_retrieval.format_report(summary_div)
    assert "dense" in report
    assert "bm25" in report
    assert "hybrid+rerank" in report
    assert "in-corpus" in report
    assert "out-of-corpus" in report


def test_eval_retrieval_loads_json_and_jsonl_and_preserves_refusal_threshold(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    _block_network(monkeypatch)
    assert REFUSAL_THRESHOLD == 0.35

    json_file = tmp_path / "queries.json"
    json_file.write_text(json.dumps(SYNTHETIC_QUERIES), encoding="utf-8")

    jsonl_file = tmp_path / "queries.jsonl"
    jsonl_file.write_text(
        "\n".join(json.dumps(q) for q in SYNTHETIC_QUERIES),
        encoding="utf-8",
    )

    corpus_file = tmp_path / "corpus.json"
    corpus_file.write_text(json.dumps(SYNTHETIC_CORPUS), encoding="utf-8")

    loaded_json = eval_retrieval.load_eval_queries(json_file)
    loaded_jsonl = eval_retrieval.load_eval_queries(jsonl_file)
    loaded_corpus = eval_retrieval.load_corpus_file(corpus_file)

    assert loaded_json == SYNTHETIC_QUERIES
    assert loaded_jsonl == SYNTHETIC_QUERIES
    assert loaded_corpus == SYNTHETIC_CORPUS

    # Ensure eval_retrieval.py itself never references Gemini or external HTTP clients
    eval_src = (REPO_ROOT / "eval_retrieval.py").read_text(encoding="utf-8")
    assert "gemini_service" not in eval_src
    assert "google.genai" not in eval_src
    assert "rag_guardrail" not in eval_src
