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


def test_analyze_reranker_thresholds_raw_and_sigmoid(monkeypatch: pytest.MonkeyPatch):
    _block_network(monkeypatch)
    assert REFUSAL_THRESHOLD == 0.35

    # In-corpus raw logits: [-5.0, -1.0, 1.3, 4.0] (e.g., mixed low + positive)
    # Out-of-corpus raw logits: [-11.0, -10.0, -3.5]
    ic_raw = [-5.0, -1.0, 1.3, 4.0]
    ooc_raw = [-11.0, -10.0, -3.5]

    raw_analysis = eval_retrieval.analyze_reranker_thresholds(
        ic_raw,
        ooc_raw,
        candidate_thresholds=[-12.0, -3.0, 0.0],
        use_sigmoid=False,
    )
    assert raw_analysis["use_sigmoid"] is False
    assert raw_analysis["score_scale"] == "raw_logit"
    assert raw_analysis["num_in_corpus"] == 4
    assert raw_analysis["num_out_of_corpus"] == 3

    rows = {row["threshold"]: row for row in raw_analysis["thresholds"]}

    # At threshold -12.0: everything passes -> OOC accepted=3, FAR=1.0, total_refused=0 -> precision=0.0, recall=0.0
    r_low = rows[-12.0]
    assert r_low["out_of_corpus_accepted_count"] == 3
    assert r_low["false_accept_rate"] == pytest.approx(1.0)
    assert r_low["out_of_corpus_refused_count"] == 0
    assert r_low["refusal_precision"] == pytest.approx(0.0)
    assert r_low["refusal_recall"] == pytest.approx(0.0)
    assert r_low["in_corpus_passed_count"] == 4
    assert r_low["in_corpus_below_threshold_count"] == 0

    # At threshold -3.0: all 3 OOC refused (-11, -10, -3.5 < -3.0); IC -5.0 < -3.0 (1 below, 3 passed)
    # TP=3, FP=1 -> refusal_precision = 3/4 = 0.75, refusal_recall = 3/3 = 1.0, FAR = 0.0
    r_mid = rows[-3.0]
    assert r_mid["out_of_corpus_accepted_count"] == 0
    assert r_mid["false_accept_rate"] == pytest.approx(0.0)
    assert r_mid["out_of_corpus_refused_count"] == 3
    assert r_mid["refusal_precision"] == pytest.approx(0.75)
    assert r_mid["refusal_recall"] == pytest.approx(1.0)
    assert r_mid["in_corpus_passed_count"] == 3
    assert r_mid["in_corpus_below_threshold_count"] == 1

    # At threshold 0.0: all 3 OOC refused; IC -5.0 and -1.0 refused (2 below, 2 passed)
    # TP=3, FP=2 -> refusal_precision = 3/5 = 0.60, refusal_recall = 1.0
    r_zero = rows[0.0]
    assert r_zero["out_of_corpus_accepted_count"] == 0
    assert r_zero["false_accept_rate"] == pytest.approx(0.0)
    assert r_zero["refusal_precision"] == pytest.approx(0.60)
    assert r_zero["refusal_recall"] == pytest.approx(1.0)
    assert r_zero["in_corpus_passed_count"] == 2
    assert r_zero["in_corpus_below_threshold_count"] == 2

    # Sigmoid-mapped [0, 1] simulation:
    # sigmoid(-3.5) ~= 0.0293, sigmoid(-1.0) ~= 0.2689, sigmoid(1.3) ~= 0.7858, sigmoid(4.0) ~= 0.9820
    # At threshold 0.35 (same value as REFUSAL_THRESHOLD, without altering production code):
    # OOC all < 0.35 -> 0 accepted, FAR=0.0, 3 refused
    # IC: -5.0 (~0.0067) and -1.0 (~0.2689) < 0.35 -> 2 below, 2 passed -> ref_prec = 3/5 = 0.60, ref_rec = 1.0
    sig_analysis = eval_retrieval.analyze_reranker_thresholds(
        ic_raw,
        ooc_raw,
        candidate_thresholds=[0.02, 0.35, 0.80],
        use_sigmoid=True,
    )
    assert sig_analysis["use_sigmoid"] is True
    assert sig_analysis["score_scale"] == "sigmoid"
    sig_rows = {row["threshold"]: row for row in sig_analysis["thresholds"]}

    # At 0.02: sigmoid(-3.5)=0.0293 >= 0.02 -> 1 OOC accepted (FAR=1/3), 2 OOC refused; IC -5.0 (~0.0067) < 0.02 -> 1 below
    s_002 = sig_rows[0.02]
    assert s_002["out_of_corpus_accepted_count"] == 1
    assert s_002["false_accept_rate"] == pytest.approx(1.0 / 3.0)
    assert s_002["out_of_corpus_refused_count"] == 2
    assert s_002["refusal_precision"] == pytest.approx(2.0 / 3.0)
    assert s_002["refusal_recall"] == pytest.approx(2.0 / 3.0)
    assert s_002["in_corpus_passed_count"] == 3
    assert s_002["in_corpus_below_threshold_count"] == 1

    # At 0.35:
    s_035 = sig_rows[0.35]
    assert s_035["out_of_corpus_accepted_count"] == 0
    assert s_035["false_accept_rate"] == pytest.approx(0.0)
    assert s_035["out_of_corpus_refused_count"] == 3
    assert s_035["refusal_precision"] == pytest.approx(0.60)
    assert s_035["refusal_recall"] == pytest.approx(1.0)
    assert s_035["in_corpus_passed_count"] == 2
    assert s_035["in_corpus_below_threshold_count"] == 2

    table_str = eval_retrieval.format_threshold_report(sig_analysis)
    assert "Sigmoid [0, 1]" in table_str
    assert "0.3500" in table_str
    assert REFUSAL_THRESHOLD == 0.35


def test_per_language_arithmetic_and_hard_negatives_and_review(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
):
    _block_network(monkeypatch)

    tiny_corpus = {
        "c1": "mango anthracnose black spots management carbendazim " + ("x" * 260),
        "c2": "tomato early blight concentric rings mancozeb",
        "c3": "banana fusarium wilt yellow skirt pseudostem",
        "c4": "chilli fruit rot die-back colletotrichum",
    }
    queries = [
        # en in-corpus (2 queries):
        #   e1: dense@2, bm25@1, hybrid@1, rerank@1  -> RR: dense=0.5, bm25=1.0, hybrid=1.0, rerank=1.0
        #   e2: dense@4, bm25@2, hybrid@2, rerank@1  -> RR: dense=0.25, bm25=0.5, hybrid=0.5, rerank=1.0
        #   en avg: dense Hit@1=0.0, Hit@3=0.5, Hit@5=1.0, MRR=0.375
        #           bm25  Hit@1=0.5, Hit@3=1.0, Hit@5=1.0, MRR=0.75
        #           hybrid Hit@1=0.5, Hit@3=1.0, Hit@5=1.0, MRR=0.75
        #           rerank Hit@1=1.0, Hit@3=1.0, Hit@5=1.0, MRR=1.0
        {
            "id": "e1",
            "question": "mango anthracnose treatment",
            "relevant_doc_ids": ["c1"],
            "in_corpus": True,
            "language": "en",
        },
        {
            "id": "e2",
            "question": "tomato early blight rings",
            "relevant_doc_ids": ["c2"],
            "in_corpus": True,
            "language": "en",
        },
        # ta in-corpus (2 queries):
        #   t1: dense@5, bm25@3, hybrid@4, rerank@2  -> RR: dense=0.2, bm25=1/3, hybrid=0.25, rerank=0.5
        #   t2: dense@1, bm25@5, hybrid@3, rerank@5  -> RR: dense=1.0, bm25=0.2, hybrid=1/3, rerank=0.2
        #   ta avg: dense Hit@1=0.5, Hit@3=0.5, Hit@5=1.0, MRR=(0.2+1.0)/2=0.6
        #           bm25  Hit@1=0.0, Hit@3=0.5, Hit@5=1.0, MRR=(1/3+0.2)/2=4/15
        #           hybrid Hit@1=0.0, Hit@3=0.5, Hit@5=1.0, MRR=(0.25+1/3)/2=7/24
        #           rerank Hit@1=0.0, Hit@3=0.5, Hit@5=1.0, MRR=(0.5+0.2)/2=0.35
        {
            "id": "t1",
            "question": "வாழை வாடல் நோய்",
            "relevant_doc_ids": ["c3"],
            "in_corpus": True,
            "language": "ta",
        },
        {
            "id": "t2",
            "question": "மிளகாய் பழ அழுகல்",
            "relevant_doc_ids": ["c4"],
            "in_corpus": True,
            "language": "ta",
        },
        # Out-of-corpus: one easy OOC (en), one hard_negative OOC (ta)
        {
            "id": "o1",
            "question": "kubernetes pod scheduling",
            "relevant_doc_ids": [],
            "in_corpus": False,
            "language": "en",
        },
        {
            "id": "o2",
            "question": "நெல் குலை நோய்",
            "relevant_doc_ids": [],
            "in_corpus": False,
            "language": "ta",
            "hard_negative": True,
        },
    ]

    dense_map = {
        "mango anthracnose treatment": ["c4", "c1", "c2", "c3"],
        "tomato early blight rings": ["c4", "c3", "c1", "c2"],
        "வாழை வாடல் நோய்": ["c4", "c1", "c2", "c3"],
        "மிளகாய் பழ அழுகல்": ["c4", "c1", "c2", "c3"],
        "kubernetes pod scheduling": ["c1", "c2", "c3", "c4"],
        "நெல் குலை நோய்": ["c2", "c3", "c1", "c4"],
    }
    bm25_map = {
        "mango anthracnose treatment": ["c1", "c2", "c3", "c4"],
        "tomato early blight rings": ["c1", "c2", "c3", "c4"],
        "வாழை வாடல் நோய்": ["c2", "c1", "c3", "c4"],
        "மிளகாய் பழ அழுகல்": ["c2", "c3", "c1", "c4"],
        "kubernetes pod scheduling": ["c2", "c1", "c3", "c4"],
        "நெல் குலை நோய்": ["c3", "c2", "c1", "c4"],
    }

    # Exact RRF (k=60) ranks for each in-corpus query:
    # e1 (c1): dense@2, bm25@1 -> hybrid c1@1 (RR=1.0)
    # e2 (c2): dense@4 (1/64), bm25@2 (1/62) < c1(1/63+1/61), c4(1/61+1/64), c3(1/62+1/63) -> hybrid c2@4 (RR=0.25)
    # t1 (c3): dense@4 (1/64), bm25@3 (1/63) < c1(1/62+1/62), c2(1/63+1/61), c4(1/61+1/64) -> hybrid c3@4 (RR=0.25)
    # t2 (c4): dense@1 (1/61), bm25@4 (1/64) -> c2(1/63+1/61=0.03226) > c4(1/61+1/64=0.03202) > c1(0.03200) -> hybrid c4@2 (RR=0.5)

    def fake_rerank(query: str, doc_ids: list[str], doc_texts: list[str]) -> list[float]:
        if query == "mango anthracnose treatment":
            return [3.5 if d == "c1" else -0.5 for d in doc_ids]
        if query == "tomato early blight rings":
            return [2.5 if d == "c2" else -0.5 for d in doc_ids]
        if query == "வாழை வாடல் நோய்":
            # Put c3 at rank 2 (behind c1=1.0, c3=0.5, others=-1.0)
            return [1.0 if d == "c1" else (0.5 if d == "c3" else -1.0) for d in doc_ids]
        if query == "மிளகாய் பழ அழுகல்":
            # Put c4 at rank 4 (behind c1=1.2, c2=1.0, c3=0.8, c4=-0.2)
            scores = {"c1": 1.2, "c2": 1.0, "c3": 0.8, "c4": -0.2}
            return [scores[d] for d in doc_ids]
        if query == "kubernetes pod scheduling":
            return [-9.0 - 0.1 * i for i in range(len(doc_ids))]
        # hard_negative ta query scores higher than easy OOC, still negative:
        return [-2.0 - 0.1 * i for i in range(len(doc_ids))]

    summary = eval_retrieval.evaluate_retrieval(
        queries,
        corpus=tiny_corpus,
        dense_retriever=lambda q, k: dense_map[q][:k],
        bm25_retriever=lambda q, k: bm25_map[q][:k],
        rerank_scorer=fake_rerank,
        pool_size=5,
        rerank_pool=5,
        top_k=5,
    )

    assert summary["num_queries"] == 6
    assert summary["num_in_corpus"] == 4
    assert summary["num_out_of_corpus"] == 2
    assert summary["num_hard_negatives"] == 1

    en = summary["by_language"]["en"]
    assert en["num_queries"] == 3
    assert en["num_in_corpus"] == 2
    assert en["num_out_of_corpus"] == 1
    assert en["modes"]["dense"]["Hit@1"] == pytest.approx(0.0)
    assert en["modes"]["dense"]["Hit@3"] == pytest.approx(0.5)
    assert en["modes"]["dense"]["Hit@5"] == pytest.approx(1.0)
    assert en["modes"]["dense"]["MRR"] == pytest.approx((0.5 + 0.25) / 2.0)
    assert en["modes"]["bm25"]["Hit@1"] == pytest.approx(0.5)
    assert en["modes"]["bm25"]["MRR"] == pytest.approx(0.75)
    assert en["modes"]["hybrid"]["Hit@1"] == pytest.approx(0.5)
    assert en["modes"]["hybrid"]["Hit@3"] == pytest.approx(0.5)
    assert en["modes"]["hybrid"]["Hit@5"] == pytest.approx(1.0)
    assert en["modes"]["hybrid"]["MRR"] == pytest.approx((1.0 + 0.25) / 2.0)
    assert en["modes"]["hybrid+rerank"]["Hit@1"] == pytest.approx(1.0)
    assert en["modes"]["hybrid+rerank"]["MRR"] == pytest.approx(1.0)

    ta = summary["by_language"]["ta"]
    assert ta["num_queries"] == 3
    assert ta["num_in_corpus"] == 2
    assert ta["num_out_of_corpus"] == 1
    # ta dense: t1@4 (RR=0.25), t2@1 (RR=1.0) -> Hit@1=0.5, Hit@3=0.5, Hit@5=1.0, MRR=0.625
    assert ta["modes"]["dense"]["Hit@1"] == pytest.approx(0.5)
    assert ta["modes"]["dense"]["Hit@3"] == pytest.approx(0.5)
    assert ta["modes"]["dense"]["Hit@5"] == pytest.approx(1.0)
    assert ta["modes"]["dense"]["MRR"] == pytest.approx((0.25 + 1.0) / 2.0)
    # ta bm25: t1@3 (RR=1/3), t2@4 (RR=0.25) -> Hit@1=0.0, Hit@3=0.5, Hit@5=1.0, MRR=(1/3+0.25)/2
    assert ta["modes"]["bm25"]["Hit@1"] == pytest.approx(0.0)
    assert ta["modes"]["bm25"]["Hit@3"] == pytest.approx(0.5)
    assert ta["modes"]["bm25"]["MRR"] == pytest.approx((1.0 / 3.0 + 0.25) / 2.0)
    # ta hybrid: t1@4 (RR=0.25), t2@2 (RR=0.5) -> Hit@1=0.0, Hit@3=0.5, Hit@5=1.0, MRR=0.375
    assert ta["modes"]["hybrid"]["Hit@1"] == pytest.approx(0.0)
    assert ta["modes"]["hybrid"]["Hit@3"] == pytest.approx(0.5)
    assert ta["modes"]["hybrid"]["MRR"] == pytest.approx((0.25 + 0.5) / 2.0)
    # ta hybrid+rerank: t1@2 (RR=0.5), t2@4 (RR=0.25) -> Hit@1=0.0, Hit@3=0.5, Hit@5=1.0, MRR=0.375
    assert ta["modes"]["hybrid+rerank"]["Hit@1"] == pytest.approx(0.0)
    assert ta["modes"]["hybrid+rerank"]["Hit@3"] == pytest.approx(0.5)
    assert ta["modes"]["hybrid+rerank"]["MRR"] == pytest.approx((0.5 + 0.25) / 2.0)

    # Overall is the weighted average across the 4 in-corpus queries (2 en + 2 ta)
    for mode in eval_retrieval.MODES:
        for metric in eval_retrieval.METRICS:
            expected_overall = 0.5 * en["modes"][mode][metric] + 0.5 * ta["modes"][mode][metric]
            assert summary["modes"][mode][metric] == pytest.approx(expected_overall)

    # Hard negative reranker score summary
    ooc_stats = summary["reranker_raw_scores"]["out_of_corpus"]
    hn_stats = summary["reranker_raw_scores"]["hard_negative"]
    assert ooc_stats["count"] == 2
    assert ooc_stats["min"] == pytest.approx(-9.0)
    assert ooc_stats["max"] == pytest.approx(-2.0)
    assert hn_stats["count"] == 1
    assert hn_stats["min"] == pytest.approx(-2.0)
    assert hn_stats["median"] == pytest.approx(-2.0)
    assert hn_stats["max"] == pytest.approx(-2.0)

    report = eval_retrieval.format_report(summary)
    assert "Overall (n=4)" in report
    assert "en (n=2)" in report
    assert "ta (n=2)" in report
    assert "hard-negative" in report

    # Test --review CLI flag with local corpus & queries JSON files
    q_path = tmp_path / "q.json"
    c_path = tmp_path / "c.json"
    q_path.write_text(json.dumps(queries), encoding="utf-8")
    c_path.write_text(json.dumps(tiny_corpus), encoding="utf-8")

    rc = eval_retrieval.main(["--dataset", str(q_path), "--corpus", str(c_path), "--review"])
    assert rc == 0
    captured = capsys.readouterr().out
    assert "[e1]" in captured
    assert "c1" in captured
    # c1 is >300 chars; preview should be truncated to 300 chars
    assert repr(tiny_corpus["c1"][:300]) in captured
    assert "[o2]" in captured
    assert "hard_negative=True" in captured

