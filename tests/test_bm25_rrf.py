"""Tests: own BM25 and RRF reproduce the CS4 worked examples."""
import pytest
from bm25 import idf, term_score, tokenize, BM25
from rrf import rrf

# ---------- CS4 BM25 worked example ----------
N, AVGDL, DL, K1, B = 1000, 50, 12, 1.5, 0.75

def test_bm25_idf_matches_slide():
    assert idf(N, 300, "lucene") == pytest.approx(1.203, abs=1e-3)   # machine
    assert idf(N, 400, "lucene") == pytest.approx(0.916, abs=1e-3)   # learning

def test_bm25_tf_component_matches_slide():
    tf_machine = term_score(2, DL, AVGDL, 1.0, K1, B)     # idf = 1 isolates the TF part
    tf_learning = term_score(3, DL, AVGDL, 1.0, K1, B)
    assert tf_machine == pytest.approx(1.890, abs=1e-3)
    assert tf_learning == pytest.approx(2.058, abs=1e-3)

def test_bm25_total_score_is_4_160():
    score = (term_score(2, DL, AVGDL, idf(N, 300), K1, B) +
             term_score(3, DL, AVGDL, idf(N, 400), K1, B))
    assert round(score, 3) == 4.160          # slide shows 4.159 because it rounds each step

def test_bm25_class_uses_same_formula():
    # tiny corpus: the class must give exactly idf * tf-component for a single-term query
    docs = [["machine", "learning"], ["deep", "learning"], ["cooking"]]
    bm = BM25(docs, k1=K1, b=B)
    expected = term_score(1, 2, bm.avgdl, idf(3, 1), K1, B)
    assert bm.score(["machine"], 0) == pytest.approx(expected)

def test_tokenizer_keeps_codes():
    assert "err-305" in tokenize("Portal error ERR-305 appeared")

# ---------- CS4 RRF worked example (k = 60) ----------
def test_rrf_matches_slide():
    dense  = ["A", "C", "B", "E", "D"]       # A1 C2 B3 E4 D5
    sparse = ["B", "A", "D", "F", "C"]       # B1 A2 D3 F4 C5
    fused = rrf([dense, sparse], k=60)
    scores = dict(fused)
    assert [d for d, _ in fused[:4]] == ["A", "B", "C", "D"]
    assert scores["A"] == pytest.approx(0.03252, abs=1e-5)
    assert scores["B"] == pytest.approx(0.03226, abs=1e-5)
    assert scores["C"] == pytest.approx(0.03151, abs=1e-5)
    assert scores["D"] == pytest.approx(0.03125, abs=1e-5)
    assert scores["E"] == pytest.approx(0.01562, abs=1e-5)
    assert scores["E"] == pytest.approx(scores["F"])          # E and F tied at rank 5
    assert {d for d, _ in fused[4:]} == {"E", "F"}
