"""Knowledge-base index (flat NumPy, cosine) + own BM25 + own RRF hybrid search."""
import json
import numpy as np
from common import ROOT, embed
from chunker import load_kb, chunk_kb
from bm25 import BM25, tokenize
from rrf import rrf

INDEX_DIR = ROOT / "index"
SIZES = (128, 256)
DEFAULT_SIZE = 256
TODAY = "2026-11-25"

def build_index(size, config="hybrid"):
    chunks = chunk_kb(load_kb(), size)
    vecs = embed([c["search_text"] for c in chunks], config=config)
    INDEX_DIR.mkdir(exist_ok=True)
    np.save(INDEX_DIR / f"kb_{size}.npy", vecs.astype("float32"))
    with open(INDEX_DIR / f"kb_{size}_meta.jsonl", "w", encoding="utf-8") as f:
        for c in chunks:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")
    return len(chunks)

class KBRetriever:
    def __init__(self, size=DEFAULT_SIZE):
        self.size = size
        self.vecs = np.load(INDEX_DIR / f"kb_{size}.npy")
        self.meta = [json.loads(l) for l in open(INDEX_DIR / f"kb_{size}_meta.jsonl", encoding="utf-8")]
        self.bm25 = BM25([tokenize(c["search_text"]) for c in self.meta])

    def allowed(self, as_of):
        """Indices of chunks still valid on `as_of` (expired versions are filtered out)."""
        return [i for i, c in enumerate(self.meta) if not (c["valid_to"] and c["valid_to"] < as_of)]

    def dense_rank(self, qvec, allowed):
        sims = self.vecs[allowed] @ qvec
        order = np.argsort(-sims)
        return [(allowed[j], float(sims[j])) for j in order]

    def bm25_rank(self, query, allowed):
        sc = self.bm25.scores(tokenize(query))
        return sorted(((i, sc[i]) for i in allowed), key=lambda x: -x[1])

    def search(self, query, method="hybrid", k=5, as_of=TODAY, qvec=None, log=None):
        """Return top-k chunks (dicts with metadata, score and rank). `log` = kwargs for embed logging."""
        allowed = self.allowed(as_of)
        if method in ("dense", "hybrid") and qvec is None:
            qvec = embed([query], **(log or {}))[0]
        if method == "dense":
            ranked = self.dense_rank(qvec, allowed)
        elif method == "bm25":
            ranked = self.bm25_rank(query, allowed)
        elif method == "hybrid":
            d = [i for i, _ in self.dense_rank(qvec, allowed)]
            b = [i for i, _ in self.bm25_rank(query, allowed)]
            ranked = rrf([d, b], k=60)
        else:
            raise ValueError(method)
        return [dict(self.meta[i], score=round(float(s), 4), rank=r + 1)
                for r, (i, s) in enumerate(ranked[:k])]

if __name__ == "__main__":
    for size in SIZES:
        print(f"index size {size}: {build_index(size)} vectors -> index/kb_{size}.npy")
