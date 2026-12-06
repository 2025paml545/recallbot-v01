"""Task 5(b): flat vs HNSW (M=16) on 100,000 vectors: latency, size, recall@5 vs flat."""
import json, time
import numpy as np, faiss
from common import ROOT, embed

faiss.omp_set_num_threads(1)
kb = np.load(ROOT / "index/kb_256.npy").astype("float32")
rng = np.random.default_rng(0)
pad = rng.standard_normal((100_000 - len(kb), 384)).astype("float32")
pad /= np.linalg.norm(pad, axis=1, keepdims=True)
X = np.vstack([kb, pad])
qs = json.load(open(ROOT / "data/kb_questions.json", encoding="utf-8"))
Qkb = np.asarray(embed([q["question"] for q in qs], config="hybrid"), dtype="float32")
hard = pad[rng.choice(len(pad), 100, replace=False)] + (0.3 / np.sqrt(384)) * rng.standard_normal((100, 384)).astype("float32")
Qhard = (hard / np.linalg.norm(hard, axis=1, keepdims=True)).astype("float32")

def lat_ms(index, Q, reps=5):
    t = time.perf_counter()
    for _ in range(reps):
        for q in Q:
            index.search(q[None, :], 5)
    return (time.perf_counter() - t) * 1000 / (reps * len(Q))

def size_mb(index):
    return faiss.serialize_index(index).nbytes / 1e6

flat = faiss.IndexFlatIP(384); flat.add(X)
_, Ikb = flat.search(Qkb, 5); _, Ihard = flat.search(Qhard, 5)
print(f"N = {flat.ntotal} vectors, d = 384")
print(f"FLAT : size {size_mb(flat):7.1f} MB | latency {lat_ms(flat, Qkb):6.2f} ms/query")
t = time.perf_counter()
h = faiss.IndexHNSWFlat(384, 16, faiss.METRIC_INNER_PRODUCT); h.hnsw.efConstruction = 200; h.add(X)
print(f"HNSW M=16 build time {time.perf_counter() - t:.1f} s | size {size_mb(h):7.1f} MB")
rec = lambda A, B: np.mean([len(set(a) & set(b)) / 5 for a, b in zip(A, B)])
for ef in (16, 32, 64, 128, 256, 512):
    h.hnsw.efSearch = ef
    _, Hkb = h.search(Qkb, 5); _, Hhard = h.search(Qhard, 5)
    print(f"HNSW efSearch {ef:3d}: latency {lat_ms(h, Qkb):5.3f} ms/query | recall@5 vs flat: "
          f"kb_questions {rec(Hkb, Ikb):.3f}, hard queries {rec(Hhard, Ihard):.3f}")
