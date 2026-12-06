"""Task 3(b): hit rate@1/3/5 for dense, BM25 and hybrid at both chunk sizes."""
import json, csv
import pandas as pd
from common import ROOT, embed
from retriever import KBRetriever, SIZES
from bm25 import tokenize

METHODS = ("dense", "bm25", "hybrid")
KS = (1, 3, 5)

def is_hit(chunk, q):
    if chunk["doc_id"] != q["doc_id"]:
        return False
    span = set(tokenize(q["gold_span"]))
    return len(span & set(tokenize(chunk["text"]))) / max(len(span), 1) >= 0.7

qs = json.load(open(ROOT / "data/kb_questions.json", encoding="utf-8"))
qvecs = embed([q["question"] for q in qs], config="hybrid")
rows, ranked = [], {}
for size in SIZES:
    R = KBRetriever(size)
    for method in METHODS:
        for qi, q in enumerate(qs):
            res = R.search(q["question"], method=method, k=5, qvec=qvecs[qi])
            ranked[f"{method}|{size}|{q['question_id']}"] = [
                {"rank": r["rank"], "chunk_id": r["chunk_id"], "score": r["score"], "hit": is_hit(r, q)} for r in res]
            for k in KS:
                rows.append({"method": method, "chunk_size": size, "k": k,
                             "question_id": q["question_id"], "hit": int(any(is_hit(r, q) for r in res[:k]))})

(ROOT / "results").mkdir(exist_ok=True)
with open(ROOT / "results/hit_rate.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=["method", "chunk_size", "k", "question_id", "hit"])
    w.writeheader(); w.writerows(rows)
json.dump(ranked, open(ROOT / "results/ranked_lists.json", "w"), indent=1)

df = pd.DataFrame(rows)
tags = {q["question_id"]: q["tags"] for q in qs}
groups = {"all": lambda t: True, "code": lambda t: "code" in t,
          "paraphrase": lambda t: "paraphrase" in t, "new_version": lambda t: "new_version" in t}
tables = []
for g, fn in groups.items():
    sub = df[df.question_id.map(lambda x: fn(tags[x]))]
    t = sub.pivot_table(index=["method", "chunk_size"], columns="k", values="hit", aggfunc="mean")
    t.columns = [f"hit@{k}" for k in t.columns]
    t.insert(0, "questions", sub.question_id.nunique()); t.insert(0, "group", g)
    tables.append(t.reset_index())
summary = pd.concat(tables).round(3)
summary.to_csv(ROOT / "results/hit_rate_summary.csv", index=False)
print(summary.to_string(index=False))
