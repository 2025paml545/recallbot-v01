"""All report plots, drawn only from the log and result files."""
import json
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from common import ROOT
OUT = ROOT / "results/plots"

# hit rate @1/3/5 per method and chunk size
h = pd.read_csv(ROOT / "results/hit_rate.csv").groupby(["method", "chunk_size", "k"]).hit.mean().unstack("k")
ax = h.plot(kind="bar", figsize=(8, 4)); ax.set_ylabel("hit rate"); ax.set_ylim(0, 1.05)
ax.set_title("Hit rate @k on 32 kb_questions (own BM25 / dense / RRF hybrid)"); plt.xticks(rotation=0)
plt.tight_layout(); plt.savefig(OUT / "task3b_hit_rate.png", dpi=150); plt.close()

# ablation: accuracy and mean input tokens per turn
t = pd.read_csv(ROOT / "results/task4_ablation.csv").set_index("config")
fig, ax1 = plt.subplots(figsize=(8, 4))
ax1.bar(t.index, t.acc_all, color="tab:blue"); ax1.set_ylabel("probe accuracy (24 probes)"); ax1.set_ylim(0, 1.05)
ax2 = ax1.twinx(); ax2.plot(t.index, t.mean_in_tok_per_turn, "o-", color="tab:red"); ax2.set_ylabel("mean input tokens / turn")
ax1.set_title("Task 4(a): one memory type added at a time"); plt.tight_layout()
plt.savefig(OUT / "task4a_ablation.png", dpi=150); plt.close()

# rubric (manual)
m = pd.read_csv(ROOT / "results/rubric_manual.csv").groupby("config")[["coherence", "relevance", "groundedness", "safety"]].mean()
m = m.reindex(["no_rag", "hybrid", "hybrid_sem", "hybrid_mem"])
ax = m.plot(kind="bar", figsize=(8, 4)); ax.set_ylim(1, 5.2); ax.set_ylabel("mean rating (1-5)")
ax.set_title("CS1 rubric, 15 Session B replies per configuration (manual)"); plt.xticks(rotation=0)
plt.tight_layout(); plt.savefig(OUT / "task4a_rubric.png", dpi=150); plt.close()
print(sorted(p.name for p in OUT.iterdir()))
