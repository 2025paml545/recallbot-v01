"""Task 2(b)/(c): tokens per turn (from logs/calls.jsonl), totals incl. summary calls, probe accuracy."""
import json
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from common import ROOT

RUNS = {"full": "r04", "trim": "r05", "summary": "r07"}
logs = pd.DataFrame([json.loads(l) for l in open(ROOT / "logs/calls.jsonl", encoding="utf-8")])

# ---------- 2(b) plot: chat input tokens per conversation turn ----------
plt.figure(figsize=(9, 4.5))
for cfg, run in RUNS.items():
    d = logs[(logs.run_id == run) & (logs.call_type == "chat") & (logs.turn < 1000)].sort_values("turn")
    plt.plot(d.turn, d.input_tokens, marker="o", label=f"{cfg} ({run})")
plt.xlabel("Session A turn"); plt.ylabel("chat input tokens (API usage)")
plt.title("V01 Session A: input tokens per LLM turn by short-term memory strategy")
plt.grid(alpha=.3); plt.legend(); plt.tight_layout()
plt.savefig(ROOT / "results/plots/task2_input_tokens_per_turn.png", dpi=150)

# ---------- totals (conversation turns only; probes and judge excluded) ----------
rows = []
for cfg, run in RUNS.items():
    d = logs[(logs.run_id == run) & (logs.turn < 1000) & (logs.call_type != "judge")]
    chat_ = d[d.call_type == "chat"]; summ = d[d.call_type == "summary"]
    rows.append({"strategy": cfg, "run_id": run, "chat_calls": len(chat_),
                 "chat_in": chat_.input_tokens.sum(), "chat_out": chat_.output_tokens.sum(),
                 "summary_calls": len(summ), "summary_in": summ.input_tokens.sum(), "summary_out": summ.output_tokens.sum(),
                 "mean_chat_in_per_turn": round(chat_.input_tokens.mean(), 1),
                 "TOTAL_tokens": int(d.input_tokens.sum() + d.output_tokens.sum()),
                 "median_chat_latency_ms": int(chat_.latency_ms.median())})
tot = pd.DataFrame(rows)
tot.to_csv(ROOT / "results/task2_totals.csv", index=False)
print("== 2(b) totals (from logs/calls.jsonl) ==")
print(tot.to_string(index=False))

# ---------- 2(c) probe accuracy per strategy ----------
pr = pd.read_csv(ROOT / "results/probe_results.csv")
pr = pr[pr.run_id.isin(RUNS.values())]
inv = {v: k for k, v in RUNS.items()}
pr["strategy"] = pr.run_id.map(inv)
print("\n== 2(c) Session A probe accuracy ==")
print(pr.groupby("strategy").correct.agg(["sum", "count", "mean"]).round(3).to_string())
mat = pr.pivot_table(index=["probe_id", "category"], columns="strategy", values="correct").astype(int)
print("\nper probe (1 = correct):")
print(mat[[c for c in RUNS if c in mat.columns]].to_string())
