"""Task 4(a): ablation table from logs/calls.jsonl + results/probe_results.csv."""
import json
import pandas as pd
from common import ROOT

RUNS = {"no_rag": "r11", "hybrid": "r10", "hybrid_sem": "r09", "hybrid_mem": "r08"}
logs = pd.DataFrame([json.loads(l) for l in open(ROOT / "logs/calls.jsonl", encoding="utf-8")])
pr = pd.read_csv(ROOT / "results/probe_results.csv")
rows = []
for cfg, run in RUNS.items():
    p = pr[pr.run_id == run]
    row = {"config": cfg, "run_id": run}
    for c in "RUFEKNST":
        q = p[p.category == c]
        row[c] = f"{q.correct.sum()}/{len(q)}"
    row["acc_all"] = round(p.correct.mean(), 3)
    d = logs[(logs.run_id == run) & (logs.call_type != "judge")]
    conv = d[d.turn < 1000]
    per_turn = conv.groupby(["session", "turn"]).agg(inp=("input_tokens", "sum"), lat=("latency_ms", "sum"))
    llm = conv[conv.call_type.isin(["chat", "extract", "summary", "reflect"])]
    row.update({"llm_calls": len(llm), "mean_in_tok_per_turn": round(per_turn.inp.mean(), 1),
                "median_latency_ms_per_turn": int(per_turn.lat.median()),
                "total_tokens_conv": int(conv.input_tokens.sum() + conv.output_tokens.sum()),
                "total_tokens_probes": int(d[d.turn >= 1000].input_tokens.sum() + d[d.turn >= 1000].output_tokens.sum()),
                "mean_retrieved_tok_chat": round(conv[conv.call_type == "chat"].retrieved_tokens.mean(), 1)})
    rows.append(row)
T = pd.DataFrame(rows)
T.to_csv(ROOT / "results/task4_ablation.csv", index=False)
print(T.to_string(index=False))
