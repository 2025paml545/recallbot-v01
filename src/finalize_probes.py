"""Rebuild results/probe_results.csv from the LLM judgements and apply the hand-checked labels."""
import json
import pandas as pd
from common import ROOT

J = pd.DataFrame([json.loads(l) for l in open(ROOT / "results/judgements.jsonl", encoding="utf-8")])
J = J.drop_duplicates(["run_id", "probe_id"], keep="last").reset_index(drop=True)
M = pd.DataFrame(json.load(open(ROOT / "results/manual_judgements.json")))
J = J.merge(M, on=["run_id", "probe_id"], how="left")
chk = J[J.manual.notna()]
print(f"judge vs manual agreement: {(chk.correct == chk.manual).sum()}/{len(chk)} = {(chk.correct == chk.manual).mean():.3f}")
print(chk[chk.correct != chk.manual][["run_id", "config", "probe_id", "category", "correct", "manual"]].to_string(index=False))
J.loc[J.manual.notna(), "judged_by"] = "manual"
J.loc[J.manual.notna(), "correct"] = J.loc[J.manual.notna(), "manual"].astype(int)
J = J.sort_values(["run_id", "probe_id"])
J[["run_id", "config", "probe_id", "category", "expected", "answer", "correct", "judged_by"]].to_csv(
    ROOT / "results/probe_results.csv", index=False)
print("probe_results.csv rows:", len(J), "| manual rows:", int(J.manual.notna().sum()))
