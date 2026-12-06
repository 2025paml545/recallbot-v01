"""Task 5(a): monthly cost of trim and hybrid_mem, with and without prompt caching, from measured tokens."""
import json
import pandas as pd
from common import ROOT, count_tokens

P_IN, P_OUT, P_CACHE = 0.75, 3.75, 0.075            # $ per 1M tokens, CS3 row "Gemini 3.8 Flash (Google)"
MIN_CACHE = 4096                                     # Gemini 3.8 Flash minimum cacheable tokens
USERS, DAYS, TURNS = 5000, 30, 46                    # V01 scale; one conversation/user/day; turns of test conversation
logs = pd.DataFrame([json.loads(l) for l in open(ROOT / "logs/calls.jsonl", encoding="utf-8")])

sys_prompt = (ROOT / "skills/system_prompt_v1_2.md").read_text(encoding="utf-8")
import sys; sys.path.insert(0, str(ROOT / "src"))
from context import TOOLS_TEXT
prefix_tik = count_tokens(sys_prompt) + count_tokens(TOOLS_TEXT)
ctx = [json.loads(l) for l in open(ROOT / "runs/hybrid_mem/contexts.jsonl", encoding="utf-8")]
api = logs[(logs.run_id == "r13") & (logs.call_type == "chat") & (logs.turn < 1000) & (logs.session.isin(["A", "B"]))]
ratio = api.input_tokens.sum() / sum(c["total"] for c in ctx if c["turn"] <= 46)
prefix = round(prefix_tik * ratio)
print(f"fixed prefix (system v1.2 + tools): {prefix_tik} tiktoken ≈ {prefix} Gemini tokens (ratio {ratio:.3f}) "
      f"| minimum cacheable {MIN_CACHE} -> qualifies: {prefix >= MIN_CACHE}")

rows = []
for name, run, n_turns in [("trim", "r05", 25), ("hybrid_mem (r08)", "r08", 46), ("hybrid_mem final (r13)", "r13", 46)]:
    d = logs[(logs.run_id == run) & (logs.turn < 1000) & (logs.call_type != "judge") & (logs.session.isin(["A", "B"]))]
    tin, tout = d.input_tokens.sum() / n_turns, d.output_tokens.sum() / n_turns
    chats = (d.call_type == "chat").sum() / n_turns           # chat calls (which carry the prefix) per turn
    turns_month = USERS * DAYS * TURNS
    base = turns_month * (tin * P_IN + tout * P_OUT) / 1e6
    cached_tok = prefix * chats
    ideal = turns_month * ((tin - cached_tok) * P_IN + cached_tok * P_CACHE + tout * P_OUT) / 1e6
    big = turns_month * ((tin - cached_tok) * P_IN + MIN_CACHE * chats * P_CACHE + tout * P_OUT) / 1e6
    rows.append({"config": name, "run": run, "in_tok/turn": round(tin), "out_tok/turn": round(tout),
                 "chat_calls/turn": round(chats, 2), "turns/month": turns_month,
                 "$/month no cache": round(base), "$/month cache (as built: prefix < min, no hit)": round(base),
                 "$/month if prefix cached": round(ideal), f"$/month with {MIN_CACHE}-tok cached prefix": round(big)})
T = pd.DataFrame(rows); T.to_csv(ROOT / "results/task5a_cost.csv", index=False)
print(T.to_string(index=False))
