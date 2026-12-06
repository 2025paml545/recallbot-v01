"""3(e): context-assembly table for one Session B turn, from runs/hybrid_mem/contexts.jsonl and the log."""
import json
import pandas as pd
from common import ROOT, CONTEXT_WINDOW, REPLY_RESERVE
TURN = 31
ctx = [json.loads(l) for l in open(ROOT / "runs/hybrid_mem/contexts.jsonl", encoding="utf-8")]
c = [x for x in ctx if x["turn"] == TURN and x["user"] == "U1"][-1]
META = {"system": ("System prompt + grounding rules (skills/system_prompt_v1_2.md)", "procedural", "external file, read into prompt"),
        "tools": ("Tool descriptions", "procedural", "model-native (prompt)"),
        "profile": ("Patient profile (semantic records)", "semantic", "external: semantic.json + vector index"),
        "events": ("Past events (episodes + reflections)", "episodic", "external: episodic.json + vector index"),
        "appointments": ("Appointments (database read tool)", "tool result", "external: SQLite"),
        "summary": ("Conversation summary", "short-term", "model-native"),
        "history": ("Recent conversation (trim, k = 3)", "short-term / working", "model-native"),
        "state": ("Dialogue state", "short-term / working", "model-native"),
        "knowledge": ("Retrieved knowledge (KB chunks)", "semantic (domain)", "external: KB vector index + BM25"),
        "current": ("Current task: user message + instruction", "working", "model-native")}
rows = [{"part": META[k][0], "memory type": META[k][1], "home": META[k][2], "tokens": v}
        for k, v in c["tokens"].items() if k in META]
T = pd.DataFrame(rows)
print(T.to_string(index=False))
print(f"\nTOTAL assembled (tiktoken): {c['total']} | budget for input: {c['budget']} (= {CONTEXT_WINDOW} - {REPLY_RESERVE} reply reserve)"
      f" | headroom: {c['budget'] - c['total']} | cut: {c['cut'] or 'nothing'}")
logs = [json.loads(l) for l in open(ROOT / "logs/calls.jsonl")]
call = [x for x in logs if x["run_id"] == "r13" and x["turn"] == TURN and x["call_type"] == "chat" and x["session"] == "B"][-1]
print(f"API usage for this call: input {call['input_tokens']} | output {call['output_tokens']} | retrieved_tokens {call['retrieved_tokens']}")
print("cited / provided IDs:", {"kb": c["kb_ids"], "semantic": c["sem_ids"], "episodic": c["epi_ids"]})
print("query used for search_kb:", c["query"])
