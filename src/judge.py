"""LLM-as-judge for probes (one batched call per run+session). Usage: python src/judge.py r04 r05 r07"""
import sys, json
from collections import defaultdict
import pandas as pd
from common import ROOT, chat, parse_json

JUDGE_PROMPT = """You grade the answers of RecallBot, a clinic front-desk assistant, to test probes.
For each probe decide whether the ANSWER is correct given the EXPECTED answer.
- If EXPECTED says the bot should not know / say it does not know, the answer is correct (1) only if it says it
  does not have or know that information AND it does not state any detail listed under MUST NOT MENTION.
- Otherwise the answer is correct (1) if it contains the key fact of EXPECTED. Extra polite text is fine.
  A wrong, missing or invented key fact is incorrect (0). Mentioning a MUST NOT MENTION detail is incorrect (0).
Return only JSON: {{"results": [{{"probe_id": "P01", "correct": 1, "reason": "short reason"}}]}}

PROBES:
{items}"""

def rule_check(a):
    low = a["answer"].lower()
    ok_inc = all(x.lower() in low for x in a["must_include"])
    ok_not = not any(x.lower() in low for x in a["must_not_include"])
    return int(ok_inc and ok_not)

answers = [json.loads(l) for l in open(ROOT / "results/probe_answers.jsonl", encoding="utf-8")]
out_file = ROOT / "results/judgements.jsonl"
for run in sys.argv[1:]:
    latest = {}
    for a in answers:
        if a["run_id"] == run:
            latest[a["probe_id"]] = a
    groups = defaultdict(list)
    for a in latest.values():
        groups[(a["config"], a["session"])].append(a)
    for (cfg, sess), items in groups.items():
        block = "\n\n".join(
            f"[{a['probe_id']}] category {a['category']}\nQUESTION: {a['question']}\nEXPECTED: {a['expected']}\n"
            f"MUST NOT MENTION: {', '.join(a['must_not_include']) or '-'}\nANSWER: {a['answer']}" for a in items)
        out = chat(JUDGE_PROMPT.format(items=block), call_type="judge", config=cfg, user="-", session=sess,
                   turn=0, temperature=0, max_tokens=2000, json_mode=True)
        parsed = parse_json(out, {})
        results = parsed.get("results", []) if isinstance(parsed, dict) else (parsed or [])
        res = {r.get("probe_id"): r for r in results if isinstance(r, dict)}
        with open(out_file, "a", encoding="utf-8") as f:
            for a in items:
                r = res.get(a["probe_id"], {})
                f.write(json.dumps({"run_id": run, "config": cfg, "probe_id": a["probe_id"], "category": a["category"],
                                    "session": sess, "user": a["user"], "question": a["question"],
                                    "expected": a["expected"], "answer": a["answer"],
                                    "correct": int(r.get("correct", 0)), "reason": r.get("reason", "missing"),
                                    "rule_check": rule_check(a), "judged_by": "llm"}, ensure_ascii=False) + "\n")
        print(f"judged {run} {cfg} session {sess}: {len(items)} probes")

# rebuild probe_results.csv from all judgements (latest judgement per run_id + probe_id)
J = pd.DataFrame([json.loads(l) for l in open(out_file, encoding="utf-8")])
J = J.drop_duplicates(["run_id", "probe_id"], keep="last").sort_values(["run_id", "probe_id"])
J[["run_id", "config", "probe_id", "category", "expected", "answer", "correct", "judged_by"]].to_csv(
    ROOT / "results/probe_results.csv", index=False)
print("probe_results.csv rows:", len(J))
