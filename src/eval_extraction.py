"""Task 3(c): extraction precision/recall vs the facts planted in test_conversation.json."""
import json, re, sys
from common import ROOT

SYN = {"address": "home_area", "location": "home_area", "home": "home_area", "language": "sms_language",
       "reminder_language": "sms_language", "health_condition": "health_concern", "condition": "health_concern"}
norm = lambda k: SYN.get(k, k)
words = lambda v: {w for w in re.findall(r"[a-z0-9]+", str(v).lower()) if len(w) > 2}

conv = json.load(open(ROOT / "data/test_conversation.json", encoding="utf-8"))
planted = [(t["turn"], t["user"], norm(f["key"]), f["value"], f["op"]) for t in conv["turns"] for f in t["facts"]]
filler = {t["turn"] for t in conv["turns"] if "low_importance" in t["tags"]}

for label, cfg in [(a.split("=")[0], a.split("=")[1]) for a in sys.argv[1:]]:
    ex = [json.loads(l) for l in open(ROOT / f"runs/{cfg}/extractions.jsonl", encoding="utf-8")]
    ex = [e for e in ex if e["turn"] <= 46]
    pred = [(e["turn"], e["user"], norm(re.sub(r"[^a-z0-9_]", "_", str(f["key"]).lower())), f.get("value"),
             f.get("op", "add")) for e in ex for f in e["facts"]]
    def match(p, g):
        if p[0] != g[0] or p[1] != g[1] or p[2] != g[2]:
            return False
        if g[4] == "forget":
            return p[4] == "forget"
        return p[4] != "forget" and bool(words(g[3]) & words(p[3]))
    tp_pred = [p for p in pred if any(match(p, g) for g in planted)]
    tp_gold = [g for g in planted if any(match(p, g) for p in pred)]
    P = len(tp_pred) / max(len(pred), 1); R = len(tp_gold) / len(planted)
    print(f"== {label} ({cfg}): predicted {len(pred)} | planted {len(planted)} | precision {P:.3f} | recall {R:.3f} | "
          f"F1 {2*P*R/max(P+R,1e-9):.3f}")
    print("   filler turns that produced a record:", sorted({p[0] for p in pred if p[0] in filler}) or "none")
    print("   false positives:", [(p[0], p[2], p[3]) for p in pred if p not in tp_pred])
    print("   missed:", [(g[0], g[2], g[3], g[4]) for g in planted if g not in tp_gold])
