"""Task 2(a): NLU accuracy on the labelled conversation turns and on the held-out set."""
import json, time
import pandas as pd
from common import ROOT, log_call
from nlu import predict_intent, extract_entities

conv = json.load(open(ROOT / "data/test_conversation.json", encoding="utf-8"))
rows, last = [], {}
for t in conv["turns"]:
    prev = last.get(t["user"])
    state = {"last_intent": prev, "awaiting_confirmation": prev == "book_appointment"}
    start = time.time()
    pred = predict_intent(t["text"], state)
    log_call("trim", t["user"], t["session"], t["turn"], "nlu", "rules-v1", 0, 0, 0, start)
    rows.append({"set": "conversation", "id": t["turn"], "text": t["text"], "gold": t["intent"], "pred": pred})
    last[t["user"]] = pred
for i, x in enumerate(json.load(open(ROOT / "data/nlu_test.json", encoding="utf-8")), 1):
    rows.append({"set": "held_out", "id": i, "text": x["text"], "gold": x["intent"], "pred": predict_intent(x["text"], {})})

df = pd.DataFrame(rows)
df["correct"] = (df.gold == df.pred).astype(int)
df.to_csv(ROOT / "results/nlu_eval.csv", index=False)
for s, g in df.groupby("set"):
    print(f"{s:12s}: accuracy {g.correct.mean():.3f}  ({g.correct.sum()}/{len(g)})")
print("\nErrors:")
print(df[df.correct == 0][["set", "id", "text", "gold", "pred"]].to_string(index=False))

print("\nEntities on the booking turns (session date 2026-11-23):")
for t in conv["turns"]:
    if 16 <= t["turn"] <= 20:
        print(f"  t{t['turn']}: {t['text']!r} -> {extract_entities(t['text'], '2026-11-23')}")
