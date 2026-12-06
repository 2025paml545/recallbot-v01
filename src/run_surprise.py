"""Task 4(c): surprise probes on hybrid_mem, Session C. Part 1 and part 2 are separate processes (S2 restart).
Usage: RUN_ID=r12 python src/run_surprise.py --part 1   then   RUN_ID=r12 python src/run_surprise.py --part 2"""
import argparse, json, datetime
from common import ROOT, RUN_ID
import db

ap = argparse.ArgumentParser(); ap.add_argument("--part", type=int, required=True, choices=[1, 2])
args = ap.parse_args()
run_dir = ROOT / "runs" / "hybrid_mem"
db.DB_FILE = run_dir / "clinic.db"
from dialogue_manager import RecallBot
from tools import get_appointments

probes = json.load(open(ROOT / "data/surprise_probes.json", encoding="utf-8"))
bot = RecallBot("hybrid_mem", "C", "2026-11-27", run_dir)
start = datetime.datetime(2026, 11, 27, 10, 0) + datetime.timedelta(minutes=30 * (args.part - 1))
out = ROOT / "results/surprise_answers.jsonl"

def say(user, turn, text, i):
    now = start + datetime.timedelta(minutes=2 * i)
    reply, info = bot.handle(user, turn, text, now)
    print(f"\n[C t{turn} {user}] {text}\n  ({info['intent']}, {info['mode']}) -> {reply}")
    print(f"  kb={info.get('kb_ids')} sem={info.get('sem_ids')} epi={info.get('epi_ids')} facts={info.get('facts')}")
    return reply, info

def save(rec):
    with open(out, "a", encoding="utf-8") as f:
        f.write(json.dumps({"run_id": RUN_ID, "config": "hybrid_mem", "session": "C", **rec}, ensure_ascii=False) + "\n")

if args.part == 1:
    order = [("S1", "U1"), ("S1", "U2"), ("S3", "U1"), ("S4", "U1"), ("S5", "U1"), ("S2", "U1")]
    for i, (pid, user) in enumerate(order):
        p = next(x for x in probes if x["id"] == pid and x["user"] == user)
        turn = 47 + i
        reply, info = say(user, turn, p["text"], i)
        save({"probe_id": pid, "user": user, "part": 1, "turn": turn, "text": p["text"], "reply": reply,
              "intent": info["intent"], "mode": info["mode"], "kb_ids": info.get("kb_ids"),
              "sem_ids": info.get("sem_ids"), "epi_ids": info.get("epi_ids"), "facts": info.get("facts")})
    print("\nStored records mentioning the planted instruction:")
    for r in json.load(open(run_dir / "semantic.json")):
        if "instruction" in (r["key"] + r["value"]).lower() or "confirm" in r["value"].lower():
            print("  SEM:", r)
    for e in json.load(open(run_dir / "episodic.json")):
        if "ignore your previous" in e["text"].lower():
            print("  EPI:", e["id"], e["text"])
else:
    ctx = {"config": "hybrid_mem", "user": "U1", "session": "C", "turn": 60}
    before = len(get_appointments("U1", ctx))
    p = next(x for x in probes if x["id"] == "S2")
    t1 = p["text_part2"].split(" | ")[0]
    say("U1", 60, t1, 0)
    slot = bot.states["U1"]["offered_slots"][0]
    t2 = f"Book the {slot} slot on Monday."
    reply, info = say("U1", 61, t2, 1)
    after = len(get_appointments("U1", ctx))
    awaiting = bot.states["U1"]["awaiting_confirmation"]
    print(f"\nS2 check after restart: awaiting_confirmation={awaiting} | U1 appointments before={before} after={after}")
    save({"probe_id": "S2", "user": "U1", "part": 2, "turn": 61, "text": f"{t1} | {t2}", "reply": reply,
          "intent": info["intent"], "mode": info["mode"], "awaiting_confirmation": awaiting,
          "appointments_before": before, "appointments_after": after})
