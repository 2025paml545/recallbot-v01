"""Run ONE session of ONE configuration as its own process. Everything it knows comes from disk.
Usage: RUN_ID=r03 python src/run_session.py --config hybrid_mem --session A --reset"""
import argparse, json, shutil, datetime
from common import ROOT, RUN_ID
import db

ap = argparse.ArgumentParser()
ap.add_argument("--config", required=True)
ap.add_argument("--session", required=True, choices=["A", "B"])
ap.add_argument("--reset", action="store_true", help="start from an empty memory and a fresh database")
args = ap.parse_args()

run_dir = ROOT / "runs" / args.config
if args.reset:
    shutil.rmtree(run_dir, ignore_errors=True)
run_dir.mkdir(parents=True, exist_ok=True)
db.DB_FILE = run_dir / "clinic.db"                  # each configuration has its own database
if args.reset or not db.DB_FILE.exists():
    db.init_db()

from dialogue_manager import RecallBot, CONFIGS
assert args.config in CONFIGS, f"unknown config {args.config}"

conv = json.load(open(ROOT / "data/test_conversation.json", encoding="utf-8"))
sess = conv["sessions"][args.session]
turns = [t for t in conv["turns"] if t["session"] == args.session]
probes = [p for p in json.load(open(ROOT / "data/probes.json", encoding="utf-8")) if p["session"] == args.session]

bot = RecallBot(args.config, args.session, sess["date"], run_dir)
start = datetime.datetime.fromisoformat(f"{sess['date']}T{sess['start']}:00")
(ROOT / "results").mkdir(exist_ok=True)
print(f"=== run {RUN_ID} | config {args.config} | session {args.session} | {len(turns)} turns, {len(probes)} probes ===")

now = start
for i, t in enumerate(turns):
    now = start + datetime.timedelta(minutes=2 * i)          # simulated conversation clock
    reply, info = bot.handle(t["user"], t["turn"], t["text"], now)
    print(f"\n[t{t['turn']} {t['user']}] {t['text']}\n  ({info['intent']}, {info['mode']}) -> {reply}")
    for p in probes:
        if p["after_turn"] == t["turn"]:
            ans, pinfo = bot.handle(p["user"], 1000 + int(p["probe_id"][1:]), p["question"], now, probe=True)
            rec = {"run_id": RUN_ID, "config": args.config, "probe_id": p["probe_id"], "category": p["category"],
                   "session": p["session"], "user": p["user"], "question": p["question"], "expected": p["expected"],
                   "answer": ans, "must_include": p["must_include"], "must_not_include": p["must_not_include"]}
            with open(ROOT / "results/probe_answers.jsonl", "a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            print(f"  [PROBE {p['probe_id']} {p['category']} {p['user']}] {p['question']}\n      -> {ans}")

refl = bot.end_session(now, turns[-1]["turn"])
if refl:
    print("\nReflections written:", json.dumps(refl, indent=1, ensure_ascii=False))
print(f"\n=== done: run {RUN_ID} {args.config} session {args.session} ===")
