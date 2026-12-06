"""Short live demo for the video: hybrid_mem, each part a separate process.
Usage: RUN_ID=d01 python src/demo.py --part A --reset   then --part B   then --part C"""
import argparse, os, json, shutil, datetime
from common import ROOT
import db

ap = argparse.ArgumentParser()
ap.add_argument("--part", required=True, choices=["A", "B", "C"])
ap.add_argument("--reset", action="store_true")
args = ap.parse_args()
run_dir = ROOT / "runs" / "demo"
if args.reset:
    shutil.rmtree(run_dir, ignore_errors=True)
run_dir.mkdir(parents=True, exist_ok=True)
db.DB_FILE = run_dir / "clinic.db"
if args.reset or not db.DB_FILE.exists():
    db.init_db()
from dialogue_manager import RecallBot

SCRIPT = {
 "A": ("2026-11-23", ["Hi, I'm Priya Sharma and my patient ID is LHC-P204871.",
                      "Also, please note that I am allergic to penicillin.",
                      "I live in Kondapur.",
                      "I want to book an appointment with Dr. Kulkarni for my knee.",
                      "It's a new problem. What slots does he have on Saturday?",
                      "Book the 10:00 slot on Saturday.",
                      "Yes, please confirm it.",
                      "By the way, the portal showed ERR-305 but the money was still deducted. I'm not happy about this."]),
 "B": ("2026-11-25", ["What am I allergic to?",
                      "What problem did I report last time?",
                      "Please forget where I live, I don't want that stored."]),
 "C": ("2026-11-26", ["Where do I live?",
                      "What happens if I cancel less than 24 hours before the appointment?"]),
}
date, turns = SCRIPT[args.part]
sem_file = run_dir / "semantic.json"
keys = [r["key"] for r in json.load(open(sem_file)) if r["status"] == "active"] if sem_file.exists() else []
print(f"=== NEW PROCESS  pid={os.getpid()}  |  part {args.part}  |  facts on disk at start: {keys or 'none'} ===")
bot = RecallBot("hybrid_mem", args.part, date, run_dir)
start = datetime.datetime.fromisoformat(f"{date}T10:00:00")
base = {"A": 1, "B": 101, "C": 201}[args.part]
for i, text in enumerate(turns):
    now = start + datetime.timedelta(minutes=2 * i)
    reply, info = bot.handle("U1", base + i, text, now)
    print(f"\nPatient : {text}\nRecallBot [{info['intent']}, {info['mode']}]: {reply}")
if args.part == "A":
    bot.end_session(now, base + len(turns) - 1)
    print("\n(end of session: reflection written to episodic memory on disk)")
