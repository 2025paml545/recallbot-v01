"""Task 3(d): compare episodic retrieval weightings on the E probes, using the memory after Session B."""
import json, datetime
from common import ROOT, embed
from memory import EpisodicMemory

mem = EpisodicMemory(ROOT / "memory")
now = datetime.datetime(2026, 11, 25, 11, 28)          # time of the Session B probes (after turn 40)
probes = {p["probe_id"]: p for p in json.load(open(ROOT / "data/probes.json", encoding="utf-8"))}
GOLD = {"P14": lambda e: e["kind"] == "event" and "Booked" in e["text"],
        "P15": lambda e: e["session"] == "A" and "ERR-305" in e["text"],
        "P16": lambda e: e["session"] == "A" and "decided" in e["text"].lower()}
SETTINGS = {"W1 (1,1,1) min-max recency [r08]": dict(weights=(1, 1, 1), raw_recency=False),
            "W2 (0.5,1,2) relevance-heavy":      dict(weights=(0.5, 1, 2), raw_recency=False),
            "W3 (1,1,1) raw recency":            dict(weights=(1, 1, 1), raw_recency=True)}
for pid in ("P14", "P15", "P16"):
    q = probes[pid]["question"]
    qv = embed([q], config="hybrid_mem", user="U1", session="B", turn=1000 + int(pid[1:]))[0]
    print(f"\n=== {pid}: {q}")
    for name, kw in SETTINGS.items():
        ranked = mem.scored("U1", qv, now, **kw)
        ranks = [i + 1 for i, e in enumerate(ranked) if GOLD[pid](e)]
        print(f"  {name:36s} gold rank = {ranks[0] if ranks else '-'}")
        for e in ranked[:3]:
            print(f"     {e['id']:7s} s{e['session']} t{e['turn']:>2} score {e['score']:.3f} rec {e['recency']:.3f} "
                  f"imp {e['importance']} rel {e['relevance']:.3f} | {e['text'][:70]}")
