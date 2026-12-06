"""3(c)/3(d): after a restart, show that the forgotten fact is gone from store, index, episodes and reflections."""
import json
import numpy as np
from common import ROOT
M = ROOT / "memory"
sem = json.load(open(M / "semantic.json", encoding="utf-8"))
epi = json.load(open(M / "episodic.json", encoding="utf-8"))
sidx = [str(x) for x in np.load(M / "semantic_index.npz")["ids"]]
eidx = [str(x) for x in np.load(M / "episodic_index.npz")["ids"]]
print("semantic records:", len(sem), "| semantic index vectors:", len(sidx))
print("episodic entries:", len(epi), "| episodic index vectors:", len(eidx),
      "| reflections:", sum(e["kind"] == "reflection" for e in epi))
print("home_area records:", [r for r in sem if r["key"] == "home_area"])
print("'kondapur' in any semantic value:", any("kondapur" in r["value"].lower() for r in sem))
print("'kondapur' in any episode/reflection:", [e["id"] for e in epi if "kondapur" in e["text"].lower()])
ids = sorted(int(r["id"].split("-")[1]) for r in sem)
print("missing SEM ids (deleted):", [f"SEM-{i}" for i in range(1, max(ids) + 1) if i not in ids])
print("index ids == record ids:", sorted(sidx) == sorted(r["id"] for r in sem),
      "| episodic index ids == entry ids:", sorted(eidx) == sorted(e["id"] for e in epi))
print("U1 reflections:", [e["text"][:120] for e in epi if e["kind"] == "reflection" and e["user"] == "U1"])
