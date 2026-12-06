"""Task 5(b): vectors after one year and memory for flat and HNSW (CS3 per-vector formula)."""
import json
from common import ROOT
D, M, USERS = 384, 16, 5000
kb = sum(1 for _ in open(ROOT / "index/kb_256_meta.jsonl"))
sem = json.load(open(ROOT / "memory/semantic.json")); epi = json.load(open(ROOT / "memory/episodic.json"))
per_conv = len(sem) + len(epi)                       # vectors written by one 46-turn test conversation (r13)
N = kb + USERS * 365 * per_conv
flat_b, hnsw_b = D * 4, D * 4 + 2 * M * 4
gb = lambda n, b: n * b / 1e9
print(f"KB vectors {kb} | memory vectors per conversation {per_conv} (semantic {len(sem)}, episodic {len(epi)})")
print(f"vectors after 1 year: {kb} + {USERS} x 365 x {per_conv} = {N:,}")
print(f"flat float32 : {flat_b} B/vector -> {gb(N, flat_b):.1f} GB")
print(f"HNSW M={M}   : {hnsw_b} B/vector -> {gb(N, hnsw_b):.1f} GB (graph overhead {2*M*4/flat_b:.1%}); "
      f"budget 1.2-1.5x raw -> {1.2*gb(N, flat_b):.0f}-{1.5*gb(N, flat_b):.0f} GB")
per_user = 365 * per_conv
print(f"per user per year (twist A: memory is always filtered by user): {per_user:,} vectors -> "
      f"flat {gb(per_user, flat_b)*1000:.1f} MB")
