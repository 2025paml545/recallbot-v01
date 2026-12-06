"""Own Reciprocal Rank Fusion."""
from collections import defaultdict

def rrf(rankings, k=60):
    """rankings: list of ranked lists of ids (best first).
    Returns [(id, score), ...] sorted by fused score; score = sum over lists of 1/(k + rank)."""
    scores = defaultdict(float)
    for ranking in rankings:
        for rank, item in enumerate(ranking, start=1):
            scores[item] += 1.0 / (k + rank)
    return sorted(scores.items(), key=lambda x: (-round(x[1], 12), str(x[0])))
