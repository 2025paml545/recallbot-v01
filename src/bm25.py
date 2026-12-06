"""Own BM25 implementation (no rank_bm25)."""
import math, re
from collections import Counter

STOP = set("""a an the is are am be was were to of in on at for with and or what which who when where
how will would should can could do does did i me my you your we our it its this that there if from by as
any not no yes so up about into out than then them they he she his her""".split())

def tokenize(text):
    """Lowercase word tokens; a code like 'err-305' is kept whole AND split into its parts."""
    out = []
    for tok in re.findall(r"[a-z0-9]+(?:-[a-z0-9]+)*", (text or "").lower()):
        if tok in STOP:
            continue
        out.append(tok)
        if "-" in tok:
            out.extend(p for p in tok.split("-") if p and p not in STOP)
    return out

def idf(N, df, mode="lucene"):
    if mode == "lucene":      # ln((N - df + 0.5)/(df + 0.5) + 1), never negative
        return math.log((N - df + 0.5) / (df + 0.5) + 1)
    if mode == "classic":     # Robertson-Sparck Jones
        return math.log((N - df + 0.5) / (df + 0.5))
    if mode == "plain":       # ln(N/df)
        return math.log(N / df)
    raise ValueError(mode)

def term_score(tf, dl, avgdl, idf_value, k1=1.5, b=0.75):
    """BM25 contribution of one query term to one document."""
    return idf_value * tf * (k1 + 1) / (tf + k1 * (1 - b + b * dl / avgdl))

class BM25:
    def __init__(self, docs_tokens, k1=1.5, b=0.75, idf_mode="lucene"):
        self.k1, self.b, self.idf_mode = k1, b, idf_mode
        self.tf = [Counter(d) for d in docs_tokens]
        self.dl = [len(d) for d in docs_tokens]
        self.N = len(docs_tokens)
        self.avgdl = sum(self.dl) / max(self.N, 1)
        self.df = Counter(t for d in self.tf for t in d)

    def score(self, q_tokens, i):
        s = 0.0
        for t in set(q_tokens):
            if t in self.tf[i]:
                s += term_score(self.tf[i][t], self.dl[i], self.avgdl,
                                idf(self.N, self.df[t], self.idf_mode), self.k1, self.b)
        return s

    def scores(self, q_tokens):
        return [self.score(q_tokens, i) for i in range(self.N)]

    def rank(self, query, top_n=None):
        """Return [(doc_index, score), ...] sorted by score, highest first."""
        sc = self.scores(tokenize(query))
        order = sorted(range(self.N), key=lambda i: -sc[i])
        return [(i, sc[i]) for i in order[:top_n]]
