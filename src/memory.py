"""Long-term memory, all on disk: semantic (fact notebook) and episodic (memory stream + reflection)."""
import json, re, time, datetime
import numpy as np
from common import embed, chat, parse_json, log_call

def _load(path, default):
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else default

def _save(path, obj):
    path.write_text(json.dumps(obj, indent=1, ensure_ascii=False), encoding="utf-8")

class VectorStore:
    """Small persistent flat index: ids + L2-normalised 384-d vectors in an .npz file."""
    def __init__(self, path):
        self.path = path
        if path.exists():
            d = np.load(path)
            self.ids, self.vecs = [str(x) for x in d["ids"]], d["vecs"].astype("float32")
        else:
            self.ids, self.vecs = [], np.zeros((0, 384), dtype="float32")

    def save(self):
        np.savez(self.path, ids=np.array(self.ids, dtype=str), vecs=self.vecs)

    def add(self, id_, vec):
        self.ids.append(id_)
        self.vecs = np.vstack([self.vecs, np.asarray(vec, dtype="float32")[None, :]])
        self.save()

    def delete(self, ids):
        ids = set(ids)
        keep = [i for i, x in enumerate(self.ids) if x not in ids]
        self.ids, self.vecs = [self.ids[i] for i in keep], self.vecs[keep]
        self.save()

    def sims(self, qvec, ids):
        pos = {x: i for i, x in enumerate(self.ids)}
        idx = [pos[i] for i in ids]
        return self.vecs[idx] @ qvec if idx else np.zeros(0)

def _next_id(prefix, items):
    return f"{prefix}-{1 + max([int(x['id'].split('-')[1]) for x in items] or [0])}"

# ============================ semantic memory ============================
EXTRACT_PROMPT = """You update the fact notebook of a clinic assistant for ONE patient.
From the USER MESSAGE extract durable facts about this patient: identity, health conditions, allergies,
preferences, constraints, insurance, membership, family members, home area, communication preferences.
Use one of these keys when it fits: name, patient_id, health_concern, health_condition, allergy,
preferred_day, preferred_time, insurer, membership, home_area, sms_language, father, mother, spouse,
child, employer, mobile. Otherwise make a short snake_case key.
op is "add" for a new fact, "update" when the message changes a value in EXISTING FACTS, and "forget"
when the patient asks you to forget or delete something (value null, key = the existing key to delete).
Questions, greetings, thanks, small talk, complaints and booking requests contain no facts: return {{"facts": []}}.
Never invent facts.
If the USER MESSAGE only answers the assistant's previous question about a clinic service (which test, package, vaccine, doctor, slot or time), it is not a patient fact: return {{"facts": []}}.
Keep useful details in the value, for example father: "Ramesh, age 64".
Return only JSON: {{"facts": [{{"key": "...", "value": "...", "op": "add"}}]}}

EXISTING FACTS: {existing}
ASSISTANT'S PREVIOUS MESSAGE: {prev_bot}
USER MESSAGE: {message}"""

KEY_SYNONYMS = {"address": "home_area", "location": "home_area", "home": "home_area", "residence": "home_area",
                "area": "home_area", "language": "sms_language", "reminder_language": "sms_language"}

class SemanticMemory:
    def __init__(self, run_dir):
        self.file = run_dir / "semantic.json"
        self.records = _load(self.file, [])
        self.index = VectorStore(run_dir / "semantic_index.npz")

    def active(self, user):
        return [r for r in self.records if r["user"] == user and r["status"] == "active"]

    def extract(self, user, text, ctx, prev_bot=""):
        existing = "; ".join(f"{r['key']}={r['value']}" for r in self.active(user)) or "none"
        out = chat(EXTRACT_PROMPT.format(existing=existing, message=text, prev_bot=prev_bot or "(none)"), call_type="extract",
                   temperature=0, max_tokens=200, json_mode=True, **ctx)
        facts = (parse_json(out, {}) or {}).get("facts", [])
        return [f for f in facts if isinstance(f, dict) and f.get("key")]

    def write(self, user, facts, turn, date, ctx):
        """add -> new active record; update -> old record marked superseded; forget -> deleted from store + index."""
        changes = []
        for f in facts:
            key = re.sub(r"[^a-z0-9_]", "_", str(f["key"]).lower()).strip("_")
            op, value = f.get("op", "add"), f.get("value")
            if op == "forget":
                changes.append(("forget", key, self.forget(user, key)))
                continue
            if value in (None, ""):
                continue
            value = str(value)
            old = [r for r in self.active(user) if r["key"] == key]
            if old and old[-1]["value"].lower() == value.lower():
                continue
            new_id = _next_id("SEM", self.records)
            for r in old:
                r["status"], r["superseded_by"] = "superseded", new_id
            self.records.append({"id": new_id, "user": user, "key": key, "value": value,
                                 "source_turn": turn, "date": date, "status": "active"})
            self.index.add(new_id, embed([f"{key}: {value}"], **ctx)[0])
            changes.append(("update" if old else "add", key, value))
        _save(self.file, self.records)
        return changes

    def forget(self, user, key):
        keys = {key, KEY_SYNONYMS.get(key, key)}
        gone = [r for r in self.records if r["user"] == user and r["key"] in keys]
        if gone:
            self.records = [r for r in self.records if r not in gone]
            self.index.delete([r["id"] for r in gone])
            _save(self.file, self.records)
        return [r["value"] for r in gone]

    def retrieve(self, user, qvec, k=12):
        """All active facts of THIS user if few; otherwise the top-k by cosine similarity."""
        act = self.active(user)
        if len(act) <= k:
            return act
        sims = self.index.sims(qvec, [r["id"] for r in act])
        return [act[i] for i in np.argsort(-sims)[:k]]

# ============================ episodic memory ============================
def rule_importance(intent, text):
    """Rule-based importance 1-10 (CS5 / FAQ 6): bookings, complaints, decisions high; small talk low."""
    low = text.lower()
    if intent == "complaint":
        return 8
    if re.search(r"\bdecided?\b", low):
        return 8
    if intent == "share_info":
        return 5
    if intent in ("book_appointment", "check_slots", "confirm"):
        return 4
    if intent in ("kb_question", "recall"):
        return 3
    return 1

REFLECT_PROMPT = """Below are the most important things one patient said or did in a session with RecallBot,
the front-desk assistant of a clinic. Write 1 to 3 short, high-level insights that will help serve this
patient next time (needs, plans, open issues, preferences). Use only the events given; mention event IDs.
Return only JSON: {{"insights": ["..."]}}

EVENTS:
{events}"""

class EpisodicMemory:
    DECAY = 0.995                     # recency = 0.995 ** hours since the event (Generative Agents)

    def __init__(self, run_dir):
        self.file = run_dir / "episodic.json"
        self.entries = _load(self.file, [])
        self.index = VectorStore(run_dir / "episodic_index.npz")

    def add(self, user, ts, session, turn, kind, text, importance, ctx):
        start = time.time()
        log_call(ctx["config"], user, ctx["session"], ctx["turn"], "importance", "rule-v1", 0, 0, 0, start)
        eid = _next_id("EPI", self.entries)
        self.entries.append({"id": eid, "user": user, "ts": ts, "session": session, "turn": turn,
                             "kind": kind, "text": text, "importance": importance})
        self.index.add(eid, embed([text], **ctx)[0])
        _save(self.file, self.entries)
        return eid

    def scored(self, user, qvec, now, weights=(1.0, 1.0, 1.0), raw_recency=False):
        """Score every entry of THIS user: a*recency + b*importance + c*relevance (each min-max normalised)."""
        cands = [e for e in self.entries if e["user"] == user]
        if not cands:
            return []
        hours = np.array([max((now - datetime.datetime.fromisoformat(e["ts"])).total_seconds() / 3600, 0) for e in cands])
        rec = self.DECAY ** hours
        imp = np.array([e["importance"] / 10 for e in cands])
        rel = self.index.sims(qvec, [e["id"] for e in cands])
        mm = lambda x: (x - x.min()) / (x.max() - x.min()) if x.max() > x.min() else np.ones_like(x)
        a, b, c = weights
        score = a * (rec if raw_recency else mm(rec)) + b * mm(imp) + c * mm(rel)
        out = [dict(e, score=round(float(s), 3), recency=round(float(r), 3), relevance=round(float(v), 3))
               for e, s, r, v in zip(cands, score, rec, rel)]
        return sorted(out, key=lambda x: -x["score"])

    def retrieve(self, user, qvec, now, k=5, weights=(1.0, 1.0, 1.0), raw_recency=False):
        return self.scored(user, qvec, now, weights, raw_recency)[:k]

    def reflect(self, user, session, ts, ctx):
        items = sorted([e for e in self.entries if e["user"] == user and e["session"] == session
                        and e["kind"] != "reflection"], key=lambda e: -e["importance"])[:12]
        if not items:
            return []
        events = "\n".join(f"- [{e['id']}] (importance {e['importance']}) {e['text']}" for e in items)
        out = chat(REFLECT_PROMPT.format(events=events), call_type="reflect", temperature=0.2,
                   max_tokens=250, json_mode=True, **ctx)
        insights = [str(x) for x in (parse_json(out, {}) or {}).get("insights", [])][:3]
        for ins in insights:
            self.add(user, ts, session, ctx["turn"], "reflection", f"Reflection: {ins}", 8, ctx)
        return insights

    def forget_mentions(self, user, values):
        """Remove episodes AND reflections of this user that mention a forgotten value."""
        vals = [v.lower() for v in values if v]
        gone = [e for e in self.entries if e["user"] == user and any(v in e["text"].lower() for v in vals)]
        if gone:
            self.entries = [e for e in self.entries if e not in gone]
            self.index.delete([e["id"] for e in gone])
            _save(self.file, self.entries)
        return [e["id"] for e in gone]
