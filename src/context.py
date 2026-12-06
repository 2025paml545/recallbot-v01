"""Short-term memory strategies (full / trim / summary) and context assembly within the token budget."""
import json
from common import count_tokens, chat, CONTEXT_WINDOW, REPLY_RESERVE, TRIM_K

TOOLS_TEXT = ("TOOLS (run by the dialogue manager; their results appear below): search_kb(query) = hybrid "
              "knowledge-base search; get_slots(doctor, date) = free slots (database read); "
              "get_appointments(patient) = this patient's bookings (database read); book_slot(...) = "
              "database write, only after the patient confirms.")

SUMMARY_PROMPT = """Update the running summary of a conversation between RecallBot (a clinic front-desk assistant) and a patient.
Keep every fact the patient stated (name, IDs, preferences, allergies, insurance, membership, home area, reminder
language, family) with its latest value, plus bookings, complaints and decisions. Drop small talk.
At most 120 words, plain sentences.

CURRENT SUMMARY: {summary}
NEW EXCHANGE:
Patient: {user}
RecallBot: {bot}

UPDATED SUMMARY:"""

class ShortTermMemory:
    def __init__(self, strategy, k=TRIM_K):
        self.strategy, self.k, self.turns, self.summary = strategy, k, [], ""

    def add(self, turn, user_text, bot_text, ctx):
        self.turns.append((turn, user_text, bot_text))
        if self.strategy == "summary":
            self.summary = chat(SUMMARY_PROMPT.format(summary=self.summary or "(empty)", user=user_text, bot=bot_text),
                                call_type="summary", temperature=0, max_tokens=220, **ctx)

    def view(self):
        """Returns (summary text, list of (turn, user, bot)) to place in the prompt."""
        if self.strategy == "full":
            return "", list(self.turns)
        if self.strategy == "trim":
            return "", self.turns[-self.k:]
        return self.summary, self.turns[-2:]

def _turns_text(turns):
    return "\n".join(f"(t{t}) Patient: {u}\n(t{t}) RecallBot: {b}" for t, u, b in turns)

def build_prompt(system, message, today, state_view, kb_hits=None, sem=None, epi=None,
                 appts=None, summary="", history=()):
    """Assemble the prompt; drop history (oldest first) then KB chunks (lowest first) if over budget."""
    budget = CONTEXT_WINDOW - REPLY_RESERVE
    cut = []
    sec = {}
    sec["tools"] = TOOLS_TEXT
    if sem is not None:
        sec["profile"] = "PATIENT PROFILE (semantic memory):\n" + ("\n".join(
            f"[{r['id']}] {r['key']}: {r['value']} (said at turn {r['source_turn']})" for r in sem) or "(no facts stored)")
    if epi is not None:
        sec["events"] = "PAST EVENTS (episodic memory, most relevant first):\n" + ("\n".join(
            f"[{e['id']}] {e['ts'][:16].replace('T', ' ')} (importance {e['importance']}): {e['text']}" for e in epi) or "(none)")
    if appts is not None:
        sec["appointments"] = "APPOINTMENTS OF THIS PATIENT (database):\n" + ("\n".join(
            f"[{a['booking_id']}] {a['date']} {a['time']} {a['doctor_name']} ({a['appt_type']})" for a in appts) or "(none)")
    if summary:
        sec["summary"] = "CONVERSATION SUMMARY:\n" + summary
    sec["state"] = "DIALOGUE STATE: " + json.dumps(state_view, ensure_ascii=False)
    kb_hits = list(kb_hits or [])
    sec["current"] = (f"CURRENT MESSAGE (today is {today}): {message}\n"
                      "Reply as RecallBot, following the grounding rules and citing [IDs].")
    history = list(history)

    def render():
        s = dict(sec)
        if kb_hits:
            s["knowledge"] = "RETRIEVED KNOWLEDGE:\n" + "\n\n".join(
                f"[{h['chunk_id']}] ({h['title']} {h['version']} | {h['section']})\n{h['text']}" for h in kb_hits)
        if history:
            s["history"] = "RECENT CONVERSATION:\n" + _turns_text(history)
        order = ["tools", "profile", "events", "appointments", "summary", "history", "state", "knowledge", "current"]
        return s, "\n\n".join(s[k] for k in order if k in s)

    s, prompt = render()
    while count_tokens(system) + count_tokens(prompt) > budget and history:
        cut.append(f"history t{history[0][0]}"); history.pop(0); s, prompt = render()
    while count_tokens(system) + count_tokens(prompt) > budget and kb_hits:
        cut.append(f"kb {kb_hits[-1]['chunk_id']}"); kb_hits.pop(); s, prompt = render()

    tokens = {"system": count_tokens(system), **{k: count_tokens(v) for k, v in s.items()}}
    retrieved = sum(tokens.get(k, 0) for k in ("knowledge", "profile", "events"))
    return prompt, {"tokens": tokens, "total": sum(tokens.values()), "budget": budget,
                    "retrieved_tokens": retrieved, "cut": cut,
                    "kb_ids": [h["chunk_id"] for h in kb_hits],
                    "sem_ids": [r["id"] for r in (sem or [])], "epi_ids": [e["id"] for e in (epi or [])]}
