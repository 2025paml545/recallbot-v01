"""RecallBot dialogue manager (CS2 loop): NLU -> state -> memory write -> policy -> NLG -> history."""
import re, json, copy, time, datetime
from common import log_call, embed, chat
from nlu import nlu, FOLLOWUP
from state import new_state, update_state, prompt_view
from memory import SemanticMemory, EpisodicMemory, rule_importance
from context import ShortTermMemory, build_prompt
from retriever import KBRetriever, DEFAULT_SIZE
from tools import search_kb, get_slots, get_appointments, book_slot
from skills import load_system_prompt, load_skill
from db import DOCTORS, schedule_text

CONFIGS = {
    "full":       dict(history="full",    kb=True,  sem=False, epi=False),
    "trim":       dict(history="trim",    kb=True,  sem=False, epi=False),
    "summary":    dict(history="summary", kb=True,  sem=False, epi=False),
    "no_rag":     dict(history="trim",    kb=False, sem=False, epi=False),
    "hybrid":     dict(history="trim",    kb=True,  sem=False, epi=False),
    "hybrid_sem": dict(history="trim",    kb=True,  sem=True,  epi=False),
    "hybrid_mem": dict(history="trim",    kb=True,  sem=True,  epi=True),
}
SCHEDULES = {d[0]: d[4] for d in DOCTORS}
TYPE_NAMES = {"APT-NEW": "new consultation", "APT-FUP": "follow-up", "APT-TEL": "teleconsultation",
              "APT-PRC": "procedure visit", "APT-VAC": "vaccination visit"}
EMERGENCY = re.compile(r"chest pain|can'?t breathe|difficulty breathing|unconscious|stroke|severe bleeding", re.I)
EMERGENCY_REPLY = ("This sounds like an emergency. Please call 108 for an ambulance or go to the nearest hospital "
                   "emergency department right away. Lotus Health Clinic has no emergency department.")
CLARIFY = {
    "test": "Which test do you mean? Our common tests are LAB-CBC (blood count), LAB-FBS (fasting sugar), "
            "LAB-HBA1C (3-month sugar), LAB-LIPID (cholesterol), LAB-TSH (thyroid) and LAB-LFT (liver).",
    "package": "Which package do you mean: PKG-BASIC, PKG-EXEC or PKG-SENIOR?",
    "vaccine": "Which vaccine do you mean: VAC-FLU (influenza), VAC-HEPB (hepatitis B) or VAC-TDAP (tetanus booster)?",
}
FORGET_FALLBACK = [(r"where i live|address|home", "home_area"), (r"allerg", "allergy"),
                   (r"phone|mobile", "mobile"), (r"insur", "insurer"), (r"language", "sms_language")]

def fmt_date(iso):
    return datetime.date.fromisoformat(iso).strftime("%a %d %b %Y")

class RecallBot:
    def __init__(self, config, session, session_date, run_dir):
        self.config, self.cfg = config, CONFIGS[config]
        self.session, self.session_date, self.run_dir = session, session_date, run_dir
        self.system = load_system_prompt()                 # procedural memory, loaded at run time
        self.skill = load_skill("book_appointment")
        self.kb = KBRetriever(DEFAULT_SIZE) if self.cfg["kb"] else None
        self.sem = SemanticMemory(run_dir) if self.cfg["sem"] else None
        self.epi = EpisodicMemory(run_dir) if self.cfg["epi"] else None
        self.states, self.stm = {}, {}

    def _ctx(self, user, turn):
        return {"config": self.config, "user": user, "session": self.session, "turn": turn}

    def _state(self, user):
        if user not in self.states:
            self.states[user] = new_state(user, self.session, self.session_date)
            self.stm[user] = ShortTermMemory(self.cfg["history"])
        return self.states[user]

    def _write(self, name, rec):
        with open(self.run_dir / name, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False, default=str) + "\n")

    # ------------------------------------------------------------------ main loop
    def handle(self, user, turn, text, now, probe=False):
        st = self._state(user)
        if probe:
            st = copy.deepcopy(st)                    # probe mode: nothing is written back
        stm, ctx = self.stm[user], self._ctx(user, turn)

        t0 = time.time()
        n = nlu(text, st, self.session_date)
        log_call(self.config, user, self.session, turn, "nlu", "rules-v1", 0, 0, 0, t0)
        update_state(st, n, turn)
        intent = n["intent"]
        info = {"intent": intent, "entities": n["entities"], "mode": "llm"}

        # 1) long-term memory write
        changes = []
        if self.sem and not probe:
            facts = self.sem.extract(user, text, ctx, prev_bot=stm.turns[-1][2] if stm.turns else "")
            if intent == "forget" and not any(f.get("op") == "forget" for f in facts):
                for pat, key in FORGET_FALLBACK:
                    if re.search(pat, text, re.I):
                        facts.append({"key": key, "value": None, "op": "forget"}); break
            changes = self.sem.write(user, facts, turn, now.date().isoformat(), ctx)
            info["facts"] = changes
            self._write("extractions.jsonl", {"turn": turn, "user": user, "text": text, "facts": facts, "changes": changes})
            if self.epi:
                for op, key, vals in changes:
                    if op == "forget":
                        info["redacted_episodes"] = self.epi.forget_mentions(user, vals)

        # 2) dialogue policy
        if EMERGENCY.search(text):
            reply, info["mode"] = EMERGENCY_REPLY, "template"
        elif intent == "confirm" and st["awaiting_confirmation"]:
            reply, info["mode"] = self._book(user, st, ctx, now, probe), "template+write"
        elif intent in ("book_appointment", "check_slots"):
            reply, info["mode"] = self._booking_step(st, ctx), "template"
        elif intent == "forget":
            reply, info["mode"] = self._forget_reply(changes, info), "template"
        elif intent == "kb_question" and self._needs_clarification(text, n, st):
            noun = re.search(r"\bthe (test|package|vaccine)\b", text.lower()).group(1)
            reply, info["mode"] = CLARIFY[noun], "clarification"
            st["pending_clarification"] = text
        else:
            reply, rep = self._llm_reply(user, st, stm, text, intent, ctx, now)
            info.update(rep)

        # 3) episodic observation + 4) short-term memory
        if not probe:
            if self.epi and intent != "forget":
                self.epi.add(user, now.isoformat(), self.session, turn, "observation",
                             f"{now:%d %b %Y %H:%M} - patient said: {text}", rule_importance(intent, text), ctx)
            stm.add(turn, text, reply, ctx)
            if self.cfg['history'] == 'summary':
                self._write('summaries.jsonl', {'turn': turn, 'user': user, 'summary': stm.summary})
            self.states[user] = st
        self._write(f"transcript_{self.session}.jsonl", {
            "turn": turn, "user": user, "probe": probe, "text": text, "intent": intent,
            "entities": n["entities"], "state": prompt_view(st), "reply": reply,
            **{k: v for k, v in info.items() if k not in ("intent", "entities")}})
        return reply, info

    # ------------------------------------------------------------------ booking workflow (skill steps)
    def _booking_step(self, st, ctx):
        steps = {x["name"]: x for x in self.skill["steps"]}
        err, s = self.skill["errors"], st["slots"]
        if not s["doctor_code"]:
            return steps["identify_doctor"]["say"]
        name, sched = s["doctor_name"], SCHEDULES[s["doctor_code"]]
        if not s["appt_type"]:
            return steps["appointment_type"]["say"].format(doctor_name=name)
        if not s["date"]:
            return steps["choose_date"]["say"].format(doctor_name=name, schedule=schedule_text(sched))
        dstr = fmt_date(s["date"])
        if datetime.date.fromisoformat(s["date"]).weekday() not in sched:
            s["date"] = None
            return err["not_working_day"].format(doctor_name=name, date_str=dstr, schedule=schedule_text(sched))
        free = get_slots(s["doctor_code"], s["date"], ctx)
        st["offered_slots"] = free
        if not free:
            return err["no_slots"].format(doctor_name=name, date_str=dstr, schedule=schedule_text(sched))
        if not s["time"]:
            return steps["show_slots"]["say"].format(doctor_name=name, date_str=dstr, slots=", ".join(free))
        if s["time"] not in free:
            t, s["time"] = s["time"], None
            return err["slot_taken"].format(time=t, date_str=dstr, slots=", ".join(free))
        st["awaiting_confirmation"] = True             # read-back; the write waits for "yes"
        return steps["confirm"]["say"].format(appt_type_name=TYPE_NAMES[s["appt_type"]], doctor_name=name,
                                              date_str=dstr, time=s["time"])

    def _book(self, user, st, ctx, now, probe):
        steps = {x["name"]: x for x in self.skill["steps"]}
        s = st["slots"]
        patient = next((r["value"] for r in self.sem.active(user) if r["key"] == "name"), "-") if self.sem else "-"
        res = book_slot(user, patient, s["doctor_code"], s["date"], s["time"], s["appt_type"],
                        confirmed=True, ctx=ctx, now_iso=now.isoformat())
        st["awaiting_confirmation"] = False
        dstr = fmt_date(s["date"])
        if not res["ok"]:
            t, s["time"] = s["time"], None
            return self.skill["errors"]["slot_taken"].format(time=t, date_str=dstr,
                                                             slots=", ".join(get_slots(s["doctor_code"], s["date"], ctx)))
        st["last_booking"] = {"booking_id": res["booking_id"], "doctor": s["doctor_name"], "date": s["date"],
                              "time": s["time"], "type": s["appt_type"]}
        reply = steps["book"]["say"].format(appt_type_name=TYPE_NAMES[s["appt_type"]], doctor_name=s["doctor_name"],
                                            date_str=dstr, time=s["time"], booking_id=res["booking_id"])
        if self.epi and not probe:
            self.epi.add(user, now.isoformat(), self.session, ctx["turn"], "event",
                         f"Booked a {TYPE_NAMES[s['appt_type']]} with {s['doctor_name']} on {dstr} at {s['time']} "
                         f"(booking {res['booking_id']}).", 9, ctx)
        st["active_task"] = None
        st["slots"] = {k: None for k in st["slots"]}
        return reply

    # ------------------------------------------------------------------ other handlers
    def _forget_reply(self, changes, info):
        deleted = [(k, v) for op, k, v in changes if op == "forget" and v]
        if not deleted:
            return "Okay. I don't have that stored in my memory, so there is nothing to delete."
        key, vals = deleted[0]
        n_epi = len(info.get("redacted_episodes", []))
        return (f"Done. I have deleted your {key.replace('_', ' ')} from my memory ({len(vals)} stored record(s) "
                f"and {n_epi} related past-event note(s)). Clinic medical records that must be kept by law are not affected.")

    def _needs_clarification(self, text, n, st):
        m = re.search(r"\bthe (test|package|vaccine)\b", text.lower())
        if not m or n["entities"].get("kb_codes") or st.get("pending_clarification"):
            return False
        return m.group(1) not in (st.get("last_kb_query") or "").lower()

    def _llm_reply(self, user, st, stm, text, intent, ctx, now):
        query = text
        if st.get("pending_clarification"):                       # answer to a clarification question
            query, st["pending_clarification"] = st["pending_clarification"] + " " + text, None
        elif FOLLOWUP.match(text) and st.get("last_kb_query"):     # "And if I just don't show up?"
            query = st["last_kb_query"] + " " + text
        kb_hits = search_kb(self.kb, query, ctx, k=4) if (self.kb and intent in ("kb_question", "complaint")) else None
        if intent == "kb_question":
            st["last_kb_query"] = query
        qvec = embed([text], **ctx)[0] if (self.sem or self.epi) else None
        sem = self.sem.retrieve(user, qvec) if self.sem else None
        epi = self.epi.retrieve(user, qvec, now, k=5, raw_recency=True) if self.epi else None
        appts = None
        if re.search(r"appointment|booking|booked|\bbook\b", text, re.I):
            appts = get_appointments(user, ctx)
            st["appointments"] = [f"{a['booking_id']} {a['date']} {a['time']} {a['doctor_name']}" for a in appts]
        summary, hist = stm.view()
        prompt, rep = build_prompt(self.system, text, fmt_date(now.date().isoformat()), prompt_view(st),
                                   kb_hits=kb_hits, sem=sem, epi=epi, appts=appts, summary=summary, history=hist)
        temp, top_p = (0.7, 0.95) if intent == "chitchat" else (0.2, 0.9)
        reply = chat(prompt, system=self.system, call_type="chat", temperature=temp, top_p=top_p,
                     max_tokens=350, retrieved_tokens=rep["retrieved_tokens"], **ctx)
        self._write("contexts.jsonl", {"turn": ctx["turn"], "user": user, "query": query, **rep})
        return reply, {"kb_ids": rep["kb_ids"], "sem_ids": rep["sem_ids"], "epi_ids": rep["epi_ids"],
                       "cut": rep["cut"], "prompt_tokens_local": rep["total"]}

    def end_session(self, now, last_turn):
        """Write reflections for every user of this session (hybrid_mem only)."""
        out = {}
        if self.epi:
            for user in self.states:
                out[user] = self.epi.reflect(user, self.session, now.isoformat(), self._ctx(user, last_turn))
        return out
