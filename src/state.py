"""Dialogue state tracker. The state is short-term, model-native memory: it is written into every prompt."""
from db import DOCTORS

DOCTOR_NAMES = {d[0]: d[1] for d in DOCTORS}
SLOT_KEYS = ("doctor_code", "appt_type", "date", "time")     # order matters: a new date clears the time

def new_state(user, session, session_date):
    return {"user": user, "session": session, "session_date": session_date, "turn": 0,
            "last_intent": None, "active_task": None,
            "slots": {"doctor_code": None, "doctor_name": None, "appt_type": None, "date": None, "time": None},
            "awaiting_confirmation": False, "pending_clarification": None,
            "last_kb_query": None, "offered_slots": [], "last_booking": None, "appointments": None}

def update_state(state, nlu_out, turn):
    intent, ent = nlu_out["intent"], nlu_out["entities"]
    state["turn"] = turn
    if intent in ("book_appointment", "check_slots"):
        state["active_task"] = "book_appointment"
        s = state["slots"]
        for k in SLOT_KEYS:
            if ent.get(k):
                if k in ("doctor_code", "date") and s[k] != ent[k]:
                    s["time"] = None
                s[k] = ent[k]
        if s["doctor_code"]:
            s["doctor_name"] = DOCTOR_NAMES[s["doctor_code"]]
        state["awaiting_confirmation"] = False
    state["last_intent"] = intent
    return state

def prompt_view(state):
    """The part of the state written into the prompt (only filled fields)."""
    view = {k: state[k] for k in ("active_task", "awaiting_confirmation", "pending_clarification",
                                  "last_kb_query", "last_booking", "appointments") if state.get(k)}
    slots = {k: v for k, v in state["slots"].items() if v}
    if slots:
        view["slots"] = slots
    return view
