"""Rule-based, state-aware NLU: intent + entities. (Approach: rules + dialogue state = 'hybrid'.)"""
import re, datetime
from db import doctors

INTENTS = ["chitchat", "share_info", "kb_question", "book_appointment", "check_slots",
           "confirm", "complaint", "forget", "recall"]

FORGET    = re.compile(r"\bforget\b|\bdelete (my|that|it)\b|\bdon'?t (want|keep) (that|it) stored\b|\bremove my\b", re.I)
CONFIRM   = re.compile(r"^\s*(yes|yeah|yep|sure|confirm|go ahead|please confirm|ok,? (book|confirm))\b", re.I)
COMPLAINT = re.compile(r"not happy|unhappy|complain|disappointed|terrible|worst|deducted", re.I)
RECALL    = re.compile(r"last (time|session|visit)|remind me|did you note|know about me|what time is my|"
                       r"when is my|what did i (book|say|tell)|do you remember", re.I)
BOOK      = re.compile(r"\bi'?d like (a|an|to see|to book)\b|\bfollow[- ]?up with\b|\bsee an? [\w ]{0,15}doctor\b|\bbook\b|\bappointment with\b|\bschedule an? (appointment|visit)\b|\breschedule\b", re.I)
SLOTS     = re.compile(r"\bslots?\b|\bavailab|\bfree (on|slots?)\b|\bopenings?\b", re.I)
FOLLOWUP  = re.compile(r"^\s*(and|what about|how about)\b", re.I)
SHARE     = re.compile(r"\b(i'm|i am|my name is|i have|i've (had|been|decided)|i live|i work|i prefer|"
                       r"i can only|i upgraded|please (note|send my)|my [\w ]{0,25} is (with|in)|allergic to)\b", re.I)
CHIT      = re.compile(r"^\s*(hi|hello|hey|ok|okay|thanks|thank you|haha|great|cool|good (morning|afternoon|evening))\b|\bbye\b", re.I)

def predict_intent(text, state=None):
    """Rules in priority order; the dialogue state resolves context-dependent turns."""
    st, low = state or {}, text.lower().strip()
    if FORGET.search(low):                                   return "forget"
    if CONFIRM.match(low) and (st.get("awaiting_confirmation") or len(low.split()) <= 5):
                                                             return "confirm"
    if COMPLAINT.search(low):                                return "complaint"
    if RECALL.search(low):                                   return "recall"
    if BOOK.search(low):                                     return "book_appointment"
    if SLOTS.search(low):                                    return "check_slots"
    if FOLLOWUP.match(low) and st.get("last_intent") in ("book_appointment", "check_slots"):
                                                             return "check_slots"
    if SHARE.search(low):                                    return "share_info"
    if st.get("pending_clarification"):                      return "kb_question"
    if CHIT.search(low) and "?" not in low:                  return "chitchat"
    return "kb_question"

# ---------------- entities ----------------
WEEKDAYS = ["monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"]
CODE_RE = re.compile(r"\b(?:DOC|APT|LAB|VAC|PKG|ERR|INS|CARE|PRG|CMP)-[A-Z0-9]+\b", re.I)
SPECIALTY = {r"\b(ortho|bone|joint)": "DOC-OR05", r"\b(skin|derma)": "DOC-DM04", r"\b(dental|dentist|teeth|tooth)": "DOC-DN07",
             r"\b(child|kid|pediatric|paediatric)": "DOC-PD03", r"\b(gyn|gynae|gyne)": "DOC-GY06"}
_DOCS = None

def _doctor_patterns():
    global _DOCS
    if _DOCS is None:
        _DOCS = []
        for d in doctors():
            first, last = d["name"].replace("Dr. ", "").split()[:2]
            _DOCS.append((re.compile(rf"\b({d['doctor_code']}|{last}|{first})\b", re.I), d["doctor_code"], d["name"]))
    return _DOCS

def resolve_date(low, session_date):
    """Weekday names -> next occurrence on/after the session date; also 'today' and 'tomorrow'."""
    base = datetime.date.fromisoformat(session_date)
    if "today" in low:
        return base.isoformat()
    if "tomorrow" in low:
        return (base + datetime.timedelta(days=1)).isoformat()
    for i, wd in enumerate(WEEKDAYS):
        if re.search(rf"\b{wd}\b", low):
            return (base + datetime.timedelta(days=(i - base.weekday()) % 7)).isoformat()
    m = re.search(r"\b(\d{1,2})\s*(nov|dec)\w*\b", low)
    if m:
        return datetime.date(2026, 11 if m.group(2) == "nov" else 12, int(m.group(1))).isoformat()
    return None

def extract_entities(text, session_date):
    low, ent = text.lower(), {}
    for pat, code, name in _doctor_patterns():
        if pat.search(text):
            ent["doctor_code"], ent["doctor_name"] = code, name
            break
    else:
        for pat, code in SPECIALTY.items():
            if re.search(pat, low):
                ent["doctor_code"] = code
                break
    d = resolve_date(low, session_date)
    if d:
        ent["date"] = d
    m = re.search(r"\b(\d{1,2})[:.](\d{2})\b", low) or re.search(r"\b(\d{1,2})\s?(am|pm)\b", low)
    if m:
        h = int(m.group(1))
        if m.group(2) in ("am", "pm"):
            h = h % 12 + (12 if m.group(2) == "pm" else 0)
            ent["time"] = f"{h:02d}:00"
        else:
            ent["time"] = f"{h:02d}:{m.group(2)}"
    if re.search(r"new (problem|consultation|issue)|first visit", low):
        ent["appt_type"] = "APT-NEW"
    elif re.search(r"follow[- ]?up", low):
        ent["appt_type"] = "APT-FUP"
    elif re.search(r"teleconsult|video", low):
        ent["appt_type"] = "APT-TEL"
    codes = sorted({c.upper() for c in CODE_RE.findall(text)})
    if codes:
        ent["kb_codes"] = codes
    return ent

def nlu(text, state, session_date):
    return {"intent": predict_intent(text, state), "entities": extract_entities(text, session_date)}
