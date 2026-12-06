"""Tools used by the dialogue manager. Every call is logged as call_type 'tool' with 0 tokens."""
import time
from common import log_call
from db import connect
from retriever import TODAY

def _log(name, ctx, start):
    log_call(ctx.get("config", "-"), ctx.get("user", "-"), ctx.get("session", "-"), ctx.get("turn", 0),
             "tool", f"tool:{name}", 0, 0, 0, start)

def search_kb(retriever, query, ctx, k=4, as_of=TODAY):
    """Tool 1 - knowledge-base search with our own hybrid (dense + BM25 + RRF) retrieval."""
    start = time.time()
    emb_log = {key: ctx[key] for key in ("config", "user", "session", "turn") if key in ctx}
    hits = retriever.search(query, method="hybrid", k=k, as_of=as_of, log=emb_log)
    _log("search_kb", ctx, start)
    return hits

def get_slots(doctor_code, date, ctx):
    """Tool 2 - database read: free slots of a doctor on a date."""
    start = time.time()
    con = connect()
    rows = [r["time"] for r in con.execute(
        "SELECT time FROM slots WHERE doctor_code=? AND date=? AND status='free' ORDER BY time",
        (doctor_code, date))]
    con.close()
    _log("get_slots", ctx, start)
    return rows

def get_appointments(user_id, ctx):
    """Tool 3 - database read: upcoming appointments of THIS user only (multi-user isolation)."""
    start = time.time()
    con = connect()
    rows = [dict(r) for r in con.execute(
        "SELECT a.*, d.name AS doctor_name FROM appointments a JOIN doctors d USING(doctor_code) "
        "WHERE a.user_id=? AND a.status='booked' ORDER BY a.date, a.time", (user_id,))]
    con.close()
    _log("get_appointments", ctx, start)
    return rows

def book_slot(user_id, patient_name, doctor_code, date, time_, appt_type, confirmed, ctx, now_iso):
    """Tool 4 - database WRITE. Refuses to run unless the user has confirmed the read-back."""
    if not confirmed:
        raise PermissionError("book_slot called without user confirmation")
    start = time.time()
    con = connect()
    row = con.execute("SELECT slot_id FROM slots WHERE doctor_code=? AND date=? AND time=? AND status='free'",
                      (doctor_code, date, time_)).fetchone()
    if row is None:
        con.close(); _log("book_slot", ctx, start)
        return {"ok": False, "error": "slot_taken"}
    n = con.execute("SELECT COUNT(*) FROM appointments").fetchone()[0]
    booking_id = f"BK-{260401 + n}"
    con.execute("UPDATE slots SET status='booked' WHERE slot_id=?", (row["slot_id"],))
    con.execute("INSERT INTO appointments VALUES (?,?,?,?,?,?,?,?,?)",
                (booking_id, user_id, patient_name, doctor_code, date, time_, appt_type, "booked", now_iso))
    con.commit(); con.close()
    _log("book_slot", ctx, start)
    return {"ok": True, "booking_id": booking_id}
