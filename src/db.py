"""SQLite back-end for the clinic: doctors, slots and appointments."""
import sqlite3, datetime, random
from common import ROOT

DB_FILE = ROOT / "db" / "clinic.db"
START, END = datetime.date(2026, 11, 23), datetime.date(2026, 12, 31)
DAYS = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]

# code, name, specialty, dept, {weekday: (start, end)}   weekday 0 = Monday (schedules from KB-02)
DOCTORS = [
    ("DOC-GP01", "Dr. Meera Rao", "General Physician", "GEN", {d: ("09:00", "13:00") for d in range(7)}),
    ("DOC-GP02", "Dr. Vikram Shetty", "General Physician", "GEN", {d: ("16:00", "20:00") for d in range(5)}),
    ("DOC-PD03", "Dr. Kavya Iyer", "Pediatrician", "PED",
     {0: ("10:00", "14:00"), 2: ("10:00", "14:00"), 4: ("10:00", "14:00"), 5: ("10:00", "13:00")}),
    ("DOC-DM04", "Dr. Arjun Menon", "Dermatologist", "DRM",
     {1: ("15:00", "19:00"), 3: ("15:00", "19:00"), 5: ("15:00", "19:00")}),
    ("DOC-OR05", "Dr. Sanjay Kulkarni", "Orthopedician", "ORT",
     {0: ("11:00", "15:00"), 3: ("11:00", "15:00"), 5: ("09:00", "12:00")}),
    ("DOC-GY06", "Dr. Fatima Shaikh", "Gynecologist", "GYN",
     {1: ("09:00", "13:00"), 2: ("09:00", "13:00"), 4: ("09:00", "13:00")}),
    ("DOC-DN07", "Dr. Rohan Das", "Dentist", "DEN", {d: ("14:00", "18:00") for d in range(6)}),
]

def schedule_text(sched):
    return ", ".join(f"{DAYS[d]} {s}-{e}" for d, (s, e) in sorted(sched.items()))

def connect():
    con = sqlite3.connect(DB_FILE)
    con.row_factory = sqlite3.Row
    return con

def init_db(seed=7):
    """Create a fresh database (used at the start of every Session A run)."""
    DB_FILE.parent.mkdir(exist_ok=True)
    if DB_FILE.exists():
        DB_FILE.unlink()
    con = connect()
    con.executescript("""
    CREATE TABLE doctors(doctor_code TEXT PRIMARY KEY, name TEXT, specialty TEXT, dept TEXT, schedule TEXT);
    CREATE TABLE slots(slot_id INTEGER PRIMARY KEY, doctor_code TEXT, date TEXT, time TEXT, status TEXT);
    CREATE TABLE appointments(booking_id TEXT PRIMARY KEY, user_id TEXT, patient_name TEXT, doctor_code TEXT,
                              date TEXT, time TEXT, appt_type TEXT, status TEXT, created_at TEXT);
    """)
    rng = random.Random(seed)
    for code, name, spec, dept, sched in DOCTORS:
        con.execute("INSERT INTO doctors VALUES (?,?,?,?,?)", (code, name, spec, dept, schedule_text(sched)))
        d = START
        while d <= END:
            if d.weekday() in sched:
                s, e = sched[d.weekday()]
                t = datetime.datetime.combine(d, datetime.time.fromisoformat(s))
                end = datetime.datetime.combine(d, datetime.time.fromisoformat(e))
                while t < end:
                    status = "booked" if rng.random() < 0.35 else "free"
                    con.execute("INSERT INTO slots(doctor_code,date,time,status) VALUES (?,?,?,?)",
                                (code, d.isoformat(), t.strftime("%H:%M"), status))
                    t += datetime.timedelta(minutes=30)
            d += datetime.timedelta(days=1)
    # the slot chosen in the scripted conversation (turn 19) must be free
    con.execute("UPDATE slots SET status='free' WHERE doctor_code='DOC-OR05' AND date='2026-11-28' AND time='10:00'")
    con.commit()
    con.close()

def doctors():
    con = connect()
    rows = [dict(r) for r in con.execute("SELECT * FROM doctors")]
    con.close()
    return rows

if __name__ == "__main__":
    init_db()
    con = connect()
    print("doctors:", con.execute("SELECT COUNT(*) FROM doctors").fetchone()[0],
          "| slots:", con.execute("SELECT COUNT(*) FROM slots").fetchone()[0],
          "| free:", con.execute("SELECT COUNT(*) FROM slots WHERE status='free'").fetchone()[0])
