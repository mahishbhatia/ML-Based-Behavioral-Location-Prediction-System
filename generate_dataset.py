"""
============================================================
  DATASET GENERATOR v2 — FIXED
  Campus Location & Availability Prediction Service

  KEY FIXES over v1:
  1. Behaviour-driven location frequencies massively increased
     Old: library-goer goes to library ~15% of free slots
     New: library-goer goes to library ~60% of free slots
     This gives the model enough signal to learn individual
     patterns instead of defaulting to canteen/hostel.

  2. Free slot logic is now per-student-behaviour, not noise
     Before: base location was always hostel for free slots,
     then noise MAYBE changed it. Hostel dominated.
     Now: free slot location is DECIDED by behaviour first,
     hostel is only the fallback.

  3. Each behaviour trait has a dedicated probability profile
     across ALL slot types — not just 1-2 specific indices.

  4. Structured free slot decision tree per student personality.
============================================================
"""

import csv
import random
from datetime import date, timedelta

random.seed(42)

# ─── CONFIG ───────────────────────────────────────────────
START_DATE = date(2024, 7, 1)
WEEKS      = 12
TIME_SLOTS = [f"{h:02d}:00-{h+1:02d}:00" for h in range(8, 17)]

IT_SUBJECTS = [
    "Data Structures", "Algorithms", "DBMS", "Operating Systems",
    "Computer Networks", "Software Engineering", "Web Technologies",
    "Python Programming", "Java Programming", "Machine Learning Basics",
    "Cloud Computing", "Cybersecurity Fundamentals"
]
IT_LABS = ["DS Lab", "DBMS Lab", "Networks Lab", "Web Dev Lab", "Programming Lab"]

# ─── MENTORS ──────────────────────────────────────────────
mentors = [
    {"id":"M01","name":"Dr. K.C Tripathi",   "group":["G1","G2"],
     "teaches":["Data Structures","Algorithms","DS Lab"],
     "interest":"Algorithms & Competitive Programming",
     "behaviour":"punctual, office-regular"},
    {"id":"M02","name":"Mr. Ajay Kaushik",     "group":["G2","G3"],
     "teaches":["DBMS","Cloud Computing","DBMS Lab"],
     "interest":"Databases & Cloud",
     "behaviour":"library-goer, research-oriented"},
    {"id":"M03","name":"Dr. Soumi Ghosh",     "group":["G3","G4"],
     "teaches":["Computer Networks","Cybersecurity Fundamentals","Networks Lab"],
     "interest":"Networking & Security",
     "behaviour":"canteen-social, approachable"},
    {"id":"M04","name":"Ms. Vaishali Goel", "group":["G4","G5"],
     "teaches":["Machine Learning Basics","Python Programming","Programming Lab"],
     "interest":"AI & Machine Learning",
     "behaviour":"late-starter, research-oriented"},
    {"id":"M05","name":"Dr. Deepika Bansal",   "group":["G5","G1"],
     "teaches":["Web Technologies","Software Engineering","Web Dev Lab"],
     "interest":"Full Stack & Agile",
     "behaviour":"sports-active, punctual"},
]

# ─── STUDENTS ─────────────────────────────────────────────
student_data = [
    # G1
    ("S01","G1","Vikrant Raj",    "Machine Learning",            "punctual, library-goer"),
    ("S02","G1","Mahish Bhatia",      "Web Development",             "canteen-social, creative"),
    ("S03","G1","Saksham",      "Competitive Programming",     "sports-active, disciplined"),
    ("S04","G1","Veeraj Ghalyan",     "Cybersecurity",               "late-starter, focused"),
    ("S05","G1","Ujjwal",     "Cloud Computing",             "punctual, research-oriented"),
    ("S06","G1","Parth",     "Data Analytics",              "library-goer, introverted"),
    # G2
    ("S07","G2","Vidhi Aggarwal",    "Artificial Intelligence",     "punctual, discussion-lover"),
    ("S08","G2","Riya",     "Full Stack Development",      "creative, canteen-social"),
    ("S09","G2","Sakshi",     "Networking",                  "sports-active, punctual"),
    ("S10","G2","Sheen",    "Database Management",         "library-goer, focused"),
    ("S11","G2","Madhavi",   "Game Development",            "late-starter, creative"),
    ("S12","G2","Akansha",     "UI/UX Design",                "canteen-social, introverted"),
    # G3
    ("S13","G3","Sanyam Chaabra",    "Machine Learning",            "disciplined, research-oriented"),
    ("S14","G3","Raunak",     "Mobile App Dev",              "punctual, creative"),
    ("S15","G3","Hitesh Kumar",    "Cybersecurity",               "sports-active, focused"),
    ("S16","G3","Tushar Verma",     "Data Science",                "library-goer, introverted"),
    ("S17","G3","Vidhit Dutta",   "Cloud Computing",             "canteen-social, punctual"),
    ("S18","G3","Rtajeet",    "Natural Language Processing", "research-oriented, library-goer"),
    # G4
    ("S19","G4","Lavanya",    "Blockchain",                  "punctual, focused"),
    ("S20","G4","Yukta",       "Artificial Intelligence",     "disciplined, research-oriented"),
    ("S21","G4","Jayant Arora",  "Competitive Programming",     "sports-active, late-starter"),
    ("S22","G4","Aditya Kumar Yadav",    "Full Stack Development",      "creative, canteen-social"),
    ("S23","G4","Nitin Singh Bhandari",      "Networking",                  "punctual, library-goer"),
    ("S24","G4","Yashvika",   "Data Analytics",              "introverted, focused"),
    # G5
    ("S25","G5","Hansika",     "Game Development",            "sports-active, creative"),
    ("S26","G5","Shivam Raghuvanshi", "Machine Learning",            "punctual, research-oriented"),
    ("S27","G5","Vansh Khatri",    "Web Development",             "canteen-social, creative"),
    ("S28","G5","Priyanshu Sharma", "UI/UX Design",                "library-goer, introverted"),
    ("S29","G5","Tejas Bhardwaj",     "Cybersecurity",               "disciplined, focused"),
    ("S30","G5","Divyansh",    "Data Science",                "punctual, library-goer"),
]
students = [{"id":a,"group":b,"name":c,"interest":d,"behaviour":e}
            for a,b,c,d,e in student_data]

# ─── GROUP TIMETABLES ─────────────────────────────────────
def make_group_timetable(group_id):
    subjects = random.sample(IT_SUBJECTS, 5)
    lab      = random.choice(IT_LABS)

    # Each group has a structured weekly timetable
    # Slots 0-8 = 8AM to 5PM
    # Fixed slots: class/lab during morning, free in afternoon
    base = {
        "Monday":    ["Classroom","Classroom","Lab",      "Canteen","Classroom","Free","Free","Free","Free"],
        "Tuesday":   ["Classroom","Lab",      "Classroom","Canteen","Classroom","Free","Free","Free","Free"],
        "Wednesday": ["Lab",      "Classroom","Classroom","Canteen","Free",     "Free","Free","Free","Free"],
        "Thursday":  ["Classroom","Classroom","Canteen",  "Classroom","Lab",    "Free","Free","Free","Free"],
        "Friday":    ["Classroom","Lab",      "Canteen",  "Classroom","Classroom","Free","Free","Free","Free"],
    }

    activities = {
        "Monday":    [subjects[0], subjects[1], lab,        "Lunch Break", subjects[2], "--","--","--","--"],
        "Tuesday":   [subjects[1], lab,         subjects[3],"Lunch Break", subjects[0], "--","--","--","--"],
        "Wednesday": [lab,         subjects[2], subjects[4],"Lunch Break", "--",         "--","--","--","--"],
        "Thursday":  [subjects[3], subjects[0], "Lunch Break", subjects[1], lab,         "--","--","--","--"],
        "Friday":    [subjects[4], lab,         "Lunch Break", subjects[2], subjects[1], "--","--","--","--"],
    }

    # Group-specific shift: each group has one different free afternoon slot
    # to distinguish timetables between groups
    shift_map = {"G1": (4,5), "G2": (5,4), "G3": (4,6), "G4": (5,6), "G5": (4,5)}
    if group_id in shift_map:
        s1, s2 = shift_map[group_id]
        for day in ["Monday","Tuesday","Wednesday"]:
            if base[day][s1] == "Free" and base[day][s2] == "Free":
                base[day][s1], base[day][s2] = base[day][s2], base[day][s1]

    return base, activities, subjects, lab


# ─── FREE SLOT LOCATION DECISION ──────────────────────────
# THIS IS THE KEY FIX.
# Instead of defaulting to Hostel and occasionally noising,
# we now decide the free slot location based on behaviour
# with realistic high-frequency probabilities.
#
# Probability profiles per behaviour trait:
#
#  Trait             → Primary loc     Prob   Secondary       Prob
#  library-goer      → Library         0.60   Self study      0.15
#  sports-active     → Sports/Gym      0.55   Canteen         0.15
#  canteen-social    → Canteen         0.55   Library         0.10
#  research-oriented → Library         0.50   Cabin/Dept      0.15
#  introverted       → Library         0.45   Hostel          0.30
#  creative          → Canteen         0.30   Lab             0.25
#  disciplined       → Library         0.40   Classroom       0.20
#  punctual          → Classroom/Lab   0.35   Library         0.25
#  late-starter      → Hostel (8AM)    0.50   Canteen         0.25
#  focused           → Library         0.45   Lab             0.25
#  discussion-lover  → Canteen         0.45   Classroom       0.20

def decide_free_slot_location(behaviour: str, slot_idx: int, day: str) -> tuple:
    """
    Returns (location, activity) for a FREE slot based on behaviour.
    slot_idx → actual hour:
      0=8AM, 1=9AM, 2=10AM, 3=11AM, 4=12PM,
      5=1PM, 6=2PM, 7=3PM, 8=4PM
    College hours end at 5PM so slots 0-8 are all valid on-campus hours.
    Only after 4PM (slot 8) do most students head home.
    """
    b = behaviour.lower()

    # Only the very last slot (4PM-5PM) defaults to going home
    if slot_idx == 8:
        if "sports-active" in b and random.random() < 0.40:
            return "Sports/Gym", "Evening Sports"
        if "canteen-social" in b and random.random() < 0.25:
            return "Canteen", "Evening Hangout"
        if "library-goer" in b and random.random() < 0.25:
            return "Library", "Late Study"
        return "Hostel/Home", "Heading Home"

    # Slot 7 (3PM-4PM) — still active hours, behaviour drives it
    if slot_idx == 7:
        if "sports-active" in b and random.random() < 0.50:
            return "Sports/Gym", "Afternoon Sports"
        if "library-goer" in b and random.random() < 0.45:
            return "Library", "Afternoon Study"
        if "canteen-social" in b and random.random() < 0.35:
            return "Canteen", "Afternoon Hangout"
        if random.random() < 0.45:
            return "Hostel/Home", "Early Home"
        return "Library", "Self Study"

    # Slot 6 (2PM-3PM) — peak free time, strong behaviour signal
    if slot_idx == 6:
        if "sports-active" in b and random.random() < 0.55:
            return "Sports/Gym", "Sports / Workout"
        if "library-goer" in b and random.random() < 0.55:
            return "Library", "Self Study"
        if "canteen-social" in b and random.random() < 0.45:
            return "Canteen", "Socialising"
        if "research-oriented" in b and random.random() < 0.50:
            return "Library", "Research"
        if random.random() < 0.35:
            return "Hostel/Home", "Rest"
        return "Library", "Self Study"

    # Morning free slot (slot 0 = 8AM) — late starters still at home
    if slot_idx == 0:
        if "late-starter" in b and random.random() < 0.55:
            return "Hostel/Home", "Late Start"
        if "punctual" in b or "disciplined" in b:
            return random.choice(["Classroom", "Library"]), "Early Study"

    # ── AFTERNOON FREE SLOTS (slots 4, 5, 6) — behaviour drives location ──

    roll = random.random()

    # library-goer: strong pull toward library
    if "library-goer" in b:
        if roll < 0.60:  return "Library",     "Self Study / Reading"
        if roll < 0.75:  return "Canteen",      "Short Break"
        if roll < 0.85:  return "Hostel/Home",  "Rest"
        return "Lab", "Extra Practice"

    # sports-active: strong pull toward sports/gym
    if "sports-active" in b:
        if roll < 0.55:  return "Sports/Gym",  "Sports / Workout"
        if roll < 0.70:  return "Canteen",      "Post-Sports Snack"
        if roll < 0.85:  return "Hostel/Home",  "Rest"
        return "Library", "Occasional Study"

    # canteen-social: hangs out at canteen a lot
    if "canteen-social" in b:
        if roll < 0.50:  return "Canteen",      "Socialising"
        if roll < 0.65:  return "Library",      "Group Study"
        if roll < 0.80:  return "Hostel/Home",  "Rest"
        return "Sports/Gym", "Casual Sports"

    # research-oriented: library and quiet study
    if "research-oriented" in b:
        if roll < 0.50:  return "Library",      "Research / Reading"
        if roll < 0.65:  return "Lab",          "Extra Lab Work"
        if roll < 0.80:  return "Hostel/Home",  "Self Study at Home"
        return "Canteen", "Quick Break"

    # introverted: library or home, avoids canteen
    if "introverted" in b:
        if roll < 0.45:  return "Library",      "Quiet Study"
        if roll < 0.75:  return "Hostel/Home",  "Rest / Self Study"
        if roll < 0.85:  return "Lab",          "Extra Practice"
        return "Canteen", "Rare Outing"

    # disciplined: follows schedule, extra study
    if "disciplined" in b:
        if roll < 0.40:  return "Library",      "Scheduled Study"
        if roll < 0.60:  return "Classroom",    "Revision"
        if roll < 0.75:  return "Lab",          "Lab Practice"
        return "Hostel/Home", "Home Study"

    # focused: lab or library for deep work
    if "focused" in b:
        if roll < 0.45:  return "Library",      "Deep Study"
        if roll < 0.65:  return "Lab",          "Lab Work"
        if roll < 0.80:  return "Hostel/Home",  "Rest"
        return "Canteen", "Break"

    # punctual: stays on campus, library or classroom
    if "punctual" in b:
        if roll < 0.35:  return "Library",      "Study"
        if roll < 0.55:  return "Classroom",    "Revision"
        if roll < 0.70:  return "Canteen",      "Break"
        return "Hostel/Home", "Early Home"

    # creative: varied locations
    if "creative" in b:
        if roll < 0.30:  return "Canteen",      "Brainstorming"
        if roll < 0.55:  return "Lab",          "Creative Project"
        if roll < 0.70:  return "Library",      "Research"
        return "Hostel/Home", "Personal Project"

    # discussion-lover: canteen and classrooms
    if "discussion-lover" in b:
        if roll < 0.45:  return "Canteen",      "Group Discussion"
        if roll < 0.65:  return "Classroom",    "Study Group"
        if roll < 0.80:  return "Library",      "Reading"
        return "Hostel/Home", "Rest"

    # Default fallback
    if roll < 0.35:  return "Library",    "Self Study"
    if roll < 0.55:  return "Canteen",    "Break"
    if roll < 0.70:  return "Hostel/Home","Rest"
    return "Lab", "Extra Work"


# ─── MENTOR FREE SLOT LOGIC ───────────────────────────────
def get_mentor_free_slot(mentor, slot_idx, day):
    """Decide where mentor is during a non-teaching slot."""
    b    = mentor["behaviour"].lower()
    roll = random.random()

    if slot_idx == 3:  # Always lunch
        return "Canteen", "Lunch Break", "probably_busy"

    if slot_idx >= 7:
        return "Hostel/Home", "Off Campus", "off_campus"

    if slot_idx >= 6:
        if "sports-active" in b and random.random() < 0.35:
            return "Sports/Gym", "Evening Sports", "off_campus"
        return "Hostel/Home", "Off Campus", "off_campus"

    # Late starter mentor arrives late
    if slot_idx == 0 and "late-starter" in b and random.random() < 0.30:
        return "Hostel/Home", "Late Arrival", "off_campus"

    # Behaviour-based free slot
    if "library-goer" in b:
        if roll < 0.55: return "Library",  "Research / Reading",  "probably_busy"
        if roll < 0.75: return "Cabin",    "Office Hours",        "available"
        return "Canteen", "Break", "probably_busy"

    if "research-oriented" in b:
        if roll < 0.50: return "Cabin",    "Research Work",       "available"
        if roll < 0.70: return "Library",  "Research / Reading",  "probably_busy"
        return "Department Office", "Admin Work", "probably_busy"

    if "canteen-social" in b:
        if roll < 0.35: return "Canteen",  "Informal Chat",       "probably_busy"
        if roll < 0.65: return "Cabin",    "Office Hours",        "available"
        return "Library", "Reading", "probably_busy"

    if "sports-active" in b and day == "Friday" and slot_idx >= 5:
        if roll < 0.60: return "Sports/Gym", "Sports",            "off_campus"
        return "Cabin", "Office Hours", "available"

    if "office-regular" in b:
        if roll < 0.65: return "Cabin",    "Office Hours",        "available"
        if roll < 0.80: return "Department Office", "Admin Work", "probably_busy"
        return "Canteen", "Break", "probably_busy"

    if "punctual" in b:
        if roll < 0.55: return "Cabin",    "Office Hours",        "available"
        if roll < 0.75: return "Library",  "Reading",             "probably_busy"
        return "Canteen", "Break", "probably_busy"

    # Default
    if roll < 0.50: return "Cabin",    "Office Hours",            "available"
    if roll < 0.70: return "Canteen",  "Break",                   "probably_busy"
    return "Library", "Reading", "probably_busy"


def get_mentor_schedule(mentor, slot_idx, day):
    """Return (location, activity, availability) for a mentor slot."""
    teaching_days = {
        "Monday":    [0, 1, 2],
        "Tuesday":   [1, 3],
        "Wednesday": [0, 2, 4],
        "Thursday":  [1, 3, 5],
        "Friday":    [0, 2],
    }
    teaching_slots = teaching_days.get(day, [])

    if slot_idx in teaching_slots and slot_idx != 3:
        loc = random.choice(["Classroom", "Lab"])
        return loc, f"Teaching: {random.choice(mentor['teaches'])}", "busy"

    return get_mentor_free_slot(mentor, slot_idx, day)


# ─── DATE GENERATOR ───────────────────────────────────────
def get_weekdays(start, weeks):
    days, current = [], start
    for _ in range(weeks * 7):
        if current.weekday() < 5:
            days.append(current)
        from datetime import timedelta
        current += timedelta(days=1)
    return days


# ─── MAIN GENERATION ──────────────────────────────────────
rows     = []
all_dates = get_weekdays(START_DATE, WEEKS)

# Pre-compute group timetables
group_tt = {}
for m in mentors:
    for g in m["group"]:
        if g not in group_tt:
            group_tt[g] = make_group_timetable(g)


# ── DEVIATION LOGIC ───────────────────────────────────────
# Personality-driven non-compliance with scheduled slots.
# Mild: 10-15% average for non-compliant students.
# punctual/disciplined multiply all rates by 0.15 (near-zero bunk).
# Lab sessions halve all rates (harder to skip practicals).

def decide_deviation(b, si, base_loc):
    is_compliant = ("punctual" in b or "disciplined" in b)
    mult     = 0.15 if is_compliant else 1.0
    lab_mult = 0.5  if base_loc == "Lab" else 1.0
    rate     = mult * lab_mult
    is_early = si <= 1
    is_late  = si >= 7

    if "late-starter" in b and is_early:
        if random.random() < 0.40 * rate:
            return "Hostel/Home", "Bunked — Late Start"
    if "sports-active" in b and is_late:
        if random.random() < 0.40 * rate:
            return "Sports/Gym", "Skipped for Sports"
    if "canteen-social" in b:
        if random.random() < 0.10 * rate:
            return "Canteen", "Bunked — Socialising"
    if "creative" in b and 2 <= si <= 5:
        if random.random() < 0.08 * rate:
            return random.choice(["Canteen", "Lab"]), "Bunked — Self-directed"
    if "discussion-lover" in b and 2 <= si <= 5:
        if random.random() < 0.10 * rate:
            return random.choice(["Canteen", "Classroom"]), "Bunked — Group Chat"
    if is_early:
        if random.random() < 0.10 * mult:
            return "Hostel/Home", "Absent / Late"
    if is_late:
        if random.random() < 0.08 * mult:
            return "Hostel/Home", "Left Early"
    return None


# ── MENTOR ROWS ───────────────────────────────────────────
for d in all_dates:
    day_name = d.strftime("%A")
    week_num = ((d - START_DATE).days // 7) + 1
    for m in mentors:
        for si, slot in enumerate(TIME_SLOTS):
            loc, activity, avail = get_mentor_schedule(m, si, day_name)
            rows.append({
                "week": week_num, "day": day_name, "date": d.isoformat(),
                "time_slot": slot, "person_id": m["id"],
                "person_type": "Mentor", "group_id": "/".join(m["group"]),
                "name": m["name"], "location": loc, "activity": activity,
                "availability_status": avail,
                "field_of_interest": m["interest"],
                "behavioural_note": m["behaviour"],
            })

# ── STUDENT ROWS ──────────────────────────────────────────
for d in all_dates:
    day_name = d.strftime("%A")
    week_num = ((d - START_DATE).days // 7) + 1
    for s in students:
        base_locs, base_acts, subjects, lab = group_tt[s["group"]]
        locs = base_locs[day_name]
        acts = base_acts[day_name]

        for si, slot in enumerate(TIME_SLOTS):
            base_loc = locs[si]
            base_act = acts[si]

            # Fixed scheduled slots — everyone must follow
            if base_loc == "Classroom":
                final_loc = "Classroom"
                final_act = base_act

            elif base_loc == "Lab":
                final_loc = "Lab"
                final_act = base_act

            elif base_loc == "Canteen":
                final_loc = "Canteen"
                final_act = "Lunch Break"

            elif base_loc == "Free":
                # THIS IS WHERE INDIVIDUAL BEHAVIOUR DRIVES THE PREDICTION
                final_loc, final_act = decide_free_slot_location(
                    s["behaviour"], si, day_name
                )

            else:
                final_loc = base_loc
                final_act = base_act

            # Small random absence noise (3% for any student any slot)
            if random.random() < 0.03:
                final_loc = "Hostel/Home"
                final_act = "Absent / Personal"

            rows.append({
                "week": week_num, "day": day_name, "date": d.isoformat(),
                "time_slot": slot, "person_id": s["id"],
                "person_type": "Student", "group_id": s["group"],
                "name": s["name"], "location": final_loc,
                "activity": final_act, "availability_status": "--",
                "field_of_interest": s["interest"],
                "behavioural_note": s["behaviour"],
            })

# ─── WRITE CSV ────────────────────────────────────────────
output_path = "college_prediction_dataset.csv"
fieldnames  = [
    "week","day","date","time_slot","person_id","person_type","group_id",
    "name","location","activity","availability_status",
    "field_of_interest","behavioural_note"
]

with open(output_path, "w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=fieldnames)
    writer.writeheader()
    writer.writerows(rows)

print(f"✅ Dataset generated: {len(rows):,} rows")

# ── VERIFICATION SUMMARY ──────────────────────────────────
from collections import Counter
student_rows = [r for r in rows if r["person_type"] == "Student"]
mentor_rows  = [r for r in rows if r["person_type"] == "Mentor"]

print(f"\n{'='*55}")
print(f"  STUDENT LOCATION DISTRIBUTION")
print(f"{'='*55}")
loc_counts = Counter(r["location"] for r in student_rows)
total      = len(student_rows)
for loc, cnt in sorted(loc_counts.items(), key=lambda x: -x[1]):
    bar = "█" * int(cnt / total * 50)
    print(f"  {loc:<22}: {cnt:>5}  ({cnt/total*100:.1f}%)  {bar}")

print(f"\n{'='*55}")
print(f"  BEHAVIOUR → LOCATION CHECK (free slots only)")
print(f"{'='*55}")

# Sample: check library-goer students specifically
for sid in ["S01","S06","S10","S16","S23","S28","S30"]:  # library-goers
    s_rows    = [r for r in student_rows if r["person_id"] == sid]
    free_rows = [r for r in s_rows if r["location"] not in ["Classroom","Lab","Canteen"]]
    lc        = Counter(r["location"] for r in free_rows)
    name      = s_rows[0]["name"] if s_rows else sid
    print(f"\n  {sid} {name} (library-goer):")
    for loc, cnt in sorted(lc.items(), key=lambda x: -x[1]):
        print(f"    {loc:<22}: {cnt}")

print(f"\n{'='*55}")
print(f"  SPORTS-ACTIVE STUDENTS (free slots)")
print(f"{'='*55}")
for sid in ["S03","S09","S15","S21","S25"]:  # sports-active
    s_rows    = [r for r in student_rows if r["person_id"] == sid]
    free_rows = [r for r in s_rows if r["location"] not in ["Classroom","Lab","Canteen"]]
    lc        = Counter(r["location"] for r in free_rows)
    name      = s_rows[0]["name"] if s_rows else sid
    print(f"\n  {sid} {name} (sports-active):")
    for loc, cnt in sorted(lc.items(), key=lambda x: -x[1]):
        print(f"    {loc:<22}: {cnt}")

print(f"\n{'='*55}")
print(f"  CANTEEN-SOCIAL STUDENTS (free slots)")
print(f"{'='*55}")
for sid in ["S02","S08","S12","S17","S22","S27"]:
    s_rows    = [r for r in student_rows if r["person_id"] == sid]
    free_rows = [r for r in s_rows if r["location"] not in ["Classroom","Lab","Canteen"]]
    lc        = Counter(r["location"] for r in free_rows)
    name      = s_rows[0]["name"] if s_rows else sid
    print(f"\n  {sid} {name} (canteen-social):")
    for loc, cnt in sorted(lc.items(), key=lambda x: -x[1]):
        print(f"    {loc:<22}: {cnt}")
