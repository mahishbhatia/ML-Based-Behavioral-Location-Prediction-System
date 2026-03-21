"""
============================================================
  DATA PREPROCESSOR  v2 — FIXED
  Campus Location & Availability Prediction Service

  KEY FIXES over v1:
  1. Behavioural traits encoded as binary features
     (is_library_goer, is_sports_active, is_late_starter,
      is_canteen_social, is_research_oriented, is_introverted,
      is_punctual, is_creative, is_disciplined)
     These are the PRIMARY differentiators between students
     in the same group. Without them, all 6 students look
     identical to the model.

  2. Field of interest encoded as binary features
     (interest_ml, interest_web, interest_security, etc.)
     Adds another layer of individuality per student.

  3. group_id encoded as integer feature
     Helps model distinguish group-level timetable differences.

  4. All new features added to FEATURE_COLS list so train.py
     picks them up automatically.
============================================================
"""

import json
import os
import numpy as np
import pandas as pd
from pathlib import Path

# ============================================================
#  PATHS
# ============================================================
INPUT_CSV      = Path("college_prediction_dataset.csv")
MAPPING_CSV    = Path("mentor_student_mapping.csv")
OUTPUT_CSV     = Path("processed_dataset.csv")
LABEL_MAPS_OUT = Path("label_maps.json")
MS_MAP_OUT     = Path("mentor_student_map.json")
SM_MAP_OUT     = Path("student_mentor_map.json")

# ============================================================
#  DAY → INTEGER MAP
# ============================================================
DAY_MAP = {
    "Monday":    0,
    "Tuesday":   1,
    "Wednesday": 2,
    "Thursday":  3,
    "Friday":    4,
}

# ============================================================
#  GROUP → INTEGER MAP
# ============================================================
GROUP_MAP = {
    "G1": 0, "G2": 1, "G3": 2, "G4": 3, "G5": 4,
    # Mentors teach 2 groups — take the first one
    "G1/G2": 0, "G2/G3": 1, "G3/G4": 2, "G4/G5": 3, "G5/G1": 4,
}

# ============================================================
#  LOCATION NORMALISATION
# ============================================================
LOCATION_NORMALISE = {
    "Cabin":             "cabin",
    "Canteen":           "canteen",
    "Classroom":         "classroom",
    "Department Office": "department_office",
    "Hostel/Home":       "hostel",
    "Lab":               "lab",
    "Library":           "library",
    "Sports/Gym":        "sports_gym",
}

# ============================================================
#  AVAILABILITY NORMALISATION
# ============================================================
AVAILABILITY_NORMALISE = {
    "available":     "available",
    "busy":          "busy",
    "probably_busy": "probably_busy",
    "off-campus":    "off_campus",
    "--":            "not_applicable",
}

# ============================================================
#  FIX 1 — BEHAVIOURAL TRAIT FEATURES
#  Each student/mentor has a behavioural_note like:
#  "punctual, library-goer" or "sports-active, late-starter"
#  These are the KEY individual differentiators between
#  students who share the same group timetable.
#  Without encoding these, the model sees all 6 students as
#  identical and predicts the same location for all of them.
# ============================================================

def parse_behaviour_features(behavioural_note: str) -> dict:
    """
    Convert behavioural_note string into binary feature flags.
    Each flag directly influences location tendencies:
      - library-goer    → more Library time
      - sports-active   → more Sports/Gym time
      - late-starter    → Hostel at 8AM slot
      - canteen-social  → more Canteen time
      - research-oriented → more Library/Cabin time
      - introverted     → less Canteen, more Library
      - punctual        → arrives on time, less Hostel noise
      - creative        → varied locations
      - disciplined     → follows schedule closely
    """
    note = str(behavioural_note).lower()
    return {
        "is_library_goer":       int("library-goer"        in note),
        "is_sports_active":      int("sports-active"        in note),
        "is_late_starter":       int("late-starter"         in note),
        "is_canteen_social":     int("canteen-social"       in note),
        "is_research_oriented":  int("research-oriented"    in note),
        "is_introverted":        int("introverted"          in note),
        "is_punctual":           int("punctual"             in note),
        "is_creative":           int("creative"             in note),
        "is_disciplined":        int("disciplined"          in note),
        "is_office_regular":     int("office-regular"       in note),
        "is_discussion_lover":   int("discussion-lover"     in note),
    }


# ============================================================
#  FIX 2 — FIELD OF INTEREST FEATURES
#  Students with different interests tend to spend time in
#  different locations (ML students → library/lab, sports
#  students → gym, cybersecurity → lab, etc.)
# ============================================================

def parse_interest_features(field_of_interest: str) -> dict:
    """Convert field of interest into binary topic flags."""
    interest = str(field_of_interest).lower()
    return {
        "interest_ml_ai":       int(any(kw in interest for kw in ["machine learning", "artificial intelligence", "nlp", "natural language"])),
        "interest_web":         int(any(kw in interest for kw in ["web", "full stack", "ui/ux"])),
        "interest_security":    int(any(kw in interest for kw in ["cybersecurity", "security", "blockchain"])),
        "interest_data":        int(any(kw in interest for kw in ["data science", "data analytics", "database"])),
        "interest_networks":    int(any(kw in interest for kw in ["networking", "cloud", "networks"])),
        "interest_programming": int(any(kw in interest for kw in ["competitive programming", "game development", "mobile app"])),
    }


# ============================================================
#  ACTIVITY → FEATURE ENGINEERING (unchanged from v1)
# ============================================================

def parse_activity_features(activity: str) -> dict:
    a = str(activity).lower().strip()
    return {
        "has_class": int(
            any(kw in a for kw in [
                "teaching:", "algorithms", "data structures",
                "cloud computing", "dbms", "machine learning",
                "computer networks", "cybersecurity", "java",
                "software engineering", "web technologies",
                "operating systems", "python programming"
            ]) and "lab" not in a
        ),
        "has_lab":        int("lab" in a and ("teaching:" in a or "lab" in a)),
        "is_lunch":       int("lunch" in a),
        "is_office_hour": int("office hours" in a),
        "is_sports":      int(any(kw in a for kw in ["sports", "gym", "recreation"])),
        "is_self_study":  int(any(kw in a for kw in ["self study", "research", "reading"])),
        "is_informal":    int(any(kw in a for kw in ["informal", "chat"])),
        "is_admin":       int(any(kw in a for kw in ["admin", "research work"])),
        "is_absent":      int(any(kw in a for kw in ["absent", "late arrival", "late start", "bunked", "skipped", "left early", "still travelling"])),
    }


# ============================================================
#  PERSON ID ENCODING
# ============================================================

def build_person_id_map(df: pd.DataFrame) -> dict:
    all_ids = sorted(df["person_id"].unique())
    return {pid: idx for idx, pid in enumerate(all_ids)}


# ============================================================
#  CYCLIC ENCODING
# ============================================================

def cyclic(value: float, period: float):
    sin = round(np.sin(2 * np.pi * value / period), 6)
    cos = round(np.cos(2 * np.pi * value / period), 6)
    return sin, cos


# ============================================================
#  MAIN PREPROCESSOR
# ============================================================

def run():
    print("=" * 60)
    print("  DATA PREPROCESSOR v2 — Campus Prediction Service")
    print("=" * 60)

    # ── 1. Load raw data ──────────────────────────────────────
    print("\n[1] Loading raw data...")
    if not INPUT_CSV.exists():
        print(f"  ERROR: {INPUT_CSV} not found.")
        return
    if not MAPPING_CSV.exists():
        print(f"  ERROR: {MAPPING_CSV} not found.")
        return

    raw     = pd.read_csv(INPUT_CSV)
    mapping = pd.read_csv(MAPPING_CSV)
    print(f"  Raw dataset    : {len(raw):,} rows, {raw.shape[1]} columns")
    print(f"  Mapping file   : {len(mapping)} rows")

    # ── 2. Parse time_slot → hour ─────────────────────────────
    print("\n[2] Parsing time slots → hour integer...")
    raw["hour"] = raw["time_slot"].str.split(":").str[0].astype(int)

    # ── 3. Parse day → day_of_week ────────────────────────────
    print("\n[3] Parsing day → day_of_week...")
    raw["day_of_week"] = raw["day"].map(DAY_MAP)

    # ── 4. FIX 3 — Encode group_id as integer ─────────────────
    print("\n[4] Encoding group_id as integer...")
    raw["group_enc"] = raw["group_id"].map(GROUP_MAP)
    unmapped_groups  = raw["group_enc"].isna().sum()
    if unmapped_groups > 0:
        print(f"  WARNING: {unmapped_groups} unmapped group values")
        print(f"    Unmapped: {raw[raw['group_enc'].isna()]['group_id'].unique()}")
    raw["group_enc"] = raw["group_enc"].fillna(-1).astype(int)
    print(f"  Groups encoded : {dict(sorted({k:v for k,v in GROUP_MAP.items() if '/' not in k}.items()))}")

    # ── 5. Normalise location and availability ─────────────────
    print("\n[5] Normalising location and availability labels...")
    raw["location_norm"] = raw["location"].map(LOCATION_NORMALISE)
    raw["avail_norm"]    = raw["availability_status"].map(AVAILABILITY_NORMALISE)

    missing_loc = raw["location_norm"].isna().sum()
    if missing_loc > 0:
        print(f"  WARNING: {missing_loc} unknown locations: {raw[raw['location_norm'].isna()]['location'].unique()}")

    # ── 6. Engineer activity features ─────────────────────────
    print("\n[6] Engineering activity features...")
    activity_feats = raw["activity"].apply(parse_activity_features)
    feat_df        = pd.DataFrame(activity_feats.tolist())
    raw            = pd.concat([raw, feat_df], axis=1)

    # ── 7. FIX 1 — Encode behavioural traits ──────────────────
    print("\n[7] Encoding behavioural traits (KEY FIX for individual variation)...")
    behaviour_feats = raw["behavioural_note"].apply(parse_behaviour_features)
    bfeat_df        = pd.DataFrame(behaviour_feats.tolist())
    raw             = pd.concat([raw, bfeat_df], axis=1)

    print("  Behavioural feature activation counts:")
    for col in bfeat_df.columns:
        count  = raw[col].sum()
        pct    = count / len(raw) * 100
        print(f"    {col:<25} : {count:,}  ({pct:.1f}%)")

    # ── 8. FIX 2 — Encode field of interest ───────────────────
    print("\n[8] Encoding field of interest...")
    interest_feats = raw["field_of_interest"].apply(parse_interest_features)
    ifeat_df       = pd.DataFrame(interest_feats.tolist())
    raw            = pd.concat([raw, ifeat_df], axis=1)

    print("  Interest feature activation counts:")
    for col in ifeat_df.columns:
        count = raw[col].sum()
        print(f"    {col:<25} : {count:,}")

    # ── 9. Exam week flag ─────────────────────────────────────
    print("\n[9] Adding exam_week flag (weeks 6 and 12)...")
    raw["exam_week"] = raw["week"].isin([6, 12]).astype(int)

    # ── 10. Encode person IDs ─────────────────────────────────
    print("\n[10] Encoding person IDs...")
    person_id_map        = build_person_id_map(raw)
    raw["person_id_enc"] = raw["person_id"].map(person_id_map)

    # ── 11. Build label maps ──────────────────────────────────
    print("\n[11] Building label maps...")
    mentor_rows  = raw[raw["person_type"] == "Mentor"]
    student_rows = raw[raw["person_type"] == "Student"]

    mentor_locs  = sorted(mentor_rows["location_norm"].dropna().unique())
    student_locs = sorted(student_rows["location_norm"].dropna().unique())
    avail_labels = sorted(
        raw[raw["avail_norm"] != "not_applicable"]["avail_norm"].dropna().unique()
    )

    mentor_loc_map  = {loc: i for i, loc in enumerate(mentor_locs)}
    student_loc_map = {loc: i for i, loc in enumerate(student_locs)}
    avail_map       = {a: i for i, a in enumerate(avail_labels)}

    print(f"  Mentor locations  : {mentor_locs}")
    print(f"  Student locations : {student_locs}")
    print(f"  Availability      : {avail_labels}")

    # ── 12. Encode labels to integers ─────────────────────────
    print("\n[12] Encoding labels to integers...")
    raw["location_enc"]     = -1
    raw["availability_enc"] = -1

    m_mask = raw["person_type"] == "Mentor"
    s_mask = raw["person_type"] == "Student"

    raw.loc[m_mask, "location_enc"]     = raw.loc[m_mask, "location_norm"].map(mentor_loc_map)
    raw.loc[m_mask, "availability_enc"] = raw.loc[m_mask, "avail_norm"].map(avail_map)
    raw.loc[s_mask, "location_enc"]     = raw.loc[s_mask, "location_norm"].map(student_loc_map)

    # ── 13. Cyclic features ───────────────────────────────────
    print("\n[13] Adding cyclic time features...")
    raw["hour_sin"] = raw["hour"].apply(lambda h: cyclic(h, 24)[0])
    raw["hour_cos"] = raw["hour"].apply(lambda h: cyclic(h, 24)[1])
    raw["dow_sin"]  = raw["day_of_week"].apply(lambda d: cyclic(d, 5)[0])
    raw["dow_cos"]  = raw["day_of_week"].apply(lambda d: cyclic(d, 5)[1])

    # ── 14. Select final columns ──────────────────────────────
    print("\n[14] Preparing final processed dataset...")

    processed = raw.rename(columns={
        "week":             "week_number",
        "day":              "day_name",
        "person_type":      "role",
        "group_id":         "group",
        "behavioural_note": "behavioural_note",
        "field_of_interest":"field_of_interest",
    })
    processed["role"] = processed["role"].str.lower()

    FINAL_COLS = [
        # Identity
        "person_id", "person_id_enc", "name", "role", "group", "group_enc",
        # Time
        "date", "week_number", "day_name", "day_of_week", "hour", "time_slot",
        # Activity schedule features
        "has_class", "has_lab", "is_lunch", "is_office_hour",
        "is_sports", "is_self_study", "is_informal", "is_admin", "is_absent",
        "exam_week",
        # Cyclic features
        "hour_sin", "hour_cos", "dow_sin", "dow_cos",
        # FIX 1 — Behavioural features (individual differentiators)
        "is_library_goer", "is_sports_active", "is_late_starter",
        "is_canteen_social", "is_research_oriented", "is_introverted",
        "is_punctual", "is_creative", "is_disciplined",
        "is_office_regular", "is_discussion_lover",
        # FIX 2 — Interest features
        "interest_ml_ai", "interest_web", "interest_security",
        "interest_data", "interest_networks", "interest_programming",
        # Raw labels
        "activity", "location_norm", "avail_norm",
        # Encoded labels
        "location_enc", "availability_enc",
        # Context
        "field_of_interest", "behavioural_note",
    ]

    FINAL_COLS = [c for c in FINAL_COLS if c in processed.columns]
    processed  = processed[FINAL_COLS].copy()

    before    = len(processed)
    processed = processed.dropna(subset=["location_enc", "day_of_week"])
    processed["location_enc"] = processed["location_enc"].astype(int)
    after     = len(processed)
    if before != after:
        print(f"  Dropped {before - after} rows with missing labels")

    print(f"  Final dataset  : {len(processed):,} rows, {processed.shape[1]} columns")

    # ── 15. Build relationship maps ───────────────────────────
    print("\n[15] Building relationship maps...")

    mentor_student_map = {}
    for _, row in mapping.iterrows():
        mid = row["mentor_id"]
        if mid not in mentor_student_map:
            mentor_student_map[mid] = {
                "mentor_name": row["mentor_name"],
                "group":       row["group_id"],
                "students":    [],
            }
        mentor_student_map[mid]["students"].append(row["student_id"])

    student_mentor_map = {}
    for _, row in mapping.iterrows():
        student_mentor_map[row["student_id"]] = {
            "student_name": row["student_name"],
            "mentor_id":    row["mentor_id"],
            "group":        row["group_id"],
        }

    label_maps = {
        "mentor_locations":  mentor_loc_map,
        "student_locations": student_loc_map,
        "availability":      avail_map,
        "person_id":         person_id_map,
        "group":             GROUP_MAP,
    }

    # ── 16. Save all outputs ──────────────────────────────────
    print("\n[16] Saving outputs...")
    processed.to_csv(OUTPUT_CSV, index=False)
    with open(LABEL_MAPS_OUT, "w") as f: json.dump(label_maps, f, indent=2)
    with open(MS_MAP_OUT, "w") as f:     json.dump(mentor_student_map, f, indent=2)
    with open(SM_MAP_OUT, "w") as f:     json.dump(student_mentor_map, f, indent=2)

    size = OUTPUT_CSV.stat().st_size / 1024
    print(f"  processed_dataset.csv  ({size:.1f} KB)")
    print("  label_maps.json")
    print("  mentor_student_map.json")
    print("  student_mentor_map.json")

    # ── 17. Summary ───────────────────────────────────────────
    print("\n" + "=" * 60)
    print("  SUMMARY")
    print("=" * 60)
    mdf = processed[processed["role"] == "mentor"]
    sdf = processed[processed["role"] == "student"]

    print(f"\n  Total rows      : {len(processed):,}")
    print(f"  Mentor rows     : {len(mdf):,}")
    print(f"  Student rows    : {len(sdf):,}")

    print(f"\n  Student location distribution:")
    for loc, cnt in sdf["location_norm"].value_counts().items():
        bar = "█" * int(cnt / len(sdf) * 40)
        print(f"    {loc:<22} : {cnt:,}  {bar}")

    print(f"\n  Mentor location distribution:")
    for loc, cnt in mdf["location_norm"].value_counts().items():
        print(f"    {loc:<22} : {cnt:,}")

    print(f"\n  NEW features added:")
    behaviour_cols = [c for c in processed.columns if c.startswith("is_") and c not in
                      ["is_lunch","is_office_hour","is_sports","is_self_study",
                       "is_informal","is_admin","is_absent"]]
    interest_cols  = [c for c in processed.columns if c.startswith("interest_")]
    print(f"    Behavioural : {behaviour_cols}")
    print(f"    Interest    : {interest_cols}")
    print(f"    Group enc   : group_enc")

    print("\n" + "=" * 60)
    print("  DONE. Now update FEATURE_COLS in train.py")
    print("  (see comment below) then run train.py")
    print("=" * 60)

    print("""
  ┌─────────────────────────────────────────────────────┐
  │  COPY THIS into FEATURE_COLS in train.py and api.py │
  └─────────────────────────────────────────────────────┘

FEATURE_COLS = [
    # Identity & group
    "person_id_enc",
    "group_enc",
    # Time
    "hour",
    "day_of_week",
    "week_number",
    "exam_week",
    # Activity
    "has_class",
    "has_lab",
    "is_lunch",
    "is_office_hour",
    "is_sports",
    "is_self_study",
    "is_informal",
    "is_admin",
    "is_absent",
    # Cyclic
    "hour_sin",
    "hour_cos",
    "dow_sin",
    "dow_cos",
    # Behavioural (KEY individual differentiators)
    "is_library_goer",
    "is_sports_active",
    "is_late_starter",
    "is_canteen_social",
    "is_research_oriented",
    "is_introverted",
    "is_punctual",
    "is_creative",
    "is_disciplined",
    "is_office_regular",
    "is_discussion_lover",
    # Interest
    "interest_ml_ai",
    "interest_web",
    "interest_security",
    "interest_data",
    "interest_networks",
    "interest_programming",
]
""")


if __name__ == "__main__":
    run()
