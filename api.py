"""
============================================================
  PREDICTION API  v3 — FIXED
  Campus Location & Availability Prediction Service

  KEY CHANGE from v2:
  FEATURE_COLS now includes behavioural + interest features.
  Request schemas updated so the caller passes:
    - is_library_goer, is_sports_active, is_late_starter,
      is_canteen_social, is_research_oriented, is_introverted,
      is_punctual, is_creative, is_disciplined
    - interest_ml_ai, interest_web, interest_security,
      interest_data, interest_networks, interest_programming
    - group_enc

  In practice, your frontend should READ these from the
  persons_profile or label_maps and auto-fill them —
  the student/mentor's traits don't change per-request.
  Only time features (hour, day) change per-request.

  Setup:
    uvicorn api:app --reload --port 8000
    Open http://localhost:8000/docs
============================================================
"""

import json
import sys
import numpy as np
from pathlib import Path
from datetime import datetime

import joblib
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

# ============================================================
#  CONFIGURATION
# ============================================================

CONFIG_PATH = Path("config.json")

def load_config() -> dict:
    if not CONFIG_PATH.exists():
        print("\n  ERROR: config.json not found.")
        sys.exit(1)
    with open(CONFIG_PATH) as f:
        cfg = json.load(f)
    resolved = {k: Path(v) for k, v in cfg.items()}
    all_ok = True
    for key, path in resolved.items():
        if not path.exists():
            print(f"  ERROR: File not found -> '{path}'")
            all_ok = False
        else:
            print(f"  OK  {path}")
    if not all_ok:
        sys.exit(1)
    return resolved

print("\n  Loading config ...")
CONFIG = load_config()

# ============================================================
#  UPDATED FEATURE COLS — must match train.py exactly
# ============================================================

FEATURE_COLS = [
    # Identity & group
    "person_id_enc",
    "group_enc",
    # Time
    "hour",
    "day_of_week",
    "week_number",
    "exam_week",
    # Activity schedule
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
    # Behavioural (individual differentiators)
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

AVAILABILITY_FROM_LOCATION = {
    "cabin":             "available",
    "classroom":         "busy",
    "lab":               "busy",
    "canteen":           "probably_busy",
    "department_office": "probably_busy",
    "library":           "probably_busy",
    "hostel":            "off_campus",
    "sports_gym":        "off_campus",
}

AVAILABILITY_META = {
    "available":     {"color": "green",  "label": "Available",     "emoji": "🟢"},
    "busy":          {"color": "red",    "label": "Busy",          "emoji": "🔴"},
    "probably_busy": {"color": "yellow", "label": "Probably Busy", "emoji": "🟡"},
    "off_campus":    {"color": "grey",   "label": "Off Campus",    "emoji": "⚫"},
}

DAY_NAMES = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday"]

# ============================================================
#  APP SETUP
# ============================================================

app = FastAPI(
    title="Campus Location & Availability Prediction API",
    version="3.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

mentor_model  = None
student_model = None
label_maps    = None
mentor_map    = None
student_map   = None
feature_imp   = None
person_id_map = None
group_map     = None

# ============================================================
#  STARTUP
# ============================================================

@app.on_event("startup")
def load_assets():
    global mentor_model, student_model, label_maps
    global mentor_map, student_map, feature_imp
    global person_id_map, group_map

    mentor_model  = joblib.load(CONFIG["mentor_model"])
    student_model = joblib.load(CONFIG["student_model"])

    with open(CONFIG["label_maps"])         as f: label_maps  = json.load(f)
    with open(CONFIG["mentor_student_map"]) as f: mentor_map  = json.load(f)
    with open(CONFIG["student_mentor_map"]) as f: student_map = json.load(f)

    person_id_map = label_maps.get("person_id", {})
    group_map     = label_maps.get("group", {})

    fi_path = CONFIG.get("feature_importances")
    if fi_path and fi_path.exists():
        with open(fi_path) as f:
            feature_imp = json.load(f)

    print(f"  Models loaded | Persons: {len(person_id_map)} | API ready")

# ============================================================
#  HELPERS
# ============================================================

def cyclic_encode(value: int, period: int):
    angle = 2 * np.pi * value / period
    return round(float(np.sin(angle)), 6), round(float(np.cos(angle)), 6)

def get_week_number() -> int:
    now = datetime.now()
    return min(12, max(1, now.timetuple().tm_yday // 7 % 12 + 1))

def decode_location(enc: int, role: str) -> str:
    key = "mentor_locations" if role == "mentor" else "student_locations"
    inv = {v: k for k, v in label_maps[key].items()}
    return inv.get(enc, "unknown")

def get_availability(location: str) -> dict:
    avail_key = AVAILABILITY_FROM_LOCATION.get(location, "probably_busy")
    meta      = AVAILABILITY_META.get(avail_key, {})
    avail_enc = label_maps["availability"].get(avail_key, -1)
    return {
        "availability":     avail_key,
        "availability_enc": avail_enc,
        "label":            meta.get("label", avail_key),
        "color":            meta.get("color", "grey"),
        "emoji":            meta.get("emoji", "⚫"),
    }

def validate_person(person_id: str, role: str):
    if person_id not in person_id_map:
        example = "M01-M05" if role == "mentor" else "S01-S30"
        raise HTTPException(
            status_code=404,
            detail=f"Unknown {role} ID: '{person_id}'. Valid: {example}"
        )

def build_features(person_id: str, group_enc: int, hour: int,
                   day_of_week: int, exam_week: int,
                   feature_flags: dict) -> list:
    pid_enc      = person_id_map[person_id]
    week         = get_week_number()
    h_sin, h_cos = cyclic_encode(hour, 24)
    d_sin, d_cos = cyclic_encode(day_of_week, 5)

    row = [
        pid_enc,
        group_enc,
        hour,
        day_of_week,
        week,
        exam_week,
        feature_flags.get("has_class",          0),
        feature_flags.get("has_lab",             0),
        feature_flags.get("is_lunch",            0),
        feature_flags.get("is_office_hour",      0),
        feature_flags.get("is_sports",           0),
        feature_flags.get("is_self_study",       0),
        feature_flags.get("is_informal",         0),
        feature_flags.get("is_admin",            0),
        feature_flags.get("is_absent",           0),
        h_sin,
        h_cos,
        d_sin,
        d_cos,
        # Behavioural
        feature_flags.get("is_library_goer",     0),
        feature_flags.get("is_sports_active",    0),
        feature_flags.get("is_late_starter",     0),
        feature_flags.get("is_canteen_social",   0),
        feature_flags.get("is_research_oriented",0),
        feature_flags.get("is_introverted",      0),
        feature_flags.get("is_punctual",         0),
        feature_flags.get("is_creative",         0),
        feature_flags.get("is_disciplined",      0),
        feature_flags.get("is_office_regular",   0),
        feature_flags.get("is_discussion_lover", 0),
        # Interest
        feature_flags.get("interest_ml_ai",      0),
        feature_flags.get("interest_web",        0),
        feature_flags.get("interest_security",   0),
        feature_flags.get("interest_data",       0),
        feature_flags.get("interest_networks",   0),
        feature_flags.get("interest_programming",0),
    ]

    assert len(row) == len(FEATURE_COLS), \
        f"Feature mismatch: {len(row)} vs {len(FEATURE_COLS)}"
    return [row]

# ============================================================
#  REQUEST SCHEMAS
# ============================================================

class StudentPredictRequest(BaseModel):
    person_id:    str = Field(..., example="S01")
    hour:         int = Field(..., ge=8, le=16)
    day_of_week:  int = Field(..., ge=0, le=4, description="0=Mon 4=Fri")
    group_enc:    int = Field(..., ge=0, le=4, description="0=G1 ... 4=G5")
    exam_week:    int = Field(0,  ge=0, le=1)
    # Schedule flags (change per time slot)
    has_class:    int = Field(0, ge=0, le=1)
    has_lab:      int = Field(0, ge=0, le=1)
    is_lunch:     int = Field(0, ge=0, le=1)
    is_sports:    int = Field(0, ge=0, le=1)
    is_self_study:int = Field(0, ge=0, le=1)
    is_absent:    int = Field(0, ge=0, le=1)
    # Behavioural traits (fixed per student, read from profile)
    is_library_goer:      int = Field(0, ge=0, le=1)
    is_sports_active:     int = Field(0, ge=0, le=1)
    is_late_starter:      int = Field(0, ge=0, le=1)
    is_canteen_social:    int = Field(0, ge=0, le=1)
    is_research_oriented: int = Field(0, ge=0, le=1)
    is_introverted:       int = Field(0, ge=0, le=1)
    is_punctual:          int = Field(0, ge=0, le=1)
    is_creative:          int = Field(0, ge=0, le=1)
    is_disciplined:       int = Field(0, ge=0, le=1)
    # Interest traits (fixed per student)
    interest_ml_ai:       int = Field(0, ge=0, le=1)
    interest_web:         int = Field(0, ge=0, le=1)
    interest_security:    int = Field(0, ge=0, le=1)
    interest_data:        int = Field(0, ge=0, le=1)
    interest_networks:    int = Field(0, ge=0, le=1)
    interest_programming: int = Field(0, ge=0, le=1)

    class Config:
        json_schema_extra = {"example": {
            "person_id": "S03", "hour": 14, "day_of_week": 4,
            "group_enc": 0, "exam_week": 0,
            "has_class": 0, "has_lab": 0, "is_lunch": 0,
            "is_sports": 0, "is_self_study": 0, "is_absent": 0,
            # S03 = Rohan Iyer = sports-active, disciplined
            "is_library_goer": 0, "is_sports_active": 1,
            "is_late_starter": 0, "is_canteen_social": 0,
            "is_research_oriented": 0, "is_introverted": 0,
            "is_punctual": 0, "is_creative": 0, "is_disciplined": 1,
            "interest_ml_ai": 0, "interest_web": 0,
            "interest_security": 0, "interest_data": 0,
            "interest_networks": 0, "interest_programming": 1,
        }}


class MentorPredictRequest(BaseModel):
    person_id:    str = Field(..., example="M01")
    hour:         int = Field(..., ge=8, le=16)
    day_of_week:  int = Field(..., ge=0, le=4)
    group_enc:    int = Field(..., ge=0, le=4)
    exam_week:    int = Field(0, ge=0, le=1)
    # Schedule flags
    has_class:      int = Field(0, ge=0, le=1)
    has_lab:        int = Field(0, ge=0, le=1)
    is_lunch:       int = Field(0, ge=0, le=1)
    is_office_hour: int = Field(0, ge=0, le=1)
    is_informal:    int = Field(0, ge=0, le=1)
    is_admin:       int = Field(0, ge=0, le=1)
    is_absent:      int = Field(0, ge=0, le=1)
    # Behavioural traits (fixed per mentor)
    is_library_goer:      int = Field(0, ge=0, le=1)
    is_sports_active:     int = Field(0, ge=0, le=1)
    is_late_starter:      int = Field(0, ge=0, le=1)
    is_canteen_social:    int = Field(0, ge=0, le=1)
    is_research_oriented: int = Field(0, ge=0, le=1)
    is_punctual:          int = Field(0, ge=0, le=1)
    is_office_regular:    int = Field(0, ge=0, le=1)
    is_discussion_lover:  int = Field(0, ge=0, le=1)

    class Config:
        json_schema_extra = {"example": {
            "person_id": "M02", "hour": 14, "day_of_week": 1,
            "group_enc": 1, "exam_week": 0,
            "has_class": 0, "has_lab": 0, "is_lunch": 0,
            "is_office_hour": 0, "is_informal": 0,
            "is_admin": 0, "is_absent": 0,
            # M02 = Dr. Priya Nair = library-goer, research-oriented
            "is_library_goer": 1, "is_sports_active": 0,
            "is_late_starter": 0, "is_canteen_social": 0,
            "is_research_oriented": 1, "is_punctual": 0,
            "is_office_regular": 0, "is_discussion_lover": 0,
        }}

# ============================================================
#  RESPONSE SCHEMAS
# ============================================================

class StudentPredictResponse(BaseModel):
    person_id:          str
    name:               str
    group:              str
    mentor_id:          str
    predicted_location: str
    location_enc:       int
    confidence:         float
    input_hour:         int
    input_day:          str
    queried_at:         str

class MentorPredictResponse(BaseModel):
    person_id:          str
    name:               str
    group:              str
    predicted_location: str
    location_enc:       int
    availability:       str
    availability_enc:   int
    availability_label: str
    availability_color: str
    availability_emoji: str
    confidence:         float
    input_hour:         int
    input_day:          str
    queried_at:         str

# ============================================================
#  ENDPOINTS
# ============================================================

@app.get("/health", tags=["System"])
def health_check():
    return {
        "status": "ok", "version": "3.0.0",
        "mentor_model_loaded":  mentor_model  is not None,
        "student_model_loaded": student_model is not None,
        "persons_registered":   len(person_id_map) if person_id_map else 0,
        "total_features":       len(FEATURE_COLS),
        "timestamp":            datetime.now().isoformat(),
    }

@app.get("/people", tags=["System"])
def list_people():
    return {
        "mentors": [
            {"id": mid, "name": info["mentor_name"],
             "group": info["group"], "students": info["students"]}
            for mid, info in mentor_map.items()
        ],
        "students": [
            {"id": sid, "name": info["student_name"],
             "mentor_id": info["mentor_id"], "group": info["group"]}
            for sid, info in student_map.items()
        ],
    }

@app.get("/model/info", tags=["System"])
def model_info():
    if feature_imp is None:
        raise HTTPException(status_code=404, detail="feature_importances.json not found.")
    return {
        "feature_columns":     FEATURE_COLS,
        "total_features":      len(FEATURE_COLS),
        "availability_method": "rule_lookup",
        "importances":         feature_imp,
    }

@app.post("/predict/student", response_model=StudentPredictResponse, tags=["Predictions"])
def predict_student(req: StudentPredictRequest):
    """
    Predict where a student is located at a given hour and day.
    Pass the student's fixed behavioural traits + current time context.
    """
    validate_person(req.person_id, "student")

    features = build_features(
        person_id   = req.person_id,
        group_enc   = req.group_enc,
        hour        = req.hour,
        day_of_week = req.day_of_week,
        exam_week   = req.exam_week,
        feature_flags = {
            "has_class": req.has_class, "has_lab": req.has_lab,
            "is_lunch": req.is_lunch, "is_sports": req.is_sports,
            "is_self_study": req.is_self_study, "is_absent": req.is_absent,
            "is_library_goer": req.is_library_goer,
            "is_sports_active": req.is_sports_active,
            "is_late_starter": req.is_late_starter,
            "is_canteen_social": req.is_canteen_social,
            "is_research_oriented": req.is_research_oriented,
            "is_introverted": req.is_introverted,
            "is_punctual": req.is_punctual,
            "is_creative": req.is_creative,
            "is_disciplined": req.is_disciplined,
            "interest_ml_ai": req.interest_ml_ai,
            "interest_web": req.interest_web,
            "interest_security": req.interest_security,
            "interest_data": req.interest_data,
            "interest_networks": req.interest_networks,
            "interest_programming": req.interest_programming,
        },
    )

    loc_enc    = int(student_model.predict(features)[0])
    proba      = student_model.predict_proba(features)[0]
    confidence = round(float(proba.max()) * 100, 1)
    location   = decode_location(loc_enc, "student")
    sinfo      = student_map.get(req.person_id, {})

    return StudentPredictResponse(
        person_id=req.person_id, name=sinfo.get("student_name", req.person_id),
        group=sinfo.get("group", ""), mentor_id=sinfo.get("mentor_id", ""),
        predicted_location=location, location_enc=loc_enc,
        confidence=confidence, input_hour=req.hour,
        input_day=DAY_NAMES[req.day_of_week],
        queried_at=datetime.now().isoformat(),
    )


@app.post("/predict/mentor", response_model=MentorPredictResponse, tags=["Predictions"])
def predict_mentor(req: MentorPredictRequest):
    """
    Predict mentor location and compute availability from it.
    Pass the mentor's fixed behavioural traits + current time context.
    """
    validate_person(req.person_id, "mentor")

    features = build_features(
        person_id   = req.person_id,
        group_enc   = req.group_enc,
        hour        = req.hour,
        day_of_week = req.day_of_week,
        exam_week   = req.exam_week,
        feature_flags = {
            "has_class": req.has_class, "has_lab": req.has_lab,
            "is_lunch": req.is_lunch, "is_office_hour": req.is_office_hour,
            "is_informal": req.is_informal, "is_admin": req.is_admin,
            "is_absent": req.is_absent,
            "is_library_goer": req.is_library_goer,
            "is_sports_active": req.is_sports_active,
            "is_late_starter": req.is_late_starter,
            "is_canteen_social": req.is_canteen_social,
            "is_research_oriented": req.is_research_oriented,
            "is_punctual": req.is_punctual,
            "is_office_regular": req.is_office_regular,
            "is_discussion_lover": req.is_discussion_lover,
        },
    )

    loc_enc    = int(mentor_model.predict(features)[0])
    proba      = mentor_model.predict_proba(features)[0]
    confidence = round(float(proba.max()) * 100, 1)
    location   = decode_location(loc_enc, "mentor")
    avail      = get_availability(location)
    minfo      = mentor_map.get(req.person_id, {})

    return MentorPredictResponse(
        person_id=req.person_id, name=minfo.get("mentor_name", req.person_id),
        group=minfo.get("group", ""), predicted_location=location,
        location_enc=loc_enc, availability=avail["availability"],
        availability_enc=avail["availability_enc"],
        availability_label=avail["label"], availability_color=avail["color"],
        availability_emoji=avail["emoji"], confidence=confidence,
        input_hour=req.hour, input_day=DAY_NAMES[req.day_of_week],
        queried_at=datetime.now().isoformat(),
    )


@app.get("/mentor/{mentor_id}/students", tags=["Relationships"])
def get_mentor_students(mentor_id: str):
    if mentor_id not in mentor_map:
        raise HTTPException(status_code=404, detail=f"Mentor '{mentor_id}' not found.")
    info = mentor_map[mentor_id]
    students = [
        {"student_id": sid,
         "student_name": student_map.get(sid, {}).get("student_name", sid),
         "group": student_map.get(sid, {}).get("group", "")}
        for sid in info["students"]
    ]
    return {"mentor_id": mentor_id, "mentor_name": info["mentor_name"],
            "group": info["group"], "student_count": len(students),
            "students": students, "queried_at": datetime.now().isoformat()}


@app.get("/student/{student_id}/mentor", tags=["Relationships"])
def get_student_mentor(student_id: str):
    if student_id not in student_map:
        raise HTTPException(status_code=404, detail=f"Student '{student_id}' not found.")
    sinfo = student_map[student_id]
    mid   = sinfo["mentor_id"]
    minfo = mentor_map.get(mid, {})
    return {
        "student_id": student_id, "student_name": sinfo["student_name"],
        "group": sinfo["group"],
        "mentor": {"mentor_id": mid, "mentor_name": minfo.get("mentor_name", mid),
                   "group": minfo.get("group", "")},
    }
