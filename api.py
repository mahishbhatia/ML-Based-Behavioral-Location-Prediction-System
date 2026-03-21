"""
============================================================
  PREDICTION API  v4 — EXTENDED
  Added: WebSocket messaging, live GPS sharing,
         meeting requests, attendance, prediction history,
         push notifications, profiles endpoint.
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

import uuid
import joblib
from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from typing import Optional, List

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

# ============================================================
#  PERSON PROFILES
# ============================================================

STUDENT_PROFILES = {
    "S01": {"group_enc":0,"is_library_goer":1,"is_sports_active":0,"is_late_starter":0,"is_canteen_social":0,"is_research_oriented":0,"is_introverted":0,"is_punctual":1,"is_creative":0,"is_disciplined":0,"is_office_regular":0,"is_discussion_lover":0,"interest_ml_ai":1,"interest_web":0,"interest_security":0,"interest_data":0,"interest_networks":0,"interest_programming":0},
    "S02": {"group_enc":0,"is_library_goer":0,"is_sports_active":0,"is_late_starter":0,"is_canteen_social":1,"is_research_oriented":0,"is_introverted":0,"is_punctual":0,"is_creative":1,"is_disciplined":0,"is_office_regular":0,"is_discussion_lover":0,"interest_ml_ai":0,"interest_web":1,"interest_security":0,"interest_data":0,"interest_networks":0,"interest_programming":0},
    "S03": {"group_enc":0,"is_library_goer":0,"is_sports_active":1,"is_late_starter":0,"is_canteen_social":0,"is_research_oriented":0,"is_introverted":0,"is_punctual":0,"is_creative":0,"is_disciplined":1,"is_office_regular":0,"is_discussion_lover":0,"interest_ml_ai":0,"interest_web":0,"interest_security":0,"interest_data":0,"interest_networks":0,"interest_programming":1},
    "S04": {"group_enc":0,"is_library_goer":0,"is_sports_active":0,"is_late_starter":1,"is_canteen_social":0,"is_research_oriented":0,"is_introverted":0,"is_punctual":0,"is_creative":0,"is_disciplined":0,"is_office_regular":0,"is_discussion_lover":0,"interest_ml_ai":0,"interest_web":0,"interest_security":1,"interest_data":0,"interest_networks":0,"interest_programming":0},
    "S05": {"group_enc":0,"is_library_goer":0,"is_sports_active":0,"is_late_starter":0,"is_canteen_social":0,"is_research_oriented":1,"is_introverted":0,"is_punctual":1,"is_creative":0,"is_disciplined":0,"is_office_regular":0,"is_discussion_lover":0,"interest_ml_ai":0,"interest_web":0,"interest_security":0,"interest_data":0,"interest_networks":1,"interest_programming":0},
    "S06": {"group_enc":0,"is_library_goer":1,"is_sports_active":0,"is_late_starter":0,"is_canteen_social":0,"is_research_oriented":0,"is_introverted":1,"is_punctual":0,"is_creative":0,"is_disciplined":0,"is_office_regular":0,"is_discussion_lover":0,"interest_ml_ai":0,"interest_web":0,"interest_security":0,"interest_data":1,"interest_networks":0,"interest_programming":0},
    "S07": {"group_enc":1,"is_library_goer":0,"is_sports_active":0,"is_late_starter":0,"is_canteen_social":0,"is_research_oriented":0,"is_introverted":0,"is_punctual":1,"is_creative":0,"is_disciplined":0,"is_office_regular":0,"is_discussion_lover":1,"interest_ml_ai":1,"interest_web":0,"interest_security":0,"interest_data":0,"interest_networks":0,"interest_programming":0},
    "S08": {"group_enc":1,"is_library_goer":0,"is_sports_active":0,"is_late_starter":0,"is_canteen_social":1,"is_research_oriented":0,"is_introverted":0,"is_punctual":0,"is_creative":1,"is_disciplined":0,"is_office_regular":0,"is_discussion_lover":0,"interest_ml_ai":0,"interest_web":1,"interest_security":0,"interest_data":0,"interest_networks":0,"interest_programming":0},
    "S09": {"group_enc":1,"is_library_goer":0,"is_sports_active":1,"is_late_starter":0,"is_canteen_social":0,"is_research_oriented":0,"is_introverted":0,"is_punctual":1,"is_creative":0,"is_disciplined":0,"is_office_regular":0,"is_discussion_lover":0,"interest_ml_ai":0,"interest_web":0,"interest_security":0,"interest_data":0,"interest_networks":1,"interest_programming":0},
    "S10": {"group_enc":1,"is_library_goer":1,"is_sports_active":0,"is_late_starter":0,"is_canteen_social":0,"is_research_oriented":0,"is_introverted":0,"is_punctual":0,"is_creative":0,"is_disciplined":0,"is_office_regular":0,"is_discussion_lover":0,"interest_ml_ai":0,"interest_web":0,"interest_security":0,"interest_data":1,"interest_networks":0,"interest_programming":0},
    "S11": {"group_enc":1,"is_library_goer":0,"is_sports_active":0,"is_late_starter":1,"is_canteen_social":0,"is_research_oriented":0,"is_introverted":0,"is_punctual":0,"is_creative":1,"is_disciplined":0,"is_office_regular":0,"is_discussion_lover":0,"interest_ml_ai":0,"interest_web":0,"interest_security":0,"interest_data":0,"interest_networks":0,"interest_programming":1},
    "S12": {"group_enc":1,"is_library_goer":0,"is_sports_active":0,"is_late_starter":0,"is_canteen_social":1,"is_research_oriented":0,"is_introverted":1,"is_punctual":0,"is_creative":0,"is_disciplined":0,"is_office_regular":0,"is_discussion_lover":0,"interest_ml_ai":0,"interest_web":1,"interest_security":0,"interest_data":0,"interest_networks":0,"interest_programming":0},
    "S13": {"group_enc":2,"is_library_goer":0,"is_sports_active":0,"is_late_starter":0,"is_canteen_social":0,"is_research_oriented":1,"is_introverted":0,"is_punctual":0,"is_creative":0,"is_disciplined":1,"is_office_regular":0,"is_discussion_lover":0,"interest_ml_ai":1,"interest_web":0,"interest_security":0,"interest_data":0,"interest_networks":0,"interest_programming":0},
    "S14": {"group_enc":2,"is_library_goer":0,"is_sports_active":0,"is_late_starter":0,"is_canteen_social":0,"is_research_oriented":0,"is_introverted":0,"is_punctual":1,"is_creative":1,"is_disciplined":0,"is_office_regular":0,"is_discussion_lover":0,"interest_ml_ai":0,"interest_web":0,"interest_security":0,"interest_data":0,"interest_networks":0,"interest_programming":1},
    "S15": {"group_enc":2,"is_library_goer":0,"is_sports_active":1,"is_late_starter":0,"is_canteen_social":0,"is_research_oriented":0,"is_introverted":0,"is_punctual":0,"is_creative":0,"is_disciplined":0,"is_office_regular":0,"is_discussion_lover":0,"interest_ml_ai":0,"interest_web":0,"interest_security":1,"interest_data":0,"interest_networks":0,"interest_programming":0},
    "S16": {"group_enc":2,"is_library_goer":1,"is_sports_active":0,"is_late_starter":0,"is_canteen_social":0,"is_research_oriented":0,"is_introverted":1,"is_punctual":0,"is_creative":0,"is_disciplined":0,"is_office_regular":0,"is_discussion_lover":0,"interest_ml_ai":0,"interest_web":0,"interest_security":0,"interest_data":1,"interest_networks":0,"interest_programming":0},
    "S17": {"group_enc":2,"is_library_goer":0,"is_sports_active":0,"is_late_starter":0,"is_canteen_social":1,"is_research_oriented":0,"is_introverted":0,"is_punctual":1,"is_creative":0,"is_disciplined":0,"is_office_regular":0,"is_discussion_lover":0,"interest_ml_ai":0,"interest_web":0,"interest_security":0,"interest_data":0,"interest_networks":1,"interest_programming":0},
    "S18": {"group_enc":2,"is_library_goer":1,"is_sports_active":0,"is_late_starter":0,"is_canteen_social":0,"is_research_oriented":1,"is_introverted":0,"is_punctual":0,"is_creative":0,"is_disciplined":0,"is_office_regular":0,"is_discussion_lover":0,"interest_ml_ai":1,"interest_web":0,"interest_security":0,"interest_data":0,"interest_networks":0,"interest_programming":0},
    "S19": {"group_enc":3,"is_library_goer":0,"is_sports_active":0,"is_late_starter":0,"is_canteen_social":0,"is_research_oriented":0,"is_introverted":0,"is_punctual":1,"is_creative":0,"is_disciplined":0,"is_office_regular":0,"is_discussion_lover":0,"interest_ml_ai":0,"interest_web":0,"interest_security":1,"interest_data":0,"interest_networks":0,"interest_programming":0},
    "S20": {"group_enc":3,"is_library_goer":0,"is_sports_active":0,"is_late_starter":0,"is_canteen_social":0,"is_research_oriented":1,"is_introverted":0,"is_punctual":0,"is_creative":0,"is_disciplined":1,"is_office_regular":0,"is_discussion_lover":0,"interest_ml_ai":1,"interest_web":0,"interest_security":0,"interest_data":0,"interest_networks":0,"interest_programming":0},
    "S21": {"group_enc":3,"is_library_goer":0,"is_sports_active":1,"is_late_starter":1,"is_canteen_social":0,"is_research_oriented":0,"is_introverted":0,"is_punctual":0,"is_creative":0,"is_disciplined":0,"is_office_regular":0,"is_discussion_lover":0,"interest_ml_ai":0,"interest_web":0,"interest_security":0,"interest_data":0,"interest_networks":0,"interest_programming":1},
    "S22": {"group_enc":3,"is_library_goer":0,"is_sports_active":0,"is_late_starter":0,"is_canteen_social":1,"is_research_oriented":0,"is_introverted":0,"is_punctual":0,"is_creative":1,"is_disciplined":0,"is_office_regular":0,"is_discussion_lover":0,"interest_ml_ai":0,"interest_web":1,"interest_security":0,"interest_data":0,"interest_networks":0,"interest_programming":0},
    "S23": {"group_enc":3,"is_library_goer":1,"is_sports_active":0,"is_late_starter":0,"is_canteen_social":0,"is_research_oriented":0,"is_introverted":0,"is_punctual":1,"is_creative":0,"is_disciplined":0,"is_office_regular":0,"is_discussion_lover":0,"interest_ml_ai":0,"interest_web":0,"interest_security":0,"interest_data":0,"interest_networks":1,"interest_programming":0},
    "S24": {"group_enc":3,"is_library_goer":0,"is_sports_active":0,"is_late_starter":0,"is_canteen_social":0,"is_research_oriented":0,"is_introverted":1,"is_punctual":0,"is_creative":0,"is_disciplined":0,"is_office_regular":0,"is_discussion_lover":0,"interest_ml_ai":0,"interest_web":0,"interest_security":0,"interest_data":1,"interest_networks":0,"interest_programming":0},
    "S25": {"group_enc":4,"is_library_goer":0,"is_sports_active":1,"is_late_starter":0,"is_canteen_social":0,"is_research_oriented":0,"is_introverted":0,"is_punctual":0,"is_creative":1,"is_disciplined":0,"is_office_regular":0,"is_discussion_lover":0,"interest_ml_ai":0,"interest_web":0,"interest_security":0,"interest_data":0,"interest_networks":0,"interest_programming":1},
    "S26": {"group_enc":4,"is_library_goer":0,"is_sports_active":0,"is_late_starter":0,"is_canteen_social":0,"is_research_oriented":1,"is_introverted":0,"is_punctual":1,"is_creative":0,"is_disciplined":0,"is_office_regular":0,"is_discussion_lover":0,"interest_ml_ai":1,"interest_web":0,"interest_security":0,"interest_data":0,"interest_networks":0,"interest_programming":0},
    "S27": {"group_enc":4,"is_library_goer":0,"is_sports_active":0,"is_late_starter":0,"is_canteen_social":1,"is_research_oriented":0,"is_introverted":0,"is_punctual":0,"is_creative":1,"is_disciplined":0,"is_office_regular":0,"is_discussion_lover":0,"interest_ml_ai":0,"interest_web":1,"interest_security":0,"interest_data":0,"interest_networks":0,"interest_programming":0},
    "S28": {"group_enc":4,"is_library_goer":1,"is_sports_active":0,"is_late_starter":0,"is_canteen_social":0,"is_research_oriented":0,"is_introverted":1,"is_punctual":0,"is_creative":0,"is_disciplined":0,"is_office_regular":0,"is_discussion_lover":0,"interest_ml_ai":0,"interest_web":1,"interest_security":0,"interest_data":0,"interest_networks":0,"interest_programming":0},
    "S29": {"group_enc":4,"is_library_goer":0,"is_sports_active":0,"is_late_starter":0,"is_canteen_social":0,"is_research_oriented":0,"is_introverted":0,"is_punctual":0,"is_creative":0,"is_disciplined":1,"is_office_regular":0,"is_discussion_lover":0,"interest_ml_ai":0,"interest_web":0,"interest_security":1,"interest_data":0,"interest_networks":0,"interest_programming":0},
    "S30": {"group_enc":4,"is_library_goer":1,"is_sports_active":0,"is_late_starter":0,"is_canteen_social":0,"is_research_oriented":0,"is_introverted":0,"is_punctual":1,"is_creative":0,"is_disciplined":0,"is_office_regular":0,"is_discussion_lover":0,"interest_ml_ai":0,"interest_web":0,"interest_security":0,"interest_data":1,"interest_networks":0,"interest_programming":0},
}

MENTOR_PROFILES = {
    "M01": {"group_enc":0,"is_library_goer":0,"is_sports_active":0,"is_late_starter":0,"is_canteen_social":0,"is_research_oriented":0,"is_punctual":1,"is_office_regular":1,"is_discussion_lover":0},
    "M02": {"group_enc":1,"is_library_goer":1,"is_sports_active":0,"is_late_starter":0,"is_canteen_social":0,"is_research_oriented":1,"is_punctual":0,"is_office_regular":0,"is_discussion_lover":0},
    "M03": {"group_enc":2,"is_library_goer":0,"is_sports_active":0,"is_late_starter":0,"is_canteen_social":1,"is_research_oriented":0,"is_punctual":0,"is_office_regular":0,"is_discussion_lover":0},
    "M04": {"group_enc":3,"is_library_goer":0,"is_sports_active":0,"is_late_starter":1,"is_canteen_social":0,"is_research_oriented":1,"is_punctual":0,"is_office_regular":0,"is_discussion_lover":0},
    "M05": {"group_enc":4,"is_library_goer":0,"is_sports_active":1,"is_late_starter":0,"is_canteen_social":0,"is_research_oriented":0,"is_punctual":1,"is_office_regular":0,"is_discussion_lover":0},
}

# ============================================================
#  IN-MEMORY STORES (reset on server restart)
# ============================================================

# WebSocket connections: person_id -> WebSocket
active_connections: dict = {}

# Live GPS: person_id -> {lat, lng, shared_at, is_sharing}
live_locations: dict = {}

# Messages: "S01_M01" -> [{id, from, to, text, ts}]
messages: dict = {}

# Meeting requests: request_id -> {request}
meeting_requests: dict = {}

# Attendance: "M01_S01_2024-07-01" -> {present: bool, marked_by, ts}
attendance_log: dict = {}

# Prediction history: person_id -> [{prediction}]
prediction_history: dict = {}

# Push notification queue: person_id -> [{notification}]
notification_queue: dict = {}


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


# ============================================================
#  NEW SERVICE ENDPOINTS
# ============================================================

# ── Profiles ─────────────────────────────────────────────

@app.get("/people/profiles", tags=["Profiles"])
def list_profiles():
    """Fixed behavioural traits per person. Frontend caches this
    and auto-fills prediction requests — never send all-zero traits."""
    return {"student_profiles": STUDENT_PROFILES, "mentor_profiles": MENTOR_PROFILES}


# ── Prediction History ────────────────────────────────────

def save_to_history(person_id: str, prediction: dict):
    if person_id not in prediction_history:
        prediction_history[person_id] = []
    prediction_history[person_id].insert(0, prediction)
    prediction_history[person_id] = prediction_history[person_id][:50]  # keep last 50


@app.get("/history/{person_id}", tags=["History"])
def get_history(person_id: str):
    """Returns last 50 predictions for a person."""
    if person_id not in person_id_map:
        raise HTTPException(status_code=404, detail=f"Unknown person: {person_id}")
    return {
        "person_id": person_id,
        "count": len(prediction_history.get(person_id, [])),
        "history": prediction_history.get(person_id, []),
    }


@app.delete("/history/{person_id}", tags=["History"])
def clear_history(person_id: str):
    prediction_history.pop(person_id, None)
    return {"cleared": True}


# ── GPS / Live Location ───────────────────────────────────

class LocationShareRequest(BaseModel):
    person_id: str
    latitude:  float = Field(..., ge=-90,  le=90)
    longitude: float = Field(..., ge=-180, le=180)
    is_sharing: bool = True

@app.post("/location/share", tags=["GPS"])
async def share_location(req: LocationShareRequest):
    """Voluntarily share or stop sharing live GPS location."""
    if req.person_id not in person_id_map:
        raise HTTPException(status_code=404, detail=f"Unknown person: {req.person_id}")
    now = datetime.now()
    hour = now.hour
    if req.is_sharing and not (8 <= hour <= 17):
        raise HTTPException(status_code=400, detail="Location sharing only available during college hours (8 AM – 5 PM).")
    live_locations[req.person_id] = {
        "person_id":  req.person_id,
        "latitude":   req.latitude,
        "longitude":  req.longitude,
        "is_sharing": req.is_sharing,
        "shared_at":  now.isoformat(),
    }
    # Push update to WebSocket connections
    await _broadcast_to_group(req.person_id, {
        "type": "location_update",
        "person_id": req.person_id,
        "latitude": req.latitude,
        "longitude": req.longitude,
        "is_sharing": req.is_sharing,
    })
    return {"status": "ok", "is_sharing": req.is_sharing}


@app.get("/location/live/{person_id}", tags=["GPS"])
def get_live_location(person_id: str):
    """Returns live GPS if sharing, otherwise falls back to last prediction."""
    if person_id not in person_id_map:
        raise HTTPException(status_code=404, detail=f"Unknown person: {person_id}")
    live = live_locations.get(person_id)
    if live and live.get("is_sharing"):
        return {"source": "live_gps", **live}
    last = prediction_history.get(person_id, [])
    if last:
        return {"source": "prediction", "last_prediction": last[0]}
    return {"source": "none", "person_id": person_id}


@app.delete("/location/share/{person_id}", tags=["GPS"])
async def stop_sharing(person_id: str):
    """Stop sharing live location."""
    if person_id in live_locations:
        live_locations[person_id]["is_sharing"] = False
    await _broadcast_to_group(person_id, {"type": "location_stopped", "person_id": person_id})
    return {"status": "stopped"}


# ── Messaging ─────────────────────────────────────────────

class MessageRequest(BaseModel):
    from_id: str
    to_id:   str
    text:    str = Field(..., min_length=1, max_length=1000)

def _chat_key(a: str, b: str) -> str:
    """Deterministic key regardless of who sends first."""
    return "_".join(sorted([a, b]))

@app.post("/messages/send", tags=["Messaging"])
async def send_message(req: MessageRequest):
    """Send a message from student to their assigned mentor or vice versa."""
    for pid in [req.from_id, req.to_id]:
        if pid not in person_id_map:
            raise HTTPException(status_code=404, detail=f"Unknown person: {pid}")
    # Validate the pair is actually assigned
    if req.from_id.startswith("S"):
        sinfo = student_map.get(req.from_id, {})
        if sinfo.get("mentor_id") != req.to_id:
            raise HTTPException(status_code=403, detail="Students can only message their assigned mentor.")
    elif req.from_id.startswith("M"):
        minfo = mentor_map.get(req.from_id, {})
        if req.to_id not in minfo.get("students", []):
            raise HTTPException(status_code=403, detail="Mentors can only message their own mentees.")

    msg = {
        "id":        str(uuid.uuid4()),
        "from_id":   req.from_id,
        "to_id":     req.to_id,
        "text":      req.text,
        "timestamp": datetime.now().isoformat(),
        "read":      False,
    }
    key = _chat_key(req.from_id, req.to_id)
    messages.setdefault(key, []).insert(0, msg)
    messages[key] = messages[key][:200]  # keep last 200 messages

    # Push via WebSocket if recipient is connected
    if req.to_id in active_connections:
        try:
            await active_connections[req.to_id].send_json({"type": "new_message", **msg})
        except Exception:
            pass
    # Add push notification
    _add_notification(req.to_id, "message", f"New message from {req.from_id}", msg["id"])
    return {"status": "sent", "message_id": msg["id"]}


@app.get("/messages/{person_a}/{person_b}", tags=["Messaging"])
def get_messages(person_a: str, person_b: str, limit: int = 50):
    """Get conversation history between two people."""
    key = _chat_key(person_a, person_b)
    msgs = messages.get(key, [])
    return {"key": key, "count": len(msgs), "messages": msgs[:limit]}


@app.patch("/messages/read/{person_a}/{person_b}", tags=["Messaging"])
def mark_read(person_a: str, person_b: str):
    """Mark all messages in a conversation as read."""
    key = _chat_key(person_a, person_b)
    for m in messages.get(key, []):
        m["read"] = True
    return {"status": "ok"}


@app.get("/messages/unread/{person_id}", tags=["Messaging"])
def unread_count(person_id: str):
    """Get total unread message count for a person."""
    total = 0
    for key, msgs in messages.items():
        if person_id in key:
            total += sum(1 for m in msgs if m["to_id"] == person_id and not m["read"])
    return {"person_id": person_id, "unread": total}


# ── Meeting Requests ──────────────────────────────────────

class MeetingRequest(BaseModel):
    student_id: str
    mentor_id:  str
    topic:      str = Field(..., min_length=1, max_length=200)
    preferred_time: Optional[str] = None   # e.g. "Tuesday 2PM"
    note:       Optional[str] = None

class MeetingResponse(BaseModel):
    request_id:    str
    status:        str           # approved / declined
    suggested_time: Optional[str] = None
    mentor_note:   Optional[str] = None

@app.post("/meeting/request", tags=["Meetings"])
async def create_meeting_request(req: MeetingRequest):
    """Student sends a meeting request to their assigned mentor."""
    sinfo = student_map.get(req.student_id, {})
    if sinfo.get("mentor_id") != req.mentor_id:
        raise HTTPException(status_code=403, detail="Student is not assigned to this mentor.")
    rid = str(uuid.uuid4())
    meeting_requests[rid] = {
        "request_id":     rid,
        "student_id":     req.student_id,
        "student_name":   sinfo.get("student_name", req.student_id),
        "mentor_id":      req.mentor_id,
        "topic":          req.topic,
        "preferred_time": req.preferred_time,
        "note":           req.note,
        "status":         "pending",
        "created_at":     datetime.now().isoformat(),
        "responded_at":   None,
        "suggested_time": None,
        "mentor_note":    None,
    }
    # Notify mentor
    if req.mentor_id in active_connections:
        try:
            await active_connections[req.mentor_id].send_json({
                "type": "meeting_request", "request_id": rid,
                "from": req.student_id, "topic": req.topic,
            })
        except Exception:
            pass
    _add_notification(req.mentor_id, "meeting", f"Meeting request from {req.student_id}: {req.topic}", rid)
    return {"status": "created", "request_id": rid}


@app.get("/meeting/requests/{mentor_id}", tags=["Meetings"])
def get_meeting_requests(mentor_id: str, status: Optional[str] = None):
    """Mentor views all meeting requests. Filter by status=pending/approved/declined."""
    reqs = [r for r in meeting_requests.values() if r["mentor_id"] == mentor_id]
    if status:
        reqs = [r for r in reqs if r["status"] == status]
    reqs.sort(key=lambda r: r["created_at"], reverse=True)
    return {"mentor_id": mentor_id, "count": len(reqs), "requests": reqs}


@app.get("/meeting/my_requests/{student_id}", tags=["Meetings"])
def get_student_requests(student_id: str):
    """Student views their own meeting requests."""
    reqs = [r for r in meeting_requests.values() if r["student_id"] == student_id]
    reqs.sort(key=lambda r: r["created_at"], reverse=True)
    return {"student_id": student_id, "count": len(reqs), "requests": reqs}


@app.patch("/meeting/{request_id}/respond", tags=["Meetings"])
async def respond_to_meeting(request_id: str, resp: MeetingResponse):
    """Mentor approves or declines a meeting request."""
    if request_id not in meeting_requests:
        raise HTTPException(status_code=404, detail="Meeting request not found.")
    r = meeting_requests[request_id]
    r["status"]         = resp.status
    r["suggested_time"] = resp.suggested_time
    r["mentor_note"]    = resp.mentor_note
    r["responded_at"]   = datetime.now().isoformat()
    # Notify student
    sid = r["student_id"]
    if sid in active_connections:
        try:
            await active_connections[sid].send_json({
                "type": "meeting_response", "request_id": request_id,
                "status": resp.status, "suggested_time": resp.suggested_time,
            })
        except Exception:
            pass
    emoji = "✅" if resp.status == "approved" else "❌"
    _add_notification(sid, "meeting", f"{emoji} Meeting {resp.status} by mentor", request_id)
    return {"status": "updated", "request": r}


# ── Attendance ────────────────────────────────────────────

class AttendanceRequest(BaseModel):
    mentor_id:  str
    student_id: str
    date:       str   # ISO date e.g. "2024-07-01"
    present:    bool
    note:       Optional[str] = None

@app.post("/attendance/mark", tags=["Attendance"])
def mark_attendance(req: AttendanceRequest):
    """Mentor marks a mentee present or absent for a given date."""
    minfo = mentor_map.get(req.mentor_id, {})
    if req.student_id not in minfo.get("students", []):
        raise HTTPException(status_code=403, detail="Student not in this mentor's group.")
    key = f"{req.mentor_id}_{req.student_id}_{req.date}"
    attendance_log[key] = {
        "mentor_id":  req.mentor_id,
        "student_id": req.student_id,
        "date":       req.date,
        "present":    req.present,
        "note":       req.note,
        "marked_at":  datetime.now().isoformat(),
    }
    return {"status": "marked", "key": key, "present": req.present}


@app.get("/attendance/{mentor_id}", tags=["Attendance"])
def get_attendance(mentor_id: str, date: Optional[str] = None):
    """Mentor views attendance log. Optionally filter by date."""
    records = [v for k, v in attendance_log.items() if v["mentor_id"] == mentor_id]
    if date:
        records = [r for r in records if r["date"] == date]
    records.sort(key=lambda r: r["date"], reverse=True)
    return {"mentor_id": mentor_id, "count": len(records), "records": records}


@app.get("/attendance/student/{student_id}", tags=["Attendance"])
def get_student_attendance(student_id: str):
    """Student views their own attendance record."""
    records = [v for k, v in attendance_log.items() if v["student_id"] == student_id]
    records.sort(key=lambda r: r["date"], reverse=True)
    present = sum(1 for r in records if r["present"])
    return {
        "student_id": student_id,
        "total_marked": len(records),
        "present": present,
        "absent": len(records) - present,
        "records": records,
    }


# ── Push Notifications ────────────────────────────────────

def _add_notification(person_id: str, ntype: str, message: str, ref_id: str = ""):
    notification_queue.setdefault(person_id, []).insert(0, {
        "id":         str(uuid.uuid4()),
        "type":       ntype,
        "message":    message,
        "ref_id":     ref_id,
        "created_at": datetime.now().isoformat(),
        "read":       False,
    })
    notification_queue[person_id] = notification_queue[person_id][:50]


@app.get("/notifications/{person_id}", tags=["Notifications"])
def get_notifications(person_id: str, unread_only: bool = False):
    """Get notifications for a person."""
    notifs = notification_queue.get(person_id, [])
    if unread_only:
        notifs = [n for n in notifs if not n["read"]]
    return {"person_id": person_id, "count": len(notifs), "notifications": notifs}


@app.patch("/notifications/{person_id}/read", tags=["Notifications"])
def mark_notifications_read(person_id: str):
    """Mark all notifications as read."""
    for n in notification_queue.get(person_id, []):
        n["read"] = True
    return {"status": "ok"}


# ── WebSocket ─────────────────────────────────────────────

async def _broadcast_to_group(person_id: str, payload: dict):
    """Send a message to all people in the same mentor-student group."""
    peers = set()
    if person_id.startswith("S"):
        sinfo = student_map.get(person_id, {})
        mid = sinfo.get("mentor_id")
        if mid:
            peers.add(mid)
            minfo = mentor_map.get(mid, {})
            peers.update(minfo.get("students", []))
    elif person_id.startswith("M"):
        minfo = mentor_map.get(person_id, {})
        peers.update(minfo.get("students", []))
    peers.discard(person_id)
    for pid in peers:
        if pid in active_connections:
            try:
                await active_connections[pid].send_json(payload)
            except Exception:
                active_connections.pop(pid, None)


@app.websocket("/ws/{person_id}")
async def websocket_endpoint(websocket: WebSocket, person_id: str):
    """
    WebSocket connection per person.
    Handles: real-time messages, live location updates, notifications.

    Connect: ws://localhost:8000/ws/{person_id}
    On connect: server sends any pending notifications.
    Client can send JSON: {"type": "ping"} to keep alive.
    """
    if person_id not in person_id_map:
        await websocket.close(code=4004)
        return

    await websocket.accept()
    active_connections[person_id] = websocket

    # Send pending notifications on connect
    pending = [n for n in notification_queue.get(person_id, []) if not n["read"]]
    if pending:
        await websocket.send_json({"type": "pending_notifications", "notifications": pending})

    try:
        while True:
            data = await websocket.receive_json()
            if data.get("type") == "ping":
                await websocket.send_json({"type": "pong"})
    except WebSocketDisconnect:
        active_connections.pop(person_id, None)
        # Clear live location on disconnect
        if person_id in live_locations:
            live_locations[person_id]["is_sharing"] = False


# ── Override predict endpoints to save history ────────────
# Monkey-patch: wrap original predict routes to auto-save history.
# We do this by adding history saving directly in the predict functions.
# The history saving is injected via a middleware-style approach.

from fastapi import Request
from fastapi.responses import JSONResponse
import json as _json

_original_routes = {r.path: r for r in app.routes}

@app.middleware("http")
async def history_middleware(request: Request, call_next):
    response = await call_next(request)
    path = request.url.path
    if path in ("/predict/student", "/predict/mentor") and request.method == "POST":
        try:
            body = await request.body()
            req_data = _json.loads(body)
            pid = req_data.get("person_id", "")
            # Re-read response body
            resp_body = b""
            async for chunk in response.body_iterator:
                resp_body += chunk
            resp_data = _json.loads(resp_body)
            entry = {
                **resp_data,
                "queried_at": datetime.now().isoformat(),
            }
            save_to_history(pid, entry)
            return JSONResponse(content=resp_data, status_code=response.status_code,
                                headers=dict(response.headers))
        except Exception:
            pass
    return response

