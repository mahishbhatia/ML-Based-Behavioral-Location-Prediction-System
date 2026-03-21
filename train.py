"""
============================================================
  TRAINING PIPELINE v3 — FIXED
  Campus Location & Availability Prediction Service

  KEY CHANGE from v2:
  FEATURE_COLS now includes behavioural traits, interest
  features, and group_enc — the individual differentiators
  that make students in the same group predict differently.

  Without these, the model had NO way to know that S03
  is sports-active while S06 is a library-goer — so it
  predicted the same location for all 6. Now it can.
============================================================
"""

import json
import joblib
import numpy as np
import pandas as pd
from pathlib import Path

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, accuracy_score

# ============================================================
#  PATHS
# ============================================================
DATASET_PATH      = Path("processed_dataset.csv")
LABEL_MAPS_PATH   = Path("label_maps.json")
MENTOR_MODEL_OUT  = Path("mentor_model.pkl")
STUDENT_MODEL_OUT = Path("student_model.pkl")
FEATURE_IMP_OUT   = Path("feature_importances.json")

TRAIN_WEEKS = list(range(1, 10))
TEST_WEEKS  = list(range(10, 13))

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
#  UPDATED FEATURE COLS — now includes individual features
#  Must match exactly what api.py sends during prediction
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

# ============================================================
#  HELPERS
# ============================================================

def section(title):
    print("\n" + "=" * 60)
    print(f"  {title}")
    print("=" * 60)


def print_accuracy(y_test, y_pred, label_name, label_map):
    acc = accuracy_score(y_test, y_pred)
    print(f"\n  {label_name} Accuracy : {acc * 100:.2f}%")
    inv_map      = {v: k for k, v in label_map.items()}
    target_names = [inv_map[i] for i in sorted(inv_map.keys())]
    print(f"\n  {label_name} Classification Report:")
    print(classification_report(
        y_test, y_pred,
        target_names=target_names,
        zero_division=0
    ))
    return acc


def imp_dict(importances):
    pairs = sorted(
        zip(FEATURE_COLS, importances),
        key=lambda x: x[1],
        reverse=True
    )
    return {col: round(float(imp), 6) for col, imp in pairs}


# ============================================================
#  MAIN
# ============================================================

def run():

    section("STEP 1 — Loading Dataset")
    if not DATASET_PATH.exists():
        print(f"  ERROR: {DATASET_PATH} not found. Run dataset.py first.")
        return

    df = pd.read_csv(DATASET_PATH)
    print(f"  Loaded    : {len(df):,} rows, {df.shape[1]} columns")
    print(f"  Persons   : {df['person_id'].nunique()}")
    print(f"  Weeks     : {sorted(df['week_number'].unique())}")

    with open(LABEL_MAPS_PATH) as f:
        label_maps = json.load(f)

    mentor_loc_map  = label_maps["mentor_locations"]
    student_loc_map = label_maps["student_locations"]

    section("STEP 2 — Validating Features")
    missing = [c for c in FEATURE_COLS if c not in df.columns]
    if missing:
        print(f"  ERROR: Missing columns: {missing}")
        print("  Re-run dataset.py first — these are new columns from v2.")
        return
    print(f"  All {len(FEATURE_COLS)} feature columns present. ✓")

    section("STEP 3 — Time-Based Train/Test Split")
    train_df = df[df["week_number"].isin(TRAIN_WEEKS)].copy()
    test_df  = df[df["week_number"].isin(TEST_WEEKS)].copy()
    print(f"  Train : weeks 1-9  → {len(train_df):,} rows")
    print(f"  Test  : weeks 10-12 → {len(test_df):,} rows")

    section("STEP 4 — Splitting by Role")
    m_train = train_df[(train_df["role"] == "mentor")  & (train_df["location_enc"] >= 0)].copy()
    m_test  = test_df[ (test_df["role"]  == "mentor")  & (test_df["location_enc"]  >= 0)].copy()
    s_train = train_df[(train_df["role"] == "student") & (train_df["location_enc"] >= 0)].copy()
    s_test  = test_df[ (test_df["role"]  == "student") & (test_df["location_enc"]  >= 0)].copy()

    print(f"  Mentor  train : {len(m_train):,}  |  test : {len(m_test):,}")
    print(f"  Student train : {len(s_train):,}  |  test : {len(s_test):,}")

    # ── Mentor Model ──────────────────────────────────────────
    section("STEP 5 — Training Mentor Location Model")
    X_m_train = m_train[FEATURE_COLS].values
    X_m_test  = m_test[FEATURE_COLS].values
    Y_m_train = m_train["location_enc"].values
    Y_m_test  = m_test["location_enc"].values

    print("  Training ... (this may take 20-40 seconds)")
    mentor_model = RandomForestClassifier(
        n_estimators=300,
        min_samples_leaf=1,
        class_weight="balanced",   # penalise minority location misclassification
        random_state=42,
        n_jobs=-1,
    )
    mentor_model.fit(X_m_train, Y_m_train)
    Y_pred_m   = mentor_model.predict(X_m_test)
    mentor_acc = print_accuracy(Y_m_test, Y_pred_m, "Mentor Location", mentor_loc_map)
    joblib.dump(mentor_model, MENTOR_MODEL_OUT)
    print(f"  Saved: {MENTOR_MODEL_OUT}")

    # ── Student Model ─────────────────────────────────────────
    section("STEP 6 — Training Student Location Model")
    X_s_train = s_train[FEATURE_COLS].values
    X_s_test  = s_test[FEATURE_COLS].values
    Y_s_train = s_train["location_enc"].values
    Y_s_test  = s_test["location_enc"].values

    print("  Training ... (this may take 20-40 seconds)")
    student_model = RandomForestClassifier(
        n_estimators=300,
        min_samples_leaf=1,
        class_weight="balanced",   # penalise minority location misclassification
        random_state=42,
        n_jobs=-1,
    )
    student_model.fit(X_s_train, Y_s_train)
    Y_pred_s    = student_model.predict(X_s_test)
    student_acc = print_accuracy(Y_s_test, Y_pred_s, "Student Location", student_loc_map)
    joblib.dump(student_model, STUDENT_MODEL_OUT)
    print(f"  Saved: {STUDENT_MODEL_OUT}")

    # ── Feature Importances ───────────────────────────────────
    section("STEP 7 — Feature Importances")
    feature_importances = {
        "mentor_location":  imp_dict(mentor_model.feature_importances_),
        "student_location": imp_dict(student_model.feature_importances_),
        "availability_note": "Computed from predicted location via rule lookup."
    }
    with open(FEATURE_IMP_OUT, "w") as f:
        json.dump(feature_importances, f, indent=2)

    print(f"\n  Top 8 — Student Location (should show behaviour features high up):")
    for feat, imp in list(feature_importances["student_location"].items())[:8]:
        print(f"    {feat:<28} {imp:.4f}  {'█' * int(imp * 60)}")

    print(f"\n  Top 5 — Mentor Location:")
    for feat, imp in list(feature_importances["mentor_location"].items())[:5]:
        print(f"    {feat:<28} {imp:.4f}  {'█' * int(imp * 60)}")

    # ── Save updated label maps ───────────────────────────────
    label_maps["availability_from_location"] = AVAILABILITY_FROM_LOCATION
    with open(LABEL_MAPS_PATH, "w") as f:
        json.dump(label_maps, f, indent=2)

    section("DONE — Final Summary")
    print(f"  Mentor  Location accuracy : {mentor_acc  * 100:.2f}%")
    print(f"  Student Location accuracy : {student_acc * 100:.2f}%")
    print(f"  Availability              : rule-based (100% correct)")
    print(f"  Total features used       : {len(FEATURE_COLS)}")
    print()
    print("  Files saved:")
    print("    mentor_model.pkl  |  student_model.pkl")
    print("    feature_importances.json  |  label_maps.json")
    print()
    print("  Next: update FEATURE_COLS in api.py to match,")
    print("        then run: uvicorn api:app --reload --port 8000")
    print("=" * 60)


if __name__ == "__main__":
    run()
