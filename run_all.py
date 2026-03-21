"""
============================================================
  run_all.py — ONE-CLICK FULL PIPELINE LAUNCHER
  Campus Location & Availability Prediction Service

  What this does (in order):
    1. generate_dataset.py   → raw CSV data
    2. dataset.py            → processed_dataset.csv + label_maps.json
    3. train.py              → mentor_model.pkl + student_model.pkl
    4. uvicorn api:app       → FastAPI on http://localhost:8000
    5. flutter run -d chrome → Flutter web app

  Usage:
    python run_all.py

  Optional flags:
    --skip-data    Skip steps 1-2 (reuse existing dataset)
    --skip-train   Skip steps 1-3 (reuse existing models)
    --skip-flutter Skip step 5  (API only, no Flutter)
    --port 8080    Use a different port (default: 8000)

  Example (reuse old models, just restart API + Flutter):
    python run_all.py --skip-train
============================================================
"""

import subprocess
import sys
import time
import os
import argparse
import signal
from pathlib import Path

# ── Colour helpers (works on Windows 10+, macOS, Linux) ──────────────────────
GREEN  = "\033[92m"
YELLOW = "\033[93m"
RED    = "\033[91m"
CYAN   = "\033[96m"
BOLD   = "\033[1m"
RESET  = "\033[0m"

def banner(text):
    print(f"\n{BOLD}{CYAN}{'=' * 60}{RESET}")
    print(f"{BOLD}{CYAN}  {text}{RESET}")
    print(f"{BOLD}{CYAN}{'=' * 60}{RESET}")

def ok(text):   print(f"  {GREEN}✓  {text}{RESET}")
def info(text): print(f"  {YELLOW}»  {text}{RESET}")
def err(text):  print(f"  {RED}✗  {text}{RESET}", file=sys.stderr)

# ── Argument parsing ──────────────────────────────────────────────────────────
parser = argparse.ArgumentParser(description="Full pipeline launcher")
parser.add_argument("--skip-data",    action="store_true", help="Skip dataset generation (steps 1-2)")
parser.add_argument("--skip-train",   action="store_true", help="Skip training (steps 1-3)")
parser.add_argument("--skip-flutter", action="store_true", help="Don't launch Flutter app")
parser.add_argument("--port",         type=int, default=8000, help="API port (default: 8000)")
args = parser.parse_args()

# ── Locate project root (directory containing this script) ────────────────────
ROOT = Path(__file__).parent.resolve()
os.chdir(ROOT)
info(f"Working directory: {ROOT}")

# ── Helper: run a Python script and exit loudly on failure ────────────────────
def run_script(script_name: str, step: str):
    banner(step)
    script_path = ROOT / script_name
    if not script_path.exists():
        err(f"{script_name} not found in {ROOT}")
        sys.exit(1)

    result = subprocess.run(
        [sys.executable, str(script_path)],
        cwd=str(ROOT),
    )
    if result.returncode != 0:
        err(f"{script_name} failed with exit code {result.returncode}")
        sys.exit(result.returncode)
    ok(f"{script_name} completed successfully")

# ── Helper: check a file exists before proceeding ────────────────────────────
def require_file(path: Path, hint: str):
    if not path.exists():
        err(f"Required file missing: {path}")
        err(f"Hint: {hint}")
        sys.exit(1)

# ─────────────────────────────────────────────────────────────────────────────
#  STEP 1 — generate_dataset.py
# ─────────────────────────────────────────────────────────────────────────────
if args.skip_train:
    info("--skip-train set: skipping steps 1-3 (dataset + training)")
    require_file(ROOT / "mentor_model.pkl",   "run without --skip-train first")
    require_file(ROOT / "student_model.pkl",  "run without --skip-train first")
    require_file(ROOT / "label_maps.json",    "run without --skip-train first")
elif args.skip_data:
    info("--skip-data set: skipping steps 1-2 (dataset generation)")
    require_file(ROOT / "processed_dataset.csv", "run without --skip-data first")
    require_file(ROOT / "label_maps.json",        "run without --skip-data first")
    run_script("train.py", "STEP 3 — Training ML Models")
else:
    run_script("generate_dataset.py", "STEP 1 — Generating Raw Dataset")
    run_script("dataset.py",          "STEP 2 — Processing Dataset")
    run_script("train.py",            "STEP 3 — Training ML Models")

# ─────────────────────────────────────────────────────────────────────────────
#  STEP 4 — Start FastAPI (uvicorn) as a background process
# ─────────────────────────────────────────────────────────────────────────────
banner("STEP 4 — Starting FastAPI Server")

api_cmd = [
    sys.executable, "-m", "uvicorn",
    "api:app",
    "--reload",
    "--port", str(args.port),
    "--host", "0.0.0.0",
]

info(f"Command: {' '.join(api_cmd)}")

api_proc = subprocess.Popen(
    api_cmd,
    cwd=str(ROOT),
)

# Give uvicorn a moment to boot before launching Flutter
info("Waiting for API to start...")
time.sleep(4)

if api_proc.poll() is not None:
    err("uvicorn exited immediately — check api.py for errors")
    sys.exit(1)

ok(f"API running at http://localhost:{args.port}")
ok(f"Swagger docs: http://localhost:{args.port}/docs")

# ─────────────────────────────────────────────────────────────────────────────
#  STEP 5 — Start Flutter (chrome)
# ─────────────────────────────────────────────────────────────────────────────
flutter_proc = None

if args.skip_flutter:
    info("--skip-flutter set: skipping Flutter launch")
else:
    banner("STEP 5 — Launching Flutter App (Chrome)")

    # Hardcoded Flutter project path
    flutter_root = Path("/Users/mahishbhatia/Desktop/final_prediction_system/final project/campustrack_flutter/campustrack")

    if not (flutter_root / "pubspec.yaml").exists():
        err(f"pubspec.yaml not found at: {flutter_root}")
        err("Double-check the Flutter folder path inside run_all.py")
        info("API is still running. Press Ctrl+C to stop it.")
    else:
        flutter_cmd = ["flutter", "run", "-d", "chrome"]
        info(f"Flutter project: {flutter_root}")
        info(f"Command: {' '.join(flutter_cmd)}")

        flutter_proc = subprocess.Popen(
            flutter_cmd,
            cwd=str(flutter_root),
        )
        ok("Flutter launched — browser should open shortly")

# ─────────────────────────────────────────────────────────────────────────────
#  Keep alive — wait for Ctrl+C, then shut everything down cleanly
# ─────────────────────────────────────────────────────────────────────────────
banner("ALL SERVICES RUNNING")
print(f"""
  {GREEN}API  →  http://localhost:{args.port}{RESET}
  {GREEN}Docs →  http://localhost:{args.port}/docs{RESET}
  {"" if args.skip_flutter else f"{GREEN}App  →  Flutter (Chrome){RESET}"}

  Press {BOLD}Ctrl+C{RESET} to stop everything.
""")

def shutdown(sig=None, frame=None):
    print(f"\n{YELLOW}  Shutting down ...{RESET}")
    if flutter_proc and flutter_proc.poll() is None:
        flutter_proc.terminate()
        flutter_proc.wait()
        ok("Flutter stopped")
    if api_proc.poll() is None:
        api_proc.terminate()
        api_proc.wait()
        ok("API stopped")
    print(f"{GREEN}  Done. Goodbye!{RESET}\n")
    sys.exit(0)

signal.signal(signal.SIGINT,  shutdown)
signal.signal(signal.SIGTERM, shutdown)

# Wait for both processes to finish naturally (they won't unless killed)
try:
    api_proc.wait()
    if flutter_proc:
        flutter_proc.wait()
except KeyboardInterrupt:
    shutdown()
