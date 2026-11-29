import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))   # run from anywhere: finds the prediction_block package

import json, requests

snap = json.load(open("data/snapshots/snapshot_busy.json", encoding="utf-8"))
r = requests.post("http://localhost:8010/predict", json={"snapshot": snap}, timeout=120)
print("predict:", r.status_code)
out = r.json()
print("prediction_id:", out["prediction_id"])

r2 = requests.post("http://localhost:8010/outcome", json={
    "prediction_id": out["prediction_id"],
    "selected_action_type": "silence_call",
    "user_feedback_score": 4})
print("outcome:", r2.status_code, r2.json())