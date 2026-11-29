"""Append-only log of every prediction, one JSON object per line (JSONL).

Why: (1) the feedback loop can later compare what we PREDICTED with what the user DID,
(2) every refusal and every score is kept for audit and debugging, (3) evaluation data builds up.

Two kinds of lines in the same file, nothing is ever rewritten or deleted:
  {"type": "prediction", "prediction_id": ..., "prediction": {...full output incl. refusal...}, ...}
  {"type": "outcome",    "prediction_id": ..., "selected_action_type": ..., "user_feedback_score": ...}

Link key: prediction_id (also sits in action_block_input.json -> prediction.prediction_id).
The action block's FeedbackRecord has no prediction_id, so outcomes can also be matched by situation_id.
The log holds personal data (snapshots): keep output/ out of git (it is in .gitignore).
"""
import os
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def make_record(out, snapshot: Dict[str, Any], payload: Dict[str, Any], memory_source: str,
                embedder: str, model: Optional[str]) -> Dict[str, Any]:
    return {"type": "prediction", "prediction_id": out.prediction_id, "situation_id": out.situation_id,
            "user_id": out.user_id, "logged_at": _now(),
            "run": {"memory_source": memory_source, "embedder": embedder, "model": model,
                    "schema_version": out.schema_version},
            "snapshot": snapshot, "prediction": out.model_dump(), "action_block_input": payload}


class JsonlPredictionLog:
    def __init__(self, path: str = "output/predictions.jsonl"):
        self.path = Path(path)

    def _append(self, record: Dict[str, Any]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

    def append(self, record: Dict[str, Any]) -> None:
        self._append(record)

    def record_outcome(self, prediction_id: str, selected_action_type: str,
                       user_feedback_score: Optional[int] = None, comment: Optional[str] = None) -> None:
        """Call this when the action block reports what the user actually chose."""
        self._append({"type": "outcome", "prediction_id": prediction_id, "logged_at": _now(),
                      "selected_action_type": selected_action_type,
                      "user_feedback_score": user_feedback_score, "comment": comment})

    def read_lines(self) -> List[Dict[str, Any]]:
        if not self.path.exists():
            return []
        out = []
        for line in self.path.read_text(encoding="utf-8").splitlines():
            try:
                out.append(json.loads(line))
            except ValueError:                       # a half-written or damaged line must not break reading
                continue
        return out

    def predictions(self) -> List[Dict[str, Any]]:
        """Every prediction with its latest outcome merged in (outcome = None until the user acted)."""
        lines = self.read_lines()
        latest: Dict[str, Dict[str, Any]] = {}
        for rec in lines:
            if rec.get("type") == "outcome":
                latest[rec["prediction_id"]] = rec
        result = []
        for rec in lines:
            if rec.get("type") != "prediction":
                continue
            oc = latest.get(rec["prediction_id"])
            top = (rec["prediction"].get("top_predicted_action") or {}).get("action_type")
            rec = {**rec, "outcome": None if oc is None else {
                **oc, "top1_matched": (oc["selected_action_type"] == top) if top else None}}
            result.append(rec)
        return result

    def get(self, prediction_id: str) -> Optional[Dict[str, Any]]:
        return next((p for p in self.predictions() if p["prediction_id"] == prediction_id), None)

  

class MongoPredictionLog:
    def __init__(self, uri=None, db_name=None, collection="Prediction_Log", client=None):
        if client is None:
            uri = uri or os.environ.get("MONGODB_URI")
            if not uri:
                raise RuntimeError("MONGODB_URI is not set (put it in .env)")
            from pymongo import MongoClient
            client = MongoClient(uri, serverSelectionTimeoutMS=8000)
        db = client[db_name or os.environ.get("PREDICTION_LOG_DB", "PredictionLog")]
        self.col = db[collection]
        self.col.create_index("situation_id")      # action block ke FeedbackRecord mein prediction_id nahi hota
        self.col.create_index("user_id")
        self.col.create_index("logged_at")

    def append(self, record):
        doc = json.loads(json.dumps(record, ensure_ascii=False, default=str))   # BSON-safe plain JSON
        doc["_id"] = doc["prediction_id"]
        doc["outcomes"] = []
        self.col.replace_one({"_id": doc["_id"]}, doc, upsert=True)

    def record_outcome(self, prediction_id, selected_action_type, user_feedback_score=None, comment=None):
        res = self.col.update_one({"_id": prediction_id}, {"$push": {"outcomes": {
            "logged_at": _now(), "selected_action_type": selected_action_type,
            "user_feedback_score": user_feedback_score, "comment": comment}}})
        if res.matched_count == 0:
            raise KeyError(f"unknown prediction_id {prediction_id}")

    def get(self, prediction_id):
        return self.col.find_one({"_id": prediction_id})