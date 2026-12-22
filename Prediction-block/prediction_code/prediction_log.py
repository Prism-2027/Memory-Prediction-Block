"""Append-only log of every prediction, one JSON object per line (JSONL).

Why: (1) the feedback loop can later compare what we PREDICTED with what the user DID,
(2) every refusal and every score is kept for audit and debugging, (3) evaluation data builds up.

Two kinds of lines in the same file, nothing is ever rewritten or deleted:
  {"type": "prediction", "prediction_id": ..., "situation_id": ..., "prediction": {...}, ...}
  {"type": "outcome",    "prediction_id": ..., "selected_action_type": ..., "user_feedback_score": ...}

Rules (one situation = one prediction = one feedback):
  * a situation_id can be logged only once  -> DuplicateSituationError
  * a prediction_id can get only one outcome -> DuplicateFeedbackError
  * an outcome for an unknown prediction_id  -> KeyError

Link key: prediction_id (also sits in action_block_input.json -> prediction.prediction_id).
The action block's FeedbackRecord has no prediction_id, so outcomes can also be matched by situation_id.
The log holds personal data (snapshots): keep output/ out of git (it is in .gitignore).
"""
import os
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional


class DuplicateSituationError(Exception):
    """This situation_id already has a prediction in the log."""


class DuplicateFeedbackError(Exception):
    """This prediction already has its feedback in the log."""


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
        """Logs one prediction. A second prediction for the same situation_id is refused."""
        sid = record["situation_id"]
        for rec in self.read_lines():
            if rec.get("type") == "prediction" and rec.get("situation_id") == sid:
                raise DuplicateSituationError(
                    f"situation {sid} is already logged with prediction {rec.get('prediction_id')}")
        self._append(record)

    def record_outcome(self, prediction_id: str, selected_action_type: str,
                       user_feedback_score: Optional[int] = None, comment: Optional[str] = None) -> None:
        """Call this when the action block reports what the user actually chose. Only one per prediction."""
        lines = self.read_lines()
        if not any(r.get("type") == "prediction" and r.get("prediction_id") == prediction_id for r in lines):
            raise KeyError(f"unknown prediction_id {prediction_id}")
        if any(r.get("type") == "outcome" and r.get("prediction_id") == prediction_id for r in lines):
            raise DuplicateFeedbackError(f"prediction {prediction_id} already has its feedback")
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
        """Every prediction with its outcome merged in (outcome = None until the user acted)."""
        lines = self.read_lines()
        outcome_of: Dict[str, Dict[str, Any]] = {}
        for rec in lines:
            if rec.get("type") == "outcome":
                outcome_of.setdefault(rec["prediction_id"], rec)     # first one only: one feedback per prediction
        result = []
        for rec in lines:
            if rec.get("type") != "prediction":
                continue
            oc = outcome_of.get(rec["prediction_id"])
            top = (rec["prediction"].get("top_predicted_action") or {}).get("action_type")
            rec = {**rec, "outcome": None if oc is None else {
                **oc, "top1_matched": (oc["selected_action_type"] == top) if top else None}}
            result.append(rec)
        return result

    def get(self, prediction_id: str) -> Optional[Dict[str, Any]]:
        return next((p for p in self.predictions() if p["prediction_id"] == prediction_id), None)


class MongoPredictionLog:
    """One document per situation: _id = situation_id, so MongoDB itself refuses a second prediction for it."""

    def __init__(self, uri=None, db_name=None, collection="Prediction_Log", client=None):
        if client is None:
            uri = uri or os.environ.get("MONGODB_URI")
            if not uri:
                raise RuntimeError("MONGODB_URI is not set (put it in .env)")
            from pymongo import MongoClient
            client = MongoClient(uri, serverSelectionTimeoutMS=8000)
        db = client[db_name or os.environ.get("PREDICTION_LOG_DB", "PredictionLog")]
        self.col = db[collection]
        self.col.create_index("prediction_id")     # outcomes arrive with prediction_id (the action block's FeedbackRecord has none)
        self.col.create_index("user_id")
        self.col.create_index("logged_at")

    def append(self, record):
        from pymongo.errors import DuplicateKeyError
        doc = json.loads(json.dumps(record, ensure_ascii=False, default=str))   # BSON-safe plain JSON
        doc["_id"] = doc["situation_id"]
        doc["outcomes"] = []
        try:
            self.col.insert_one(doc)
        except DuplicateKeyError:
            raise DuplicateSituationError(f"situation {doc['situation_id']} is already logged")

    def record_outcome(self, prediction_id, selected_action_type, user_feedback_score=None, comment=None):
        doc = self.col.find_one({"prediction_id": prediction_id}, {"outcomes": 1})
        if doc is None:
            raise KeyError(f"unknown prediction_id {prediction_id}")
        if doc.get("outcomes"):
            raise DuplicateFeedbackError(f"prediction {prediction_id} already has its feedback")
        res = self.col.update_one({"_id": doc["_id"], "outcomes.0": {"$exists": False}}, {"$push": {"outcomes": {
            "logged_at": _now(), "selected_action_type": selected_action_type,
            "user_feedback_score": user_feedback_score, "comment": comment}}})
        if res.matched_count == 0:                 # another request won the race
            raise DuplicateFeedbackError(f"prediction {prediction_id} already has its feedback")

    def get(self, prediction_id):
        return self.col.find_one({"prediction_id": prediction_id})
