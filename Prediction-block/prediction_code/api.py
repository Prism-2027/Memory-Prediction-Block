"""HTTP wrapper so the action block can call the predictor.
  uvicorn prediction_code.api:app --port 8010
POST /predict  body: {"snapshot": {...Situation Snapshot...}}  ->  PredictionOutput JSON
POST /outcome  body: {"prediction_id": ..., "selected_action_type": ..., "user_feedback_score": 1-5}  ->  {"ok": true}
Env: STORE=json|mongo (default json), MEMORY_DIR (json only, default data/persona_A), EMBEDDER=local|none (default local),
LOG_TO_MONGO=1 (save every prediction to MongoDB), plus the .env keys.
The engine (embedding model + LLM clients) is built on the first request."""
import logging
import os
from typing import Optional

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from prediction_code.action_block_adapter import to_action_block
from prediction_code.engine import build_engine
from prediction_code.predict import predict
from prediction_code.prediction_log import (DuplicateFeedbackError, DuplicateSituationError, MongoPredictionLog,
                                            make_record)
from prediction_code.schemas import PredictionOutput

load_dotenv()
app = FastAPI(title="Prediction Block")
_engine = None
_log = None


def get_engine():
    global _engine
    if _engine is None:
        _engine = build_engine(os.environ.get("MEMORY_DIR", "data/persona_A"),
                               os.environ.get("EMBEDDER", "local"),
                               os.environ.get("STORE", "json"))
    return _engine


def get_log():
    global _log
    if _log is None:
        _log = MongoPredictionLog()
    return _log


class PredictRequest(BaseModel):
    snapshot: dict


class OutcomeRequest(BaseModel):
    prediction_id: str
    selected_action_type: str
    user_feedback_score: Optional[int] = None
    comment: Optional[str] = None


@app.get("/health")
def health():
    return {"ok": True}


@app.post("/predict", response_model=PredictionOutput)
def predict_endpoint(req: PredictRequest):
    try:
        store, labeler, drafter = get_engine()
    except (OSError, ValueError, RuntimeError) as exc:
        raise HTTPException(status_code=503, detail=str(exc))
    out = predict(req.snapshot, store, labeler, drafter)
    if os.environ.get("LOG_TO_MONGO") == "1":
        try:                                    # a logging failure must never break the prediction
            payload = to_action_block(out, req.snapshot)
            model = getattr(getattr(labeler, "client", None), "model", None) or os.environ.get("PREDICTOR_MODEL")
            get_log().append(make_record(out, req.snapshot, payload, os.environ.get("STORE", "json"),
                                         os.environ.get("EMBEDDER", "local"), model))
        except DuplicateSituationError as exc:      # one situation = one prediction: the first one stays
            logging.warning("prediction not logged: %s", exc)
        except Exception as exc:
            logging.warning("prediction log failed: %s", exc)
    return out


@app.post("/outcome")
def outcome_endpoint(req: OutcomeRequest):
    """The action block reports what the user actually chose."""
    try:
        get_log().record_outcome(req.prediction_id, req.selected_action_type,
                                 req.user_feedback_score, req.comment)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    except DuplicateFeedbackError as exc:          # one prediction = one feedback
        raise HTTPException(status_code=409, detail=str(exc))
    except Exception as exc:
        raise HTTPException(status_code=503, detail=f"log unavailable: {exc}")
    return {"ok": True}