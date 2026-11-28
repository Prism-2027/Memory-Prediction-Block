"""HTTP wrapper so the action block can call the predictor.
  uvicorn api:app --port 8010
POST /predict  body: {"snapshot": {...Situation Snapshot...}}  ->  PredictionOutput JSON
Env: STORE=json|mongo (default json), MEMORY_DIR (json only, default data/persona_A), EMBEDDER=local|none (default local), plus the .env keys.
The engine (embedding model + LLM clients) is built on the first request."""
import os

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from engine import build_engine
from predict import predict
from schemas import PredictionOutput

load_dotenv()
app = FastAPI(title="Prediction Block")
_engine = None


def get_engine():
    global _engine
    if _engine is None:
        _engine = build_engine(os.environ.get("MEMORY_DIR", "data/persona_A"),
                               os.environ.get("EMBEDDER", "local"),
                               os.environ.get("STORE", "json"))
    return _engine


class PredictRequest(BaseModel):
    snapshot: dict


@app.get("/health")
def health():
    return {"ok": True}


@app.post("/predict", response_model=PredictionOutput)
def predict_endpoint(req: PredictRequest):
    try:
        store, labeler, drafter = get_engine()
    except (OSError, ValueError, RuntimeError) as exc:
        raise HTTPException(status_code=503, detail=str(exc))
    return predict(req.snapshot, store, labeler, drafter)