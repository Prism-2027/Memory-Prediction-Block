"""Small read-only API for inspecting the memory and prediction endpoints."""

from __future__ import annotations

import os

from fastapi import FastAPI, HTTPException, Query
from pymongo import MongoClient

from .rebuild_learning_phase import select_best_recommendation, select_prediction


app = FastAPI(title="PersonaMemory API", version="1.0")
ALLOWED_MEMORY_COLLECTIONS = {
    "episodic": "Episodic_Memory",
    "relationships": "Relationship_Memory",
    "values": "Value_Model",
    "hard-rules": "Hard_Rules",
}


def database():
    uri = os.environ.get("MONGODB_URI")
    if not uri:
        raise HTTPException(status_code=500, detail="MONGODB_URI is not configured.")
    return MongoClient(uri, serverSelectionTimeoutMS=10_000)


@app.get("/persona-memory/{memory_type}")
def persona_memory(memory_type: str, user_id: str | None = Query(default=None), limit: int = Query(default=20, le=100)):
    """Endpoint 1: retrieve source PersonaMemory records by type."""
    collection = ALLOWED_MEMORY_COLLECTIONS.get(memory_type)
    if not collection:
        raise HTTPException(status_code=404, detail=f"Choose one of: {', '.join(ALLOWED_MEMORY_COLLECTIONS)}")
    client = database()
    try:
        query = {"user_id": user_id} if user_id else {}
        records = list(client["PersonaMemory"][collection].find(query).limit(limit))
        return {"database": "PersonaMemory", "collection": collection, "count": len(records), "records": records}
    finally:
        client.close()


@app.get("/prediction-log/{situation_id}/best")
def best_prediction(situation_id: str):
    """Endpoint 2: return the top-confidence prediction and its best recommendation (all ranks)."""
    client = database()
    try:
        logs = list(client["PredictionLog"]["Prediction_Log"].find({"type": "prediction", "situation_id": situation_id}))
        if not logs:
            raise HTTPException(status_code=404, detail="No prediction exists for this situation.")
        prediction = select_prediction(logs)
        selected = select_best_recommendation(prediction)
        return {
            "database": "PredictionLog",
            "situation_id": situation_id,
            "prediction_id": prediction["prediction"]["prediction_id"],
            "confidence": prediction["prediction"].get("confidence"),
            "selected_recommendation": selected,
        }
    finally:
        client.close()
