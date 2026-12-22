"""
api.py — Perception-to-Prediction HTTP Endpoint Server (Starlette + Uvicorn)

Connects an external Perception Module (Situation Appraiser) to PersonaMemory
and the Deterministic Prediction Block.

Run:
    .venv/bin/uvicorn api:app --host 0.0.0.0 --port 8000 --reload
"""

from __future__ import annotations

import os
from contextlib import asynccontextmanager
from typing import Any

from starlette.applications import Starlette
from starlette.middleware import Middleware
from starlette.middleware.cors import CORSMiddleware
from starlette.requests import Request
from starlette.responses import JSONResponse
from starlette.routing import Route

from engine import (
    DEFAULT_READ_DB,
    DEFAULT_WRITE_DB,
    MONGODB_URI,
    OPENROUTER_API_KEY,
    OPENROUTER_MODEL,
    create_mongo_client,
    fetch_memory,
    log_prediction_event,
    next_situation_id,
    normalize_perception_snapshot,
    predict_actions,
    update_memory,
)


def _get_client(app_obj: Starlette):
    client = getattr(app_obj.state, "mongo_client", None)
    if client is None:
        if not MONGODB_URI:
            raise RuntimeError("MONGODB_URI is missing in .env")
        client = create_mongo_client(MONGODB_URI)
        app_obj.state.mongo_client = client
    return client


@asynccontextmanager
async def lifespan(app_obj: Starlette):
    if MONGODB_URI:
        try:
            app_obj.state.mongo_client = create_mongo_client(MONGODB_URI)
        except Exception:
            app_obj.state.mongo_client = None
    yield
    client = getattr(app_obj.state, "mongo_client", None)
    if client is not None:
        client.close()


async def root(request: Request) -> JSONResponse:
    return JSONResponse({
        "service": "Samsung PRISM • PersonaMemory Prediction API",
        "endpoints": {
            "GET /health": "Check API, MongoDB Atlas, and LLM status",
            "POST /predict": "Send perception JSON -> fetch memory -> return ranked action prediction",
            "POST /perception/predict": "Alias for POST /predict",
            "POST /feedback": "Submit chosen action & rating (1-5) to update PersonaMemory",
            "GET /predictions/recent": "Fetch recent logged predictions",
        },
    })


async def health(request: Request) -> JSONResponse:
    try:
        client = _get_client(request.app)
        client.admin.command("ping")
        mongo_ok = True
        mongo_err = None
    except Exception as exc:
        mongo_ok = False
        mongo_err = str(exc)

    return JSONResponse(
        {
            "status": "ok" if mongo_ok else "degraded",
            "mongodb_connected": mongo_ok,
            "mongodb_error": mongo_err,
            "read_db": DEFAULT_READ_DB,
            "write_db": DEFAULT_WRITE_DB,
            "llm_mode": f"openrouter ({OPENROUTER_MODEL})" if OPENROUTER_API_KEY else "offline_heuristic",
        },
        status_code=200 if mongo_ok else 503,
    )


async def predict_endpoint(request: Request) -> JSONResponse:
    """
    Main endpoint joining Perception Module -> Memory -> Prediction Block.
    Accepts any JSON body (full PRISM Perception schema, situation_snapshot.json, or flat JSON).
    """
    try:
        payload = await request.json()
    except Exception:
        return JSONResponse({"error": "Invalid JSON body."}, status_code=400)

    if not isinstance(payload, dict):
        return JSONResponse({"error": "Request body must be a JSON object."}, status_code=400)

    read_db = str(request.query_params.get("read_db") or payload.get("read_db") or DEFAULT_READ_DB)
    user_id = str(request.query_params.get("user_id") or payload.get("user_id") or "USER_001")
    temperature = float(request.query_params.get("temperature") or payload.get("temperature") or 1.0)
    should_log = str(request.query_params.get("log", "true")).lower() != "false"

    try:
        client = _get_client(request.app)
        if not payload.get("situation_id") and not (isinstance(payload.get("snapshot"), dict) and payload["snapshot"].get("situation_id")):
            payload = {**payload, "situation_id": next_situation_id(client, read_db)}
        snapshot = normalize_perception_snapshot(payload, default_user_id=user_id)
        memory = fetch_memory(client, read_db, snapshot["user_id"], snapshot)
        prediction = predict_actions(snapshot, memory, temperature=temperature)

        if should_log:
            log_prediction_event(client, snapshot, prediction, source="api_endpoint", db_name=read_db)

        clean_snapshot = {k: v for k, v in snapshot.items() if k != "raw_perception"}
        return JSONResponse({
            "prediction": prediction,
            "normalized_snapshot": clean_snapshot,
            "logged": should_log,
        })
    except Exception as exc:
        return JSONResponse({"error": str(exc)}, status_code=500)


async def feedback_endpoint(request: Request) -> JSONResponse:
    """
    Feedback endpoint to close the learning loop after an action is executed.
    Expects JSON with:
      - chosen_action (required)
      - feedback_score (1-5, default 5)
      - emotional_valence ("positive" | "neutral" | "negative", default "positive")
      - prediction_id (optional: loads snapshot & prediction from PredictionLog)
      - snapshot / prediction (optional if prediction_id is provided)
    """
    try:
        payload: dict[str, Any] = await request.json()
    except Exception:
        return JSONResponse({"error": "Invalid JSON body."}, status_code=400)

    chosen_action = payload.get("chosen_action")
    if not chosen_action:
        return JSONResponse({"error": "`chosen_action` is required."}, status_code=400)

    write_db = str(payload.get("write_db") or DEFAULT_WRITE_DB)
    feedback_score = int(payload.get("feedback_score", 5))
    emotional_valence = str(payload.get("emotional_valence", "positive"))
    user_comment = payload.get("user_comment")

    try:
        client = _get_client(request.app)
        snapshot = payload.get("snapshot")
        prediction = payload.get("prediction")
        prediction_id = payload.get("prediction_id")

        if prediction_id and (not snapshot or not prediction):
            logged_doc = client[write_db]["Prediction_Log"].find_one({"_id": prediction_id})
            if not logged_doc:
                return JSONResponse({"error": f"Prediction `{prediction_id}` not found in {write_db}.Prediction_Log."}, status_code=404)
            snapshot = snapshot or logged_doc.get("normalized_snapshot") or normalize_perception_snapshot(logged_doc.get("snapshot", {}))
            if not prediction:
                ab = logged_doc.get("action_block_input") or {}
                prediction = {"recommendations": ab.get("recommended_actions", [])}

        if not snapshot or not prediction:
            return JSONResponse(
                {"error": "Provide either `prediction_id` or both `snapshot` and `prediction`."},
                status_code=400,
            )

        res = update_memory(
            client,
            write_db=write_db,
            snapshot=snapshot,
            prediction=prediction,
            chosen_action=chosen_action,
            feedback_score=feedback_score,
            emotional_valence=emotional_valence,
            user_comment=user_comment,
        )
        return JSONResponse({"status": "updated", **res})
    except Exception as exc:
        return JSONResponse({"error": str(exc)}, status_code=500)


async def recent_predictions(request: Request) -> JSONResponse:
    limit = min(int(request.query_params.get("limit", 15)), 50)
    source_filter = request.query_params.get("source")
    db_name = str(request.query_params.get("db") or DEFAULT_WRITE_DB)
    try:
        client = _get_client(request.app)
        query: dict[str, Any] = {}
        if source_filter:
            query["source"] = source_filter
        docs = list(client[db_name]["Prediction_Log"].find(query).sort("logged_at", -1).limit(limit))
        items = []
        for d in docs:
            ab = (d.get("action_block_input") or {}).get("prediction") or {}
            items.append({
                "prediction_id": d.get("_id"),
                "situation_id": d.get("situation_id"),
                "source": d.get("source", "batch"),
                "status": ab.get("status"),
                "top_action": (ab.get("top_predicted_action") or {}).get("action_type"),
                "confidence": (d.get("prediction") or {}).get("confidence"),
                "logged_at": d.get("logged_at"),
            })
        return JSONResponse({"count": len(items), "predictions": items})
    except Exception as exc:
        return JSONResponse({"error": str(exc)}, status_code=500)


routes = [
    Route("/", root, methods=["GET"]),
    Route("/health", health, methods=["GET"]),
    Route("/predict", predict_endpoint, methods=["POST"]),
    Route("/perception/predict", predict_endpoint, methods=["POST"]),
    Route("/feedback", feedback_endpoint, methods=["POST"]),
    Route("/predictions/recent", recent_predictions, methods=["GET"]),
]

middleware = [
    Middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"]),
]

app = Starlette(debug=False, routes=routes, middleware=middleware, lifespan=lifespan)

if __name__ == "__main__":
    import uvicorn

    port = int(os.getenv("API_PORT", "8000"))
    uvicorn.run("api:app", host="0.0.0.0", port=port, reload=False)
