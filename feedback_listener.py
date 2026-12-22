"""
feedback_listener.py — Real-Time MongoDB Change Stream Worker (Interruption-Driven)

Watches `<db>.Feedback` for newly inserted documents from the external Action Block team.
Whenever Action Block inserts a feedback document:
  1. Wakes up immediately via MongoDB Atlas Change Streams (<200ms latency, ~0% idle CPU)
  2. Matches `Perception` and `Prediction_Log` via `situation_id` (and `prediction_id` if present)
  3. Atomically claims the `Feedback` document (`processed: true`) to prevent double-processing
  4. Inserts a full live episode into `Episodic_Memory` with the ACTUAL action executed by Action Block
  5. Applies live EMA updates to `Relationship_Memory` and S/K updates to `Value_Model`
  6. Appends the outcome to `Prediction_Log`

Also runs a catch-up sweep on startup for any unprocessed `Feedback` docs inserted while offline.

Usage:
    # Run continuously as background listener:
    .venv/bin/python feedback_listener.py

    # One-time catch-up sweep only (process any pending Feedback docs and exit):
    .venv/bin/python feedback_listener.py --once
"""

from __future__ import annotations

import argparse
import signal
import sys
import time
from typing import Any

from pymongo.errors import PyMongoError

from engine import (
    DEFAULT_WRITE_DB,
    MONGODB_URI,
    create_mongo_client,
    process_feedback_document,
    process_unprocessed_feedback,
)

_STOP_REQUESTED = False


def _handle_signal(signum: int, _frame: Any) -> None:
    global _STOP_REQUESTED
    _STOP_REQUESTED = True
    print(f"\n[feedback_listener] Received signal {signum}. Shutting down gracefully...", flush=True)


def _log_result(res: dict[str, Any]) -> None:
    status = res.get("status")
    if status == "already_processed":
        print(
            f"[feedback_listener] Skipped already-processed feedback={res.get('feedback_id')} "
            f"(episode={res.get('episode_id')})",
            flush=True,
        )
        return
    if status != "processed":
        print(f"[feedback_listener] Ignored feedback: {res}", flush=True)
        return

    mu = res.get("memory_updates") or {}
    rel_new = mu.get("updated_relationship_scores") or {}
    upd_vals = mu.get("updated_values") or []
    print(
        f"[feedback_listener] PROCESSED situation={res.get('situation_id')} | "
        f"feedback={res.get('feedback_id')} | actual_action={res.get('actual_action_type')} "
        f"(rank={res.get('selected_rank')}, top1={res.get('top_1_matched')}) -> "
        f"episode={res.get('episode_id')} | rel_ema={rel_new} | updated_values={[v['value_id'] for v in upd_vals]}",
        flush=True,
    )


def watch_feedback(db_name: str, once: bool = False) -> None:
    if not MONGODB_URI:
        raise SystemExit("ERROR: MONGODB_URI missing in .env")

    client = create_mongo_client(MONGODB_URI)
    print(f"[feedback_listener] Connected to MongoDB Atlas (db={db_name}).", flush=True)

    # 1. Startup Catch-Up Sweep (process anything inserted while listener was offline)
    pending_results = process_unprocessed_feedback(client, db_name=db_name)
    if pending_results:
        print(f"[feedback_listener] Startup catch-up processed {len(pending_results)} pending feedback doc(s).", flush=True)
        for r in pending_results:
            _log_result(r)
    else:
        print("[feedback_listener] Startup catch-up: 0 unprocessed feedback docs.", flush=True)

    if once:
        client.close()
        return

    # 2. Real-Time Change Stream (Interruption-Driven)
    pipeline = [{"$match": {"operationType": "insert"}}]
    resume_token = None
    col = client[db_name]["Feedback"]

    print(f"[feedback_listener] Watching {db_name}.Feedback for real-time Action Block inserts (Ctrl+C to stop)...", flush=True)

    try:
        while not _STOP_REQUESTED:
            try:
                watch_kwargs: dict[str, Any] = {"full_document": "updateLookup", "max_await_time_ms": 2000}
                if resume_token is not None:
                    watch_kwargs["resume_after"] = resume_token

                with col.watch(pipeline, **watch_kwargs) as stream:
                    while not _STOP_REQUESTED and stream.alive:
                        change = stream.try_next()
                        resume_token = stream.resume_token
                        if change is None:
                            continue
                        full_doc = change.get("fullDocument")
                        if not full_doc:
                            continue
                        if full_doc.get("processed") is True:
                            continue
                        res = process_feedback_document(client, db_name, full_doc)
                        _log_result(res)
            except PyMongoError as exc:
                if _STOP_REQUESTED:
                    break
                print(f"[feedback_listener] Stream interrupted ({exc}); reconnecting in 3s...", flush=True)
                time.sleep(3)
                # Catch up any inserts missed during reconnect
                for r in process_unprocessed_feedback(client, db_name=db_name):
                    _log_result(r)
    finally:
        client.close()
        print("[feedback_listener] Closed MongoDB connection.", flush=True)


def main() -> None:
    signal.signal(signal.SIGINT, _handle_signal)
    signal.signal(signal.SIGTERM, _handle_signal)

    parser = argparse.ArgumentParser(description="Real-time Change Stream worker for PersonaMemory.Feedback")
    parser.add_argument("--db", default=DEFAULT_WRITE_DB, help=f"MongoDB database name (default: {DEFAULT_WRITE_DB})")
    parser.add_argument("--once", action="store_true", help="Run one catch-up sweep and exit")
    args = parser.parse_args()

    watch_feedback(db_name=args.db, once=args.once)


if __name__ == "__main__":
    main()
