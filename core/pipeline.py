"""core/pipeline.py — Phase A (Perception + Prediction_Log), Phase B (Feedback processor) & Autopilot."""

from __future__ import annotations

import uuid
from typing import Any

from pymongo import MongoClient, ReturnDocument

from core.config import (
    ACTION_META,
    DEFAULT_WRITE_DB,
    OPENROUTER_MODEL,
    SIGNALS_BY_SUBTYPE,
    SITUATION_TYPE_MAP,
)
from core.db import (
    _build_draft_message,
    build_action_parameters,
    now_iso,
    now_z,
    rel_identity,
)
from core.memory_updates import _recalculate_relationship_and_values
from core.predictor import predict_actions
from core.retrieval import fetch_memory

def store_perception_document(
    client: MongoClient,
    db_name: str,
    snapshot: dict[str, Any],
    caller_name: str = "Contact",
) -> dict[str, Any]:
    """Insert a live situation into `PersonaMemory.Perception` matching existing schema."""
    subtype = str(snapshot.get("subtype", "incoming_call"))
    sit_type = SITUATION_TYPE_MAP.get(subtype, "communication")
    sit_id = str(snapshot["situation_id"])
    user_id = str(snapshot["user_id"])
    caller_id = snapshot.get("caller_id")
    activity = str(snapshot.get("activity", "unknown"))
    act_clean = activity.replace("_", " ")

    call_freq = int(snapshot.get("call_frequency", 2)) if subtype == "incoming_call" else None
    freq_phrase = f"{call_freq} time" if call_freq == 1 else f"{call_freq} times"
    default_triggers = {
        "incoming_call": f"{caller_name} called {freq_phrase} during {snapshot.get('event_title') or act_clean}",
        "incoming_message": f"Incoming message from {caller_name} while {act_clean}",
        "incoming_email": f"Incoming email from {caller_name} during {act_clean}",
        "upcoming_conflict": f"Scheduled event '{snapshot.get('event_title', 'Meeting')}' approaching while {act_clean}",
        "payment_notification": f"UPI payment request received ({caller_name}) while {act_clean}",
        "stress_spike": f"Elevated heart rate & stress spike detected during {act_clean}",
    }
    trigger_summary = snapshot.get("trigger_summary") or default_triggers.get(subtype, f"{subtype} during {act_clean}")

    ctx_summary: dict[str, Any] = {
        "situation_type": sit_type,
        "situation_subtype": subtype,
        "user_activity": activity,
        "stress_level": str(snapshot.get("stress", "unknown")),
        "trigger_summary": trigger_summary,
    }
    if call_freq is not None:
        ctx_summary["call_frequency"] = call_freq

    perception_doc = {
        "_id": {"user_id": user_id, "situation_id": sit_id},
        "situation_id": sit_id,
        "user_id": user_id,
        "context_summary": ctx_summary,
        "entities_involved": [caller_id] if caller_id else [],
        "signals_used": SIGNALS_BY_SUBTYPE.get(subtype, ["calendar_and_schedule.calendar_instances"]),
        "timestamp": now_iso(),
    }
    client[db_name]["Perception"].replace_one({"_id": perception_doc["_id"]}, perception_doc, upsert=True)
    return perception_doc


def log_prediction_event(
    client: MongoClient,
    snapshot: dict[str, Any],
    prediction: dict[str, Any],
    source: str = "ui_autopilot",
    db_name: str = DEFAULT_WRITE_DB,
) -> dict[str, Any]:
    """Persist all possible predictions into `<db_name>.Prediction_Log` (e.g. PersonaMemory.Prediction_Log)."""
    ts = now_iso()
    pred_id = prediction["prediction_id"]
    doc = {
        "_id": pred_id,
        "prediction_id": pred_id,
        "situation_id": snapshot.get("situation_id"),
        "user_id": snapshot.get("user_id"),
        "type": "prediction",
        "source": source,
        "logged_at": ts,
        "run": {
            "memory_source": "mongodb",
            "embedder": prediction.get("embedder_mode", "minilm_local"),
            "model": OPENROUTER_MODEL if prediction.get("labeler_mode") == "openrouter_llm" else "offline_heuristic",
            "schema_version": "1.1",
        },
        "snapshot": snapshot.get("raw_perception") or {k: v for k, v in snapshot.items() if k != "raw_perception"},
        "normalized_snapshot": {k: v for k, v in snapshot.items() if k != "raw_perception"},
        "prediction": {
            "prediction_id": pred_id,
            "situation_id": snapshot.get("situation_id"),
            "user_id": snapshot.get("user_id"),
            "status": prediction["status"],
            "confidence": prediction["confidence"],
            "top_predicted_action": prediction["top_predicted_action"],
            "recommendations": prediction["recommendations"],
            "blocked_actions": prediction.get("blocked_actions", {}),
            "applied_role_rules": prediction.get("applied_role_rules", []),
            "matched_values": prediction.get("matched_values", []),
            "suppressed_values": prediction.get("suppressed_values", []),
            "episodic_memories_used": [e["episode_id"] for e in prediction.get("similar_episodes", [])],
            "missing_information": prediction.get("missing_fields", []),
            "refusal": {
                "refused": prediction["status"] == "refused",
                "reasons": prediction.get("refusal_reasons", []),
            },
            "schema_version": "1.1",
            "debug": {
                "confidence_parts": prediction["confidence_parts"],
                "contributions": prediction["evidence"],
                "similar_episodes": prediction.get("similar_episodes", []),
            },
        },
        "action_block_input": {
            "prediction": {
                "prediction_id": pred_id,
                "situation_id": snapshot.get("situation_id"),
                "status": prediction["status"],
                "confidence": prediction["confidence"],
                "top_predicted_action": prediction["top_predicted_action"],
                "missing_information": prediction.get("missing_fields", []),
                "schema_version": "1.1",
                "refusal": {
                    "refused": prediction["status"] == "refused",
                    "reasons": prediction.get("refusal_reasons", []),
                },
            },
            "recommended_actions": prediction["recommendations"],
            "situation_id": snapshot.get("situation_id"),
        },
        "outcomes": [],
    }
    client[db_name]["Prediction_Log"].replace_one({"_id": pred_id}, doc, upsert=True)
    return doc


def run_prediction_phase(
    client: MongoClient,
    db_name: str,
    snapshot: dict[str, Any],
    temperature: float = 1.0,
) -> dict[str, Any]:
    """
    Phase A (External Action Block Integration):
      1. Store Perception into `<db>.Perception`
      2. Enforce 2-ring call frequency gate for `incoming_call`
      3. Run Memory Retrieval + Prediction Block
      4. Store all possible ranked predictions into `<db>.Prediction_Log` with status='awaiting_feedback'
      5. STOP here and wait for the external Action Block to insert the actual decision into `<db>.Feedback`
         matching `situation_id`.
    """
    user_id = str(snapshot["user_id"])
    caller_id = snapshot.get("caller_id")

    caller_rel = None
    if caller_id:
        caller_rel = client[db_name]["Relationship_Memory"].find_one(
            {"$or": [{"person_id": caller_id}, {"_id": caller_id}]}
        )
    _, caller_name, caller_role = rel_identity(caller_rel) if caller_rel else ("", "Contact", "unknown")

    # 1. Store Perception
    perception_doc = store_perception_document(client, db_name, snapshot, caller_name=caller_name)

    # 2. Call Frequency Gate (< 2 rings -> no action)
    subtype = str(snapshot.get("subtype", "incoming_call"))
    call_freq = int(snapshot.get("call_frequency", 2)) if subtype == "incoming_call" else None
    if subtype == "incoming_call" and call_freq is not None and call_freq < 2:
        return {
            "phase": "no_action",
            "handled": False,
            "reason": "Single call (frequency = 1): PersonaMemory waits until the 2nd ring before taking action.",
            "call_frequency": call_freq,
            "situation_id": str(snapshot["situation_id"]),
            "prediction_id": None,
            "feedback_id": None,
            "episode_id": None,
            "caller_name": caller_name,
            "caller_role": caller_role,
            "perception_doc": perception_doc,
            "prediction_log_doc": None,
            "prediction": None,
            "feedback_doc": None,
            "episodic_doc": None,
            "top_action": None,
            "memory_updates": None,
        }

    # 3. Fetch Memory & Run Prediction
    memory = fetch_memory(client, db_name, user_id, snapshot)
    prediction = predict_actions(snapshot, memory, temperature=temperature)
    prediction_log_doc = log_prediction_event(client, snapshot, prediction, source="ui_external_action_block", db_name=db_name)
    client[db_name]["Prediction_Log"].update_one(
        {"_id": prediction["prediction_id"]},
        {"$set": {"lifecycle_status": "awaiting_feedback"}},
    )
    prediction_log_doc["lifecycle_status"] = "awaiting_feedback"

    return {
        "phase": "awaiting_feedback",
        "handled": False,
        "awaiting_feedback": True,
        "call_frequency": call_freq,
        "situation_id": str(snapshot["situation_id"]),
        "prediction_id": prediction["prediction_id"],
        "feedback_id": None,
        "episode_id": None,
        "caller_name": caller_name,
        "caller_role": caller_role,
        "perception_doc": perception_doc,
        "prediction_log_doc": prediction_log_doc,
        "prediction": prediction,
        "feedback_doc": None,
        "episodic_doc": None,
        "top_action": prediction["recommendations"][0] if prediction.get("recommendations") else None,
        "memory_updates": None,
    }


def process_feedback_document(
    client: MongoClient,
    db_name: str,
    feedback_doc: dict[str, Any],
) -> dict[str, Any]:
    """
    Phase B (Event-Driven / Change Stream or UI Poll Consumer):
      Processes an external Action Block document inserted into `<db>.Feedback`:
        1. Atomically claims the Feedback document (`processed != True`) so it is NEVER double-processed
        2. Matches `Perception` and `Prediction_Log` via `situation_id` (and `prediction_id` if provided)
        3. Uses the ACTUAL `executed_action` chosen by Action Block (computing real `selected_rank` & `top_1_matched`)
        4. Inserts a full `Episodic_Memory_Sample.json`-compliant episode into `<db>.Episodic_Memory`
        5. Runs live EMA updates on `Relationship_Memory` & S/K recalculation on `Value_Model`
        6. Appends outcome to `<db>.Prediction_Log` and stamps `episode_id` & `processed_at` on `<db>.Feedback`
    """
    db = client[db_name]
    fb_oid = feedback_doc.get("_id")
    if fb_oid is None:
        return {"status": "invalid", "error": "Feedback document missing _id"}

    ts_iso = now_iso()
    ts_z = now_z()

    # 1. Atomic idempotency claim (prevents duplicate processing across Change Stream + UI)
    claimed = db["Feedback"].find_one_and_update(
        {"_id": fb_oid, "processed": {"$ne": True}},
        {"$set": {"processed": True, "processing_started_at": ts_iso}},
        return_document=ReturnDocument.AFTER,
    )
    if claimed is None:
        existing_fb = db["Feedback"].find_one({"_id": fb_oid}) or feedback_doc
        ep_id = existing_fb.get("episode_id")
        ep_doc = db["Episodic_Memory"].find_one({"_id": ep_id}) if ep_id else None
        return {
            "status": "already_processed",
            "handled": True,
            "situation_id": existing_fb.get("situation_id"),
            "prediction_id": existing_fb.get("prediction_id"),
            "feedback_id": existing_fb.get("feedback_id") or str(fb_oid),
            "episode_id": ep_id,
            "feedback_doc": existing_fb,
            "episodic_doc": ep_doc,
        }

    try:
        sit_id = claimed.get("situation_id")
        pred_id = claimed.get("prediction_id")
        fb_id = str(claimed.get("feedback_id") or fb_oid)
        user_id = str(claimed.get("user_id") or "USER_001")

        # 2. Match Prediction_Log & Perception by situation_id (preferring prediction_id if given)
        plog = None
        if pred_id:
            plog = db["Prediction_Log"].find_one({"_id": pred_id})
        if plog is None and sit_id:
            plog = db["Prediction_Log"].find_one({"situation_id": sit_id}, sort=[("logged_at", -1)])
        if plog and not pred_id:
            pred_id = str(plog.get("prediction_id") or plog.get("_id"))

        perc = db["Perception"].find_one({"situation_id": sit_id}, sort=[("timestamp", -1)]) if sit_id else None

        # Extract context summary & caller info from Perception or Prediction_Log snapshot
        norm_snap = (plog.get("normalized_snapshot") or {}) if plog else {}
        ctx_summary = (perc.get("context_summary") or {}) if perc else {}
        if not ctx_summary:
            sub = str(norm_snap.get("subtype") or "incoming_call")
            ctx_summary = {
                "situation_type": SITUATION_TYPE_MAP.get(sub, "communication"),
                "situation_subtype": sub,
                "user_activity": str(norm_snap.get("activity") or "unknown"),
                "stress_level": str(norm_snap.get("stress") or "unknown"),
                "trigger_summary": norm_snap.get("trigger_summary") or f"{sub} ({sit_id})",
            }

        entities = list((perc.get("entities_involved") or []) if perc else [])
        if not entities and norm_snap.get("caller_id"):
            entities = [norm_snap["caller_id"]]
        if not entities:
            rec_id = (claimed.get("executed_action") or {}).get("parameters", {}).get("recipient_id")
            if rec_id:
                entities = [rec_id]
        caller_id = entities[0] if entities else None

        caller_rel = db["Relationship_Memory"].find_one({"$or": [{"person_id": caller_id}, {"_id": caller_id}]}) if caller_id else None
        _, caller_name, caller_role = rel_identity(caller_rel) if caller_rel else ("", "Contact", "unknown")

        # 3. Extract ACTUAL Action executed by Action Block
        exec_act = claimed.get("executed_action") or {}
        actual_action_type = str(exec_act.get("action_type") or "unknown")
        actual_action_id = exec_act.get("action_id")
        exec_params = exec_act.get("parameters") or {}
        exec_auto = bool(exec_act.get("executed_automatically", False))

        user_resp = claimed.get("user_response") or {"type": "accepted", "final_draft": None}
        rating = claimed.get("rating")
        comment = claimed.get("comment")
        exec_status = str(claimed.get("execution_status") or "success")
        fail_reason = claimed.get("failure_reason")

        if rating is not None:
            r_val = float(rating)
            valence = "positive" if r_val >= 4 else ("neutral" if r_val == 3 else "negative")
        else:
            valence = "neutral"

        # Match actual action against Prediction_Log ranked recommendations for TRUE rank & top_1_matched
        plog_pred = (plog.get("prediction") or {}) if plog else {}
        plog_recs = (
            plog_pred.get("recommendations")
            or ((plog.get("action_block_input") or {}).get("recommended_actions") if plog else None)
            or []
        )

        selected_rank = None
        for r in plog_recs:
            if r.get("action_type") == actual_action_type or (actual_action_id and r.get("action_id") == actual_action_id):
                selected_rank = r.get("rank")
                if not actual_action_id:
                    actual_action_id = r.get("action_id")
                break

        top_rec = plog_recs[0] if plog_recs else None
        top_1_matched = bool(selected_rank == 1) if selected_rank is not None else False
        resp_type = str(user_resp.get("type") or "accepted")
        if resp_type == "modified":
            sel_source = "user_modified"
        elif top_1_matched and exec_auto:
            sel_source = "system_auto"
        elif top_1_matched:
            sel_source = "system"
        else:
            sel_source = "user"

        recs_formatted = [
            {
                "rank": r.get("rank"),
                "action_id": r.get("action_id"),
                "action_type": r.get("action_type"),
                "description": r.get("description") or ACTION_META.get(r.get("action_type", ""), {}).get("description", ""),
                "preference_score": r.get("preference_score"),
                "reason": r.get("reason", ""),
                "selected": (r.get("action_type") == actual_action_type),
            }
            for r in plog_recs[:3]
        ]

        subtype = str(ctx_summary.get("situation_subtype") or "incoming_call")
        activity = str(ctx_summary.get("user_activity") or "unknown")
        episode_id = f"EP_{uuid.uuid4().hex[:6].upper()}"

        needs_followup = subtype in {"incoming_call", "incoming_message", "incoming_email", "payment_notification"} and actual_action_type not in {"answer_call"}
        followup_action = (
            f"Follow up with {caller_name} after {activity.replace('_', ' ')}"
            if needs_followup and caller_id
            else ("Verify payment request manually" if subtype == "payment_notification" else None)
        )

        tags = list(dict.fromkeys(
            [subtype]
            + ([caller_role] if caller_id else [])
            + [activity]
            + ([f"rank_{selected_rank}_selected"] if selected_rank else ["action_block_override"])
            + (["draft_modified"] if resp_type == "modified" else [])
            + ["action_block_feedback"]
        ))

        learning_note = (
            f"Action Block executed {actual_action_type} (rank #{selected_rank}, top_1_matched={top_1_matched}, "
            f"rating={rating}, response={resp_type}) for {subtype} during {activity}."
        )

        # 4. Insert Live Episodic_Memory document (exact Episodic_Memory_Sample.json schema)
        episodic_doc = {
            "_id": episode_id,
            "schema_version": "1.0",
            "user_id": user_id,
            "situation_id": sit_id,
            "prediction_id": pred_id,
            "feedback_id": fb_id,
            "timestamp": ts_iso,
            "received_at": str(claimed.get("received_at") or ts_z),
            "entities_involved": entities,
            "context_summary": ctx_summary,
            "decision_context": {
                "signals_used": (perc.get("signals_used") if perc else None) or SIGNALS_BY_SUBTYPE.get(subtype, []),
                "episodic_memories_used": plog_pred.get("episodic_memories_used") or [],
            },
            "decision_and_outcome": {
                "recommendations": recs_formatted,
                "top_predicted_action": (
                    {
                        "action_id": top_rec.get("action_id"),
                        "action_type": top_rec.get("action_type"),
                        "preference_score": top_rec.get("preference_score"),
                    }
                    if top_rec
                    else None
                ),
                "selected_action": {
                    "rank": selected_rank,
                    "action_id": actual_action_id,
                    "action_type": actual_action_type,
                    "assigned_rung": selected_rank,
                    "selection_source": sel_source,
                    "executed_automatically": exec_auto,
                },
                "execution": {
                    "parameters": exec_params,
                    "status": exec_status,
                    "failure_reason": fail_reason,
                    "message": f"Action Block executed {actual_action_type} ({exec_status})",
                },
                "user_response": user_resp,
                "evaluation": {
                    "top_1_matched": top_1_matched,
                    "selected_rank": selected_rank,
                    "user_feedback_score": rating,
                    "user_comment": comment,
                    "emotional_valence": valence,
                },
            },
            "follow_up": {
                "required": needs_followup,
                "suggested_action": followup_action,
                "deadline": None,
                "status": "pending" if needs_followup else "not_required",
                "completed_at": None,
            },
            "memory_impact": {
                "updated_collections": ["Episodic_Memory", "Relationship_Memory", "Value_Model", "Prediction_Log"],
                "learning_note": learning_note,
            },
            "tags": tags,
        }
        db["Episodic_Memory"].insert_one(episodic_doc)

        # 5. Live EMA Relationship_Memory & Value_Model Updates
        mem_updates = _recalculate_relationship_and_values(
            client, db_name, user_id, caller_id, episode_id, ts_iso, new_episode=episodic_doc, is_new_episode=True
        )

        # 6. Stamp Feedback as processed with linked episode_id + Update Prediction_Log outcomes
        db["Feedback"].update_one(
            {"_id": fb_oid},
            {"$set": {"processed": True, "processed_at": ts_iso, "episode_id": episode_id, "prediction_id": pred_id}},
        )
        if pred_id:
            db["Prediction_Log"].update_one(
                {"_id": pred_id},
                {
                    "$set": {"lifecycle_status": "feedback_received"},
                    "$push": {
                        "outcomes": {
                            "logged_at": ts_iso,
                            "episode_id": episode_id,
                            "feedback_id": fb_id,
                            "selected_action_type": actual_action_type,
                            "selected_rank": selected_rank,
                            "top_1_matched": top_1_matched,
                            "user_feedback_score": rating,
                            "emotional_valence": valence,
                            "comment": comment,
                        }
                    },
                },
            )

        updated_fb = db["Feedback"].find_one({"_id": fb_oid}) or claimed
        updated_plog = db["Prediction_Log"].find_one({"_id": pred_id}) if pred_id else plog

        return {
            "status": "processed",
            "phase": "completed",
            "handled": True,
            "awaiting_feedback": False,
            "situation_id": sit_id,
            "prediction_id": pred_id,
            "feedback_id": fb_id,
            "episode_id": episode_id,
            "caller_name": caller_name,
            "caller_role": caller_role,
            "actual_action_type": actual_action_type,
            "actual_action_id": actual_action_id,
            "selected_rank": selected_rank,
            "top_1_matched": top_1_matched,
            "perception_doc": perc,
            "prediction_log_doc": updated_plog,
            "feedback_doc": updated_fb,
            "episodic_doc": episodic_doc,
            "memory_updates": mem_updates,
        }
    except Exception:
        # Release lock if insert failed so it can be retried
        db["Feedback"].update_one({"_id": fb_oid}, {"$set": {"processed": False}})
        raise


def process_unprocessed_feedback(client: MongoClient, db_name: str = DEFAULT_WRITE_DB) -> list[dict[str, Any]]:
    """Catch-up sweep: process all Feedback documents where `processed != True` (oldest first)."""
    db = client[db_name]
    pending = list(db["Feedback"].find({"processed": {"$ne": True}}).sort("received_at", 1))
    results: list[dict[str, Any]] = []
    for fb_doc in pending:
        results.append(process_feedback_document(client, db_name, fb_doc))
    return results


def run_automatic_pipeline(
    client: MongoClient,
    db_name: str,
    snapshot: dict[str, Any],
    temperature: float = 1.0,
    rating: int = 4,
    comment: str | None = None,
) -> dict[str, Any]:
    """
    Full automatic Samsung PRISM end-to-end execution:
      1. Insert Perception document into `<db>.Perception`
      2. Fetch Memory & Run Prediction Block -> log to `PredictionLog.Prediction_Log`
      3. Automatically pick highest-ranked recommendation (Rank #1)
      4. Insert Feedback document into `<db>.Feedback` (exact requested schema)
      5. Insert Episodic_Memory document into `<db>.Episodic_Memory` (exact Episodic_Memory_Sample.json schema)
      6. Recalculate Relationship_Memory & Value_Model + append outcome to `PredictionLog.Prediction_Log`
    """
    user_id = str(snapshot["user_id"])
    caller_id = snapshot.get("caller_id")

    # Resolve caller display name & role
    caller_rel = None
    if caller_id:
        caller_rel = client[db_name]["Relationship_Memory"].find_one(
            {"$or": [{"person_id": caller_id}, {"_id": caller_id}]}
        )
    _, caller_name, caller_role = rel_identity(caller_rel) if caller_rel else ("", "Contact", "unknown")

    # 1. Store Perception
    perception_doc = store_perception_document(client, db_name, snapshot, caller_name=caller_name)

    # 1b. Call Frequency Gate: for incoming_call, take NO action when call_frequency < 2 (only act at/after 2nd ring)
    subtype = str(snapshot.get("subtype", "incoming_call"))
    call_freq = int(snapshot.get("call_frequency", 2)) if subtype == "incoming_call" else None
    if subtype == "incoming_call" and call_freq is not None and call_freq < 2:
        return {
            "handled": False,
            "reason": "Single call (frequency = 1): PersonaMemory waits until the 2nd ring before taking action.",
            "call_frequency": call_freq,
            "situation_id": str(snapshot["situation_id"]),
            "prediction_id": None,
            "feedback_id": None,
            "episode_id": None,
            "caller_name": caller_name,
            "caller_role": caller_role,
            "perception_doc": perception_doc,
            "prediction": None,
            "feedback_doc": None,
            "episodic_doc": None,
            "top_action": None,
            "memory_updates": None,
        }

    # 2. Fetch Memory & Run Prediction -> Store all possible predictions in `<db_name>.Prediction_Log`
    memory = fetch_memory(client, db_name, user_id, snapshot)
    prediction = predict_actions(snapshot, memory, temperature=temperature)
    prediction_log_doc = log_prediction_event(client, snapshot, prediction, source="ui_autopilot", db_name=db_name)

    # 3. Pick Highest Recommended Action (Rank #1)
    top_rec = prediction["recommendations"][0]
    chosen_action = top_rec["action_type"]
    action_id = top_rec["action_id"]
    draft_msg = top_rec.get("draft_message")
    executed_auto = not bool(top_rec.get("needs_confirmation"))

    params = build_action_parameters(chosen_action, snapshot, caller_name, draft_msg)
    final_draft = params.get("message") if chosen_action in {"send_message", "draft_reply"} else None

    ts_iso = now_iso()
    ts_z = now_z()
    feedback_id = f"FB_{uuid.uuid4().hex[:10]}_{uuid.uuid4().hex[:6]}"
    episode_id = f"EP_{uuid.uuid4().hex[:6].upper()}"
    sit_id = str(snapshot["situation_id"])
    pred_id = str(prediction["prediction_id"])
    subtype = str(snapshot.get("subtype", "incoming_call"))
    sit_type = SITUATION_TYPE_MAP.get(subtype, "communication")
    activity = str(snapshot.get("activity", "unknown"))

    # 4. Insert Feedback document into `<db>.Feedback` (EXACT requested schema)
    feedback_doc = {
        "_id": feedback_id,
        "schema_version": "1.0",
        "feedback_id": feedback_id,
        "prediction_id": pred_id,
        "situation_id": sit_id,
        "user_id": user_id,
        "received_at": ts_z,
        "executed_action": {
            "action_id": action_id,
            "action_type": chosen_action,
            "parameters": params,
            "executed_automatically": executed_auto,
        },
        "user_response": {
            "type": "accepted",
            "final_draft": final_draft,
        },
        "rating": rating,
        "comment": comment,
        "execution_status": "success",
        "failure_reason": None,
        "processed": True,
        "processed_at": ts_iso,
        "episode_id": episode_id,
    }
    client[db_name]["Feedback"].insert_one(feedback_doc)

    # 5. Insert Episodic_Memory document (EXACT Episodic_Memory_Sample.json schema)
    recs_formatted = [
        {
            "rank": r["rank"],
            "action_id": r["action_id"],
            "action_type": r["action_type"],
            "description": r["description"],
            "preference_score": r["preference_score"],
            "reason": r["reason"],
            "selected": (r["rank"] == 1),
        }
        for r in prediction["recommendations"][:3]
    ]

    valence = "positive" if rating >= 4 else ("neutral" if rating == 3 else "negative")
    needs_followup = subtype in {"incoming_call", "incoming_message", "incoming_email", "payment_notification"} and chosen_action not in {"answer_call"}
    followup_action = (
        f"Follow up with {caller_name} after {activity.replace('_', ' ')}"
        if needs_followup and caller_id
        else ("Verify payment request manually" if subtype == "payment_notification" else None)
    )

    tags = list(dict.fromkeys(
        [subtype]
        + ([caller_role] if caller_id else [])
        + [activity]
        + (["repeated_call"] if (subtype == "incoming_call" and (call_freq or 0) >= 2) else [])
        + (["high_stress"] if snapshot.get("stress") == "high" else [])
        + ["rank_1_selected", "auto_handled"]
    ))

    exec_msg = (
        f"Prepared {chosen_action} for {caller_name} ({params.get('channel', 'device')})"
        if final_draft
        else f"Executed {ACTION_META.get(chosen_action, {}).get('label', chosen_action)} automatically"
    )

    episodic_doc = {
        "_id": episode_id,
        "schema_version": "1.0",
        "user_id": user_id,
        "situation_id": sit_id,
        "prediction_id": pred_id,
        "feedback_id": feedback_id,
        "timestamp": ts_iso,
        "received_at": ts_z,
        "entities_involved": [caller_id] if caller_id else [],
        "context_summary": perception_doc["context_summary"],
        "decision_context": {
            "signals_used": perception_doc["signals_used"],
            "episodic_memories_used": [e["episode_id"] for e in prediction.get("similar_episodes", [])[:3]],
        },
        "decision_and_outcome": {
            "recommendations": recs_formatted,
            "top_predicted_action": {
                "action_id": action_id,
                "action_type": chosen_action,
                "preference_score": top_rec["preference_score"],
            },
            "selected_action": {
                "rank": 1,
                "action_id": action_id,
                "action_type": chosen_action,
                "assigned_rung": 1,
                "selection_source": "system_auto",
                "executed_automatically": executed_auto,
            },
            "execution": {
                "parameters": params,
                "status": "success",
                "failure_reason": None,
                "message": exec_msg,
            },
            "user_response": {
                "type": "accepted",
                "final_draft": final_draft,
            },
            "evaluation": {
                "top_1_matched": True,
                "selected_rank": 1,
                "user_feedback_score": rating,
                "user_comment": comment,
                "emotional_valence": valence,
            },
        },
        "follow_up": {
            "required": needs_followup,
            "suggested_action": followup_action,
            "deadline": None,
            "status": "pending" if needs_followup else "not_required",
            "completed_at": None,
        },
        "memory_impact": {
            "updated_collections": ["Perception", "Feedback", "Episodic_Memory", "Relationship_Memory", "Value_Model"],
            "learning_note": (
                f"System auto-selected {chosen_action} (#1, {top_rec['preference_score']:.2f}) for "
                f"{subtype} during {activity}. Reinforce historical preference."
            ),
        },
        "tags": tags,
    }
    client[db_name]["Episodic_Memory"].insert_one(episodic_doc)

    # 6. Update Relationship_Memory (EMA) & Value_Model (S/K attribution + all formulas) + Prediction_Log outcome
    mem_updates = _recalculate_relationship_and_values(
        client, db_name, user_id, caller_id, episode_id, ts_iso, new_episode=episodic_doc, is_new_episode=True
    )
    client[db_name]["Prediction_Log"].update_one(
        {"_id": pred_id},
        {
            "$push": {
                "outcomes": {
                    "logged_at": ts_iso,
                    "episode_id": episode_id,
                    "feedback_id": feedback_id,
                    "selected_action_type": chosen_action,
                    "user_feedback_score": rating,
                    "emotional_valence": valence,
                    "comment": comment,
                }
            }
        },
    )
    prediction_log_doc = client[db_name]["Prediction_Log"].find_one({"_id": pred_id}) or prediction_log_doc

    return {
        "handled": True,
        "call_frequency": call_freq,
        "situation_id": sit_id,
        "prediction_id": pred_id,
        "feedback_id": feedback_id,
        "episode_id": episode_id,
        "caller_name": caller_name,
        "caller_role": caller_role,
        "perception_doc": perception_doc,
        "prediction_log_doc": prediction_log_doc,
        "prediction": prediction,
        "feedback_doc": feedback_doc,
        "episodic_doc": episodic_doc,
        "top_action": top_rec,
        "memory_updates": mem_updates,
    }


def revise_autopilot_feedback(
    client: MongoClient,
    db_name: str,
    feedback_id: str,
    episode_id: str,
    prediction_id: str,
    rating: int,
    comment: str | None = None,
    modified_draft: str | None = None,
) -> dict[str, Any]:
    """Allow the user to rate/modify an auto-handled action right on the UI."""
    valence = "positive" if rating >= 4 else ("neutral" if rating == 3 else "negative")
    fb_set: dict[str, Any] = {
        "rating": rating,
        "comment": comment or None,
    }
    ep_set: dict[str, Any] = {
        "decision_and_outcome.evaluation.user_feedback_score": rating,
        "decision_and_outcome.evaluation.user_comment": comment or None,
        "decision_and_outcome.evaluation.emotional_valence": valence,
    }
    if modified_draft is not None:
        fb_set["user_response.type"] = "modified"
        fb_set["user_response.final_draft"] = modified_draft
        fb_set["executed_action.parameters.message"] = modified_draft
        ep_set["decision_and_outcome.user_response.type"] = "modified"
        ep_set["decision_and_outcome.user_response.final_draft"] = modified_draft
        ep_set["decision_and_outcome.execution.parameters.message"] = modified_draft
        ep_set["decision_and_outcome.selected_action.selection_source"] = "user_modified"

    client[db_name]["Feedback"].update_one({"_id": feedback_id}, {"$set": fb_set})
    client[db_name]["Episodic_Memory"].update_one({"_id": episode_id}, {"$set": ep_set})
    client[db_name]["Prediction_Log"].update_one(
        {"_id": prediction_id, "outcomes.feedback_id": feedback_id},
        {"$set": {"outcomes.$.user_feedback_score": rating, "outcomes.$.comment": comment or None, "outcomes.$.emotional_valence": valence}},
    )
    updated_ep = client[db_name]["Episodic_Memory"].find_one({"_id": episode_id})
    caller_id = (updated_ep.get("entities_involved") or [None])[0] if updated_ep else None
    mem_updates = None
    if updated_ep:
        mem_updates = _recalculate_relationship_and_values(
            client,
            db_name,
            user_id=str(updated_ep.get("user_id", "USER_001")),
            caller_id=caller_id,
            new_ep_id=episode_id,
            ts=now_iso(),
            new_episode=updated_ep,
            is_new_episode=False,
        )
    return {
        "feedback_doc": client[db_name]["Feedback"].find_one({"_id": feedback_id}),
        "episodic_doc": updated_ep,
        "memory_updates": mem_updates,
    }


