"""core/memory_updates.py — Live EMA Relationship_Memory & Value_Model S/K recalculation."""

from __future__ import annotations

import uuid
from typing import Any

from pymongo import MongoClient

from core.config import (
    ACTION_META,
    ACTION_VALUE_KEYWORDS,
    PASSIVE_ACTIONS,
    ROLE_PRIORS,
    ROLE_WEIGHTS,
    SIGNALS_BY_SUBTYPE,
    SITUATION_TYPE_MAP,
)
from core.db import (
    build_action_parameters,
    clamp,
    ep_context,
    ep_eval,
    now_iso,
    now_z,
    rel_identity,
    val_meta,
)

# =============================================================================
# 7. LIVE EMA RELATIONSHIP & VALUE MODEL UPDATES (COMPLETE FORMULA REFERENCE)
# =============================================================================

def _classify_episode_for_value(
    ep: dict[str, Any],
    caller_role: str | None,
    v_doc: dict[str, Any],
) -> str | None:
    """
    Determine whether a newly added episode supports ('supports'), contradicts ('contradicts'),
    or does not apply (None) to a Value_Model soft value document.
    """
    vm = val_meta(v_doc)
    subtype, activity, _, _ = ep_context(ep)
    subtype = subtype.strip().lower()
    activity = activity.strip().lower()
    chosen_action, fb_score, valence, _, _, _ = ep_eval(ep)
    chosen_action = str(chosen_action or "").strip().lower()

    # 1. Check explicit exceptions
    exceptions = {str(x).strip().lower() for x in vm["exceptions"]}
    if activity and activity in exceptions:
        return None

    # 2. Check role applicability
    roles = [str(r).strip().lower() for r in vm["applies_to_roles"]]
    if roles:
        if not caller_role or caller_role.lower() not in roles:
            return None
    else:
        # Role-free personal rules (e.g. wearable stress spikes)
        if subtype != "stress_spike" and vm["domain"].lower() != "health_and_focus":
            return None

    # 3. Check subtype & trigger relevance
    trigger = vm["trigger"].lower()
    domain = vm["domain"].lower()
    pref_text = (
        str(vm["behavioral_preference"].get("preferred_action", "")) + " " + vm["statement"]
    ).lower()
    avoid_text = " ".join(str(a) for a in vm["behavioral_preference"].get("avoid_actions", [])).lower()

    subtype_ok = False
    if subtype == "incoming_call" and ("call" in trigger or trigger == "non_urgent_notification_during_event"):
        subtype_ok = True
    elif subtype == "incoming_message" and ("message" in trigger or "notification" in trigger):
        subtype_ok = True
    elif subtype == "incoming_email" and "email" in trigger:
        subtype_ok = True
    elif subtype == "upcoming_conflict" and (domain == "schedule" or "conflict" in trigger or "delay" in trigger):
        subtype_ok = True
    elif subtype == "payment_notification" and (domain == "finance_safety" or "payment" in trigger or "split_bill" in trigger):
        subtype_ok = True
    elif subtype == "stress_spike" and "stress" in trigger:
        subtype_ok = True

    if not subtype_ok:
        return None

    # 4. Activity specificity check from trigger name
    if "exam" in trigger and activity != "in_exam":
        return None
    if "driving" in trigger and activity != "driving":
        return None
    if "workout" in trigger and activity != "gym_workout":
        return None
    if "coding" in trigger and activity not in {"coding_session", "deep_work"}:
        return None
    if "commut" in trigger and activity not in {"commuting", "free", "relaxing"}:
        return None
    if ("when_free" in trigger or "when_available" in trigger) and activity not in {"free", "commuting", "relaxing"}:
        return None
    if any(k in trigger for k in ("during_meeting", "during_event", "during_focus", "during_work", "during_deep_work", "during_solo_work")):
        if activity not in {"in_meeting", "deep_work", "coding_session", "studying"}:
            return None
    if "late_night" in trigger and activity not in {"sleeping", "relaxing"}:
        return None

    # 5. Match chosen action against preferred_action first, then avoid_actions + user feedback
    pref_action_text = str(vm["behavioral_preference"].get("preferred_action", "")).lower()
    kws = ACTION_VALUE_KEYWORDS.get(chosen_action, (chosen_action.replace("_", " "),))
    matches_pref = any(kw in pref_action_text for kw in kws) or any(kw in vm["statement"].lower() for kw in kws)

    avoid_keywords: dict[str, tuple[str, ...]] = {
        "silence_call": ("silenc", "ignor", "auto-silenc"),
        "answer_call": ("interrupt", "ringing aloud", "auto-answer", "breaking deep"),
        "send_message": ("generic automated", "auto-send", "unreviewed", "while driving", "unknown numbers"),
        "defer_notification": ("deferr", "burying", "slip into evening", "stay unread"),
        "do_nothing": ("ignor", "unread", "leaving", "burying"),
        "send_watch_notification": ("popping up", "notification clutter", "break reminders mid-exam"),
    }
    avoid_kws = avoid_keywords.get(chosen_action, ())
    matches_avoid = any(kw in avoid_text for kw in avoid_kws)

    is_negative_feedback = (fb_score is not None and float(fb_score) <= 2.0) or valence == "negative"

    if matches_pref:
        return "contradicts" if is_negative_feedback else "supports"
    if matches_avoid:
        return "contradicts"
    return None


def _recalculate_relationship_and_values(
    client: MongoClient,
    write_db: str,
    user_id: str,
    caller_id: str | None,
    new_ep_id: str,
    ts: str,
    new_episode: dict[str, Any] | None = None,
    is_new_episode: bool = True,
) -> dict[str, Any]:
    """
    Live updates to Relationship_Memory (Section 1.1–1.4 with 0.8/0.2 EMA + score_history)
    and Value_Model (Section 2.1–2.4 + F2 reliability) triggered whenever a new episode
    is added or revised in Episodic_Memory.
    """
    db = client[write_db]
    rel_updated = None
    rel_before = None
    rel_signals = None
    caller_role: str | None = None

    # -----------------------------------------------------------------
    # A. Relationship_Memory -> Incremental Interaction Stats + EMA Update
    # -----------------------------------------------------------------
    if caller_id:
        rel = db["Relationship_Memory"].find_one({"$or": [{"person_id": caller_id}, {"_id": caller_id}]})
        if rel:
            _, _, caller_role = rel_identity(rel)
            person_eps = list(db["Episodic_Memory"].find({"entities_involved": caller_id}))
            n = len(person_eps)
            if n > 0:
                evals = [ep_eval(e) for e in person_eps]
                E_pos = sum(1 for _, _, val, _, _, _ in evals if val == "positive") / n
                clean = sum(1 for _, _, val, _, _, _ in evals if val != "negative") / n
                fbs = [float(fb) / 5.0 for _, fb, _, _, _, _ in evals if fb is not None]
                fb_q = sum(fbs) / len(fbs) if fbs else 0.50
                priority = sum(1 for act, _, _, _, _, _ in evals if act not in PASSIVE_ACTIONS) / n
                ev_ids = [str(e.get("episode_id") or e.get("_id")) for e in person_eps[-5:]]

                # Update interaction_stats when a brand-new episode arrives
                stats = dict(rel.get("interaction_stats") or {})
                if is_new_episode and new_episode is not None:
                    ep_sub, _, _, _ = ep_context(new_episode)
                    stats["total_interactions"] = int(stats.get("total_interactions") or 0) + 1
                    if ep_sub == "incoming_call":
                        stats["calls_count"] = int(stats.get("calls_count") or 0) + 1
                    elif ep_sub in {"incoming_message", "incoming_email"}:
                        stats["messages_count"] = int(stats.get("messages_count") or 0) + 1
                    elif ep_sub == "upcoming_conflict":
                        stats["meetings_count"] = int(stats.get("meetings_count") or 0) + 1
                    period_days = max(7.0, float(stats.get("calculation_period_days") or 30.0))
                    stats["average_interactions_per_week"] = round(stats["total_interactions"] / (period_days / 7.0), 2)
                    stats["updated_at"] = ts

                # Section 1.1: Interaction Factors
                F = min(float(stats.get("average_interactions_per_week", 5.0)) / 10.0, 1.0)
                R = 1.0 - min(float(stats.get("average_response_time_minutes", 30.0)) / 120.0, 1.0)
                u_init = float(stats.get("user_initiation_ratio", 0.5))
                o_init = float(stats.get("other_person_initiation_ratio", stats.get("other_initiation_ratio", 0.5)))
                B = clamp(1.0 - abs(u_init - o_init), 0.0, 1.0)

                # Section 1.3: Target Episode Signals (Standard Importance with W_role)
                tension = 0.15 if (rel.get("tie_state") or {}).get("recent_tension") else 0.0
                role_w = ROLE_WEIGHTS.get(caller_role.lower(), 0.30)

                target_signals = {
                    "closeness": clamp(0.35 * F + 0.25 * R + 0.25 * E_pos + 0.15 * B),
                    "trust": clamp(0.45 * fb_q + 0.35 * clean + 0.20 * B - tension),
                    "importance": clamp(0.40 * role_w + 0.35 * priority + 0.25 * R),
                }
                rel_signals = target_signals

                # Section 1.4: EMA Incremental Update -> new_value = 0.8 * old_value + 0.2 * episode_signal
                conf = clamp(0.50 + 0.03 * n, 0.50, 0.95)
                history_entries = []
                scores_obj = dict(rel.get("scores") or {})
                rel_before = {m: (scores_obj.get(m) or {}).get("value") for m in ("closeness", "trust", "importance")}
                ema_scores: dict[str, float] = {}

                for metric, ep_signal in target_signals.items():
                    old_val = (scores_obj.get(metric) or {}).get("value")
                    if old_val is not None:
                        new_val = clamp((0.8 * float(old_val)) + (0.2 * ep_signal), 0.0, 1.0)
                        reason = f"EMA update (0.8*{float(old_val):.4f} + 0.2*{ep_signal:.4f}) from {new_ep_id} (n={n})"
                    else:
                        new_val = ep_signal
                        reason = f"Initialized from {n} episodes ({new_ep_id})"
                    ema_scores[metric] = new_val

                    if old_val is None or round(float(old_val), 4) != new_val:
                        history_entries.append({
                            "metric": metric,
                            "old_value": old_val,
                            "new_value": new_val,
                            "reason": reason,
                            "timestamp": ts,
                            "evidence_ids": ev_ids,
                        })
                    scores_obj[metric] = {
                        "value": new_val,
                        "source": "inferred",
                        "confidence": conf,
                        "updated_at": ts,
                        "evidence_ids": ev_ids,
                    }

                set_fields: dict[str, Any] = {
                    "scores": scores_obj,
                    "interaction_stats": stats,
                    "tie_state.interaction_reciprocity": B,
                    "tie_state.last_interaction_at": ts,
                    "tie_state.confidence": conf,
                    "tie_state.evidence_ids": ev_ids,
                    "metadata.updated_at": ts,
                }
                update_op: dict[str, Any] = {"$set": set_fields}
                if history_entries:
                    if isinstance(rel.get("score_history"), list):
                        update_op["$push"] = {"score_history": {"$each": history_entries}}
                    else:
                        set_fields["score_history"] = history_entries

                db["Relationship_Memory"].update_one({"_id": rel["_id"]}, update_op)
                rel_updated = ema_scores

    # -----------------------------------------------------------------
    # B. Value_Model -> Attribute New Episode to S/K + Apply Section 2.1–2.4 & F2
    # -----------------------------------------------------------------
    values = list(db["Value_Model"].find({"active": {"$ne": False}, "$or": [{"user_id": user_id}, {"user_id": None}]}))
    ep_obj = new_episode or db["Episodic_Memory"].find_one({"_id": new_ep_id})

    # Collect all supporting episode IDs (including new_ep_id) for fast single-batch fetch
    matched_classifications: dict[str, str] = {}
    all_sup_ids: set[str] = set()
    for v in values:
        vm = val_meta(v)
        vid = vm["value_id"]
        sup_ids = list(vm["supporting_episodes"])
        con_ids = list(vm["contradicting_episodes"])

        if ep_obj is not None:
            cls = _classify_episode_for_value(ep_obj, caller_role, v)
            if cls == "supports":
                if new_ep_id in con_ids:
                    con_ids.remove(new_ep_id)
                if new_ep_id not in sup_ids:
                    sup_ids.append(new_ep_id)
                matched_classifications[vid] = "supports"
            elif cls == "contradicts":
                if new_ep_id in sup_ids:
                    sup_ids.remove(new_ep_id)
                if new_ep_id not in con_ids:
                    con_ids.append(new_ep_id)
                matched_classifications[vid] = "contradicts"

        all_sup_ids.update(sup_ids)

    ep_by_id: dict[str, dict[str, Any]] = {}
    if all_sup_ids:
        for e in db["Episodic_Memory"].find({"_id": {"$in": list(all_sup_ids)}}):
            ep_by_id[str(e.get("_id"))] = e
    if ep_obj is not None:
        ep_by_id[str(ep_obj.get("_id"))] = ep_obj

    updated_values_summary: list[dict[str, Any]] = []

    for v in values:
        vm = val_meta(v)
        vid = vm["value_id"]
        source = vm["source"]
        sup_ids = list(vm["supporting_episodes"])
        con_ids = list(vm["contradicting_episodes"])
        cls = matched_classifications.get(vid)

        if cls == "supports":
            if new_ep_id in con_ids:
                con_ids.remove(new_ep_id)
            if new_ep_id not in sup_ids:
                sup_ids.append(new_ep_id)
        elif cls == "contradicts":
            if new_ep_id in sup_ids:
                sup_ids.remove(new_ep_id)
            if new_ep_id not in con_ids:
                con_ids.append(new_ep_id)

        # Only write to MongoDB for values affected by this episode (fast & surgical!)
        if cls is None:
            continue

        sup_n, con_n = len(sup_ids), len(con_ids)

        # 2.1 Minimum Closeness
        roles = vm["applies_to_roles"]
        min_closeness = (
            clamp(min(ROLE_PRIORS.get(r.lower(), 0.50) for r in roles) - 0.10, 0.0, 1.0)
            if roles
            else None
        )

        # 2.2 Value Confidence & Status Promotion
        conf = 1.0 if source == "stated" else clamp(0.50 + (0.08 * sup_n) - (0.12 * con_n), 0.10, 0.95)
        status = "confirmed" if (source == "stated" or conf >= 0.85) else "provisional"

        # 2.3 Priority Weight
        fbs = []
        for eid in sup_ids:
            if eid in ep_by_id:
                _, fb_val, _, _, _, _ = ep_eval(ep_by_id[eid])
                if fb_val is not None:
                    fbs.append(float(fb_val) / 5.0)
        p_fb = sum(fbs) / len(fbs) if fbs else (0.80 if source == "stated" else 0.50)
        c_rate = sup_n / (sup_n + con_n) if (sup_n + con_n) > 0 else 1.0
        s_src = 1.0 if source == "stated" else 0.60
        p_weight = clamp((0.45 * p_fb) + (0.35 * c_rate) + (0.20 * s_src), 0.10, 1.0)

        # 2.4 Effective Priority (Runtime Tie-Breaker)
        s_src_eff = 1.0 if source == "stated" else 0.50
        eff_priority = clamp((0.50 * p_weight) + (0.30 * conf) + (0.20 * s_src_eff) - (0.05 * con_n), 0.0, 1.0)

        # F2 Downstream Reliability Discount
        downstream_rel = round(conf * p_weight * (0.8 if status == "provisional" else 1.0), 4)

        db["Value_Model"].update_one(
            {"_id": v["_id"]},
            {
                "$set": {
                    "priority_weight": p_weight,
                    "conditions.min_closeness": min_closeness,
                    "runtime_scores.effective_priority": eff_priority,
                    "runtime_scores.downstream_reliability": downstream_rel,
                    "provenance.confidence": conf,
                    "provenance.last_validated_at": ts,
                    "provenance.supporting_episodes": sup_ids,
                    "provenance.contradicting_episodes": con_ids,
                    "validation.status": status,
                    "validation.needs_user_confirmation": status != "confirmed",
                    "validation.contradiction_count": con_n,
                }
            },
        )

        updated_values_summary.append({
            "value_id": vid,
            "value_name": vm["title"],
            "impact": cls,
            "S": sup_n,
            "K": con_n,
            "old_confidence": vm["confidence"],
            "new_confidence": conf,
            "old_priority_weight": vm["priority_weight"],
            "new_priority_weight": p_weight,
            "effective_priority": eff_priority,
            "downstream_reliability": downstream_rel,
            "status": status,
        })

    return {
        "updated_relationship_scores": rel_updated,
        "previous_relationship_scores": rel_before,
        "relationship_target_signals": rel_signals,
        "updated_values": updated_values_summary,
    }


def update_memory(
    client: MongoClient,
    write_db: str,
    snapshot: dict[str, Any],
    prediction: dict[str, Any],
    chosen_action: str,
    feedback_score: int,
    emotional_valence: str = "positive",
    user_comment: str | None = None,
) -> dict[str, Any]:
    """Manual feedback submission (Tab 2 / API /feedback) — writes Feedback + Episodic_Memory + updates scores."""
    db = client[write_db]
    user_id = snapshot["user_id"]
    caller_id = snapshot.get("caller_id")
    ts = now_iso()
    ts_z = now_z()

    top_rec = prediction["recommendations"][0] if prediction.get("recommendations") else {}
    selected_rec = next(
        (r for r in prediction.get("recommendations", []) if r["action_type"] == chosen_action),
        top_rec,
    )
    selected_idx = selected_rec.get("rank", 1)
    top_1_matched = bool(top_rec.get("action_type") == chosen_action)

    new_ep_id = f"EP_{uuid.uuid4().hex[:6].upper()}"
    feedback_id = f"FB_{uuid.uuid4().hex[:10]}_{uuid.uuid4().hex[:6]}"
    subtype = str(snapshot.get("subtype", "incoming_call"))
    sit_type = SITUATION_TYPE_MAP.get(subtype, "communication")

    caller_rel = db["Relationship_Memory"].find_one({"$or": [{"person_id": caller_id}, {"_id": caller_id}]}) if caller_id else None
    _, caller_name, _ = rel_identity(caller_rel) if caller_rel else ("", "Contact", "unknown")
    params = build_action_parameters(chosen_action, snapshot, caller_name, selected_rec.get("draft_message"))

    feedback_doc = {
        "_id": feedback_id,
        "schema_version": "1.0",
        "feedback_id": feedback_id,
        "prediction_id": prediction.get("prediction_id"),
        "situation_id": snapshot.get("situation_id"),
        "user_id": user_id,
        "received_at": ts_z,
        "executed_action": {
            "action_id": selected_rec.get("action_id", f"ACT_{selected_idx:03d}"),
            "action_type": chosen_action,
            "parameters": params,
            "executed_automatically": False,
        },
        "user_response": {
            "type": "accepted" if top_1_matched else "overridden",
            "final_draft": params.get("message") if chosen_action in {"send_message", "draft_reply"} else None,
        },
        "rating": feedback_score,
        "comment": user_comment.strip() if user_comment else None,
        "execution_status": "success",
        "failure_reason": None,
        "processed": True,
        "processed_at": ts,
        "episode_id": new_ep_id,
    }
    db["Feedback"].insert_one(feedback_doc)

    new_episode = {
        "_id": new_ep_id,
        "schema_version": "1.0",
        "user_id": user_id,
        "situation_id": snapshot.get("situation_id"),
        "prediction_id": prediction.get("prediction_id"),
        "feedback_id": feedback_id,
        "timestamp": ts,
        "received_at": ts_z,
        "entities_involved": [caller_id] if caller_id else [],
        "context_summary": {
            "situation_type": sit_type,
            "situation_subtype": subtype,
            "user_activity": snapshot.get("activity"),
            "stress_level": snapshot.get("stress"),
            "trigger_summary": f"{subtype.replace('_', ' ').title()} involving {caller_name} during {snapshot.get('event_title', 'activity')}",
        },
        "decision_context": {
            "signals_used": SIGNALS_BY_SUBTYPE.get(subtype, []),
            "episodic_memories_used": [e["episode_id"] for e in prediction.get("similar_episodes", [])[:3]],
        },
        "decision_and_outcome": {
            "recommendations": [
                {
                    "rank": r["rank"],
                    "action_id": r.get("action_id", f"ACT_{r['rank']:03d}"),
                    "action_type": r["action_type"],
                    "description": r.get("description", r["action_type"]),
                    "preference_score": r["preference_score"],
                    "reason": r.get("reason", ""),
                    "selected": (r["action_type"] == chosen_action),
                }
                for r in prediction.get("recommendations", [])[:3]
            ],
            "top_predicted_action": {
                "action_id": top_rec.get("action_id", "ACT_001"),
                "action_type": top_rec.get("action_type"),
                "preference_score": top_rec.get("preference_score"),
            },
            "selected_action": {
                "rank": selected_idx,
                "action_id": selected_rec.get("action_id", f"ACT_{selected_idx:03d}"),
                "action_type": chosen_action,
                "assigned_rung": selected_idx,
                "selection_source": "system" if top_1_matched else "user",
                "executed_automatically": False,
            },
            "execution": {
                "parameters": params,
                "status": "success",
                "failure_reason": None,
                "message": f"Executed {chosen_action}",
            },
            "user_response": feedback_doc["user_response"],
            "evaluation": {
                "top_1_matched": top_1_matched,
                "selected_rank": selected_idx,
                "user_feedback_score": feedback_score,
                "user_comment": user_comment.strip() if user_comment else None,
                "emotional_valence": emotional_valence,
            },
        },
        "follow_up": {
            "required": False,
            "suggested_action": None,
            "deadline": None,
            "status": "not_required",
            "completed_at": None,
        },
        "memory_impact": {
            "updated_collections": ["Feedback", "Episodic_Memory", "Relationship_Memory", "Value_Model"],
            "learning_note": f"User selected {chosen_action} (rank #{selected_idx}, rated {feedback_score}/5, {emotional_valence}).",
        },
        "tags": [subtype, str(snapshot.get("activity", "")), f"rank_{selected_idx}_selected"],
    }
    db["Episodic_Memory"].insert_one(new_episode)

    res = _recalculate_relationship_and_values(
        client, write_db, user_id, caller_id, new_ep_id, ts, new_episode=new_episode, is_new_episode=True
    )
    if prediction.get("prediction_id"):
        client[write_db]["Prediction_Log"].update_one(
            {"_id": prediction["prediction_id"]},
            {
                "$push": {
                    "outcomes": {
                        "logged_at": ts,
                        "episode_id": new_ep_id,
                        "feedback_id": feedback_id,
                        "selected_action_type": chosen_action,
                        "user_feedback_score": feedback_score,
                        "emotional_valence": emotional_valence,
                        "comment": user_comment.strip() if user_comment else None,
                    }
                }
            },
        )

    return {
        "new_episode_id": new_ep_id,
        "feedback_id": feedback_id,
        **res,
    }


def add_new_value(client: MongoClient, write_db: str, value_doc: dict[str, Any]) -> str:
    db = client[write_db]
    val_id = value_doc.get("value_id") or f"VAL_{uuid.uuid4().hex[:6].upper()}"
    ts = now_iso()
    source = value_doc.get("source", "stated")
    status = "confirmed" if source == "stated" else "provisional"
    conf = 1.0 if source == "stated" else 0.50
    p_weight = 0.91 if source == "stated" else 0.60
    roles = value_doc.get("applies_to_roles", [])
    exceptions = value_doc.get("exceptions", [])

    doc = {
        "_id": val_id,
        "value_id": val_id,
        "user_id": value_doc.get("user_id", "USER_001"),
        "value_name": value_doc.get("value_name", ""),
        "category": "soft_value",
        "domain": value_doc.get("domain", "general"),
        "statement": value_doc.get("statement", ""),
        "priority_weight": p_weight,
        "conditions": {
            "applies_to_roles": roles,
            "trigger": value_doc.get("trigger", "user_defined"),
        },
        "exceptions": exceptions,
        "provenance": {
            "source": source,
            "confidence": conf,
            "created_at": ts,
            "last_validated_at": ts,
            "supporting_episodes": [],
            "contradicting_episodes": [],
        },
        "validation": {
            "status": status,
            "needs_user_confirmation": status != "confirmed",
            "contradiction_count": 0,
        },
        "confidence": conf,
        "status": status,
        "active": True,
        "created_at": ts,
    }
    db["Value_Model"].insert_one(doc)
    return val_id
