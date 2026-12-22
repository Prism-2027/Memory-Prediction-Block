"""core/db.py — MongoDB client, schema helpers, snapshot normalizer & action parameter builders."""

from __future__ import annotations

import ssl
from datetime import datetime, timezone
from typing import Any

from pymongo import MongoClient

from core.config import (
    CA_FILE,
    CANDIDATE_ACTIONS_BY_SUBTYPE,
    DEFAULT_WRITE_DB,
    SITUATION_TYPE_MAP,
)

# =============================================================================
# 2. BASIC & SCHEMA HELPERS
# =============================================================================

def clamp(val: float, low: float = 0.0, high: float = 1.0) -> float:
    return round(max(low, min(high, val)), 4)


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def now_z() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def parse_age_days(ts: Any) -> float | None:
    if not ts:
        return None
    try:
        dt = ts if isinstance(ts, datetime) else datetime.fromisoformat(str(ts).replace("Z", "+00:00"))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return max(0.0, (datetime.now(timezone.utc) - dt).total_seconds() / 86400.0)
    except Exception:
        return None


def create_mongo_client(uri: str) -> MongoClient:
    kwargs: dict[str, Any] = {"serverSelectionTimeoutMS": 8000}
    if CA_FILE:
        kwargs["tlsCAFile"] = CA_FILE
    client = MongoClient(uri, **kwargs)
    client.admin.command("ping")
    return client


def next_situation_id(client: MongoClient, db_name: str = DEFAULT_WRITE_DB) -> str:
    """Return the next sequential situation_id (SIT_0001, SIT_0002, ...) across MongoDB collections."""
    max_num = 0
    query = {"situation_id": {"$regex": r"^SIT_\d+$"}}
    proj = {"situation_id": 1}
    db = client[db_name]
    collections = [
        db["Perception"],
        db["Prediction_Log"],
        db["Feedback"],
        db["Episodic_Memory"],
    ]
    for col in collections:
        try:
            for doc in col.find(query, proj):
                sid = str(doc.get("situation_id") or "")
                suffix = sid.split("_", 1)[1]
                if suffix.isdigit():
                    max_num = max(max_num, int(suffix))
        except Exception:
            continue
    return f"SIT_{max_num + 1:04d}"


def rel_identity(rel: dict[str, Any]) -> tuple[str, str, str]:
    """Extract (person_id, name, role) across both nested `identity` and flat docs."""
    ident = rel.get("identity") or {}
    person_id = str(rel.get("person_id") or rel.get("_id") or "")
    name = str(ident.get("name") or rel.get("name") or person_id)
    role = str(ident.get("role") or rel.get("role") or "unknown")
    return person_id, name, role


def ep_context(ep: dict[str, Any]) -> tuple[str, str, str, str]:
    """Extract (subtype, activity, stress, trigger_summary) from nested or flat episode."""
    ctx = ep.get("context_summary") or {}
    subtype = str(ctx.get("situation_subtype") or ep.get("situation_subtype") or ep.get("subtype") or "")
    activity = str(ctx.get("user_activity") or ep.get("activity") or "")
    stress = str(ctx.get("stress_level") or ep.get("stress_level") or ep.get("stress") or "")
    trigger = str(ctx.get("trigger_summary") or ep.get("trigger_summary") or "")
    return subtype, activity, stress, trigger


def ep_eval(ep: dict[str, Any]) -> tuple[str | None, float | None, str | None, bool | None, int | None, str | None]:
    """Extract evaluation details from nested `decision_and_outcome` or flat fields."""
    dao = ep.get("decision_and_outcome") or {}
    ev = dao.get("evaluation") or {}
    chosen = (dao.get("selected_action") or {}).get("action_type") or ep.get("chosen_action")
    fb = ev.get("user_feedback_score")
    if fb is None:
        fb = ep.get("user_feedback_score")
    valence = ev.get("emotional_valence") or ep.get("emotional_valence")
    top_1_matched = ev.get("top_1_matched")
    selected_rank = ev.get("selected_rank") or (dao.get("selected_action") or {}).get("rank")
    comment = ev.get("user_comment") or ep.get("user_comment")
    return chosen, fb, valence, top_1_matched, selected_rank, comment


def val_meta(v: dict[str, Any]) -> dict[str, Any]:
    """Normalize Value_Model document across nested (`provenance`, `validation`) and flat shapes."""
    prov = v.get("provenance") or {}
    valid = v.get("validation") or {}
    conds = v.get("conditions") or {}
    source = prov.get("source") or v.get("source") or "inferred"
    status = valid.get("status") or v.get("status") or ("confirmed" if source == "stated" else "provisional")
    conf = prov.get("confidence") if prov.get("confidence") is not None else v.get("confidence", 0.7)
    sup_ids = prov.get("supporting_episodes") if prov.get("supporting_episodes") is not None else v.get("supporting_episodes", [])
    con_ids = prov.get("contradicting_episodes") if prov.get("contradicting_episodes") is not None else v.get("contradicting_episodes", [])
    return {
        "value_id": str(v.get("value_id") or v.get("_id")),
        "title": str(v.get("value_name") or v.get("title") or v.get("name") or ""),
        "domain": str(v.get("domain") or "general"),
        "statement": str(v.get("statement") or v.get("description") or ""),
        "source": str(source),
        "status": str(status),
        "confidence": float(conf),
        "priority_weight": float(v.get("priority_weight", 0.7)),
        "applies_to_roles": conds.get("applies_to_roles", v.get("applies_to_roles", [])),
        "trigger": conds.get("trigger", v.get("trigger", "")),
        "exceptions": v.get("exceptions", []),
        "behavioral_preference": v.get("behavioral_preference", {}),
        "supporting_episodes": list(sup_ids or []),
        "contradicting_episodes": list(con_ids or []),
    }


# =============================================================================
# 3. PERCEPTION SNAPSHOT NORMALIZER (SUPPORTS SINGULAR & PLURAL SCHEMAS)
# =============================================================================

def normalize_perception_snapshot(raw: dict[str, Any], default_user_id: str = "USER_001") -> dict[str, Any]:
    """
    Normalizes any perception payload into canonical snapshot format:
      1. New plural PRISM Situation_Snapshot_Sample.json (`phone_calls[]`, `wearable_and_health_signals[]`)
      2. Legacy singular PRISM Perception Schema (`phone_call{}`, `wearable_and_health_signals{}`)
      3. Perception DB document (`context_summary`, `entities_involved`, `signals_used`)
      4. Flat snapshot JSON (`caller_id`, `subtype`, `activity`, `stress`, `dnd`, `urgency`)
    """
    if "snapshot" in raw and isinstance(raw["snapshot"], dict):
        raw = raw["snapshot"]

    perception = raw.get("perception") or {}
    ctx_sum = raw.get("context_summary") or {}
    comm = raw.get("communication") or {}

    # Support both singular `phone_call` dict and plural `phone_calls` list
    phone_call = comm.get("phone_call") or {}
    if not phone_call and isinstance(comm.get("phone_calls"), list) and comm["phone_calls"]:
        phone_call = comm["phone_calls"][0]

    wa_msg = comm.get("whatsapp") or {}
    if not wa_msg and isinstance(comm.get("whatsapp_messages"), list) and comm["whatsapp_messages"]:
        wa_msg = comm["whatsapp_messages"][0]

    cal = raw.get("calendar_and_schedule") or {}
    cur_event = cal.get("current_event") or {}
    digital = raw.get("digital_activity") or {}

    wearable_raw = raw.get("wearable_and_health_signals")
    if isinstance(wearable_raw, list) and wearable_raw:
        wearable = wearable_raw[-1]
    elif isinstance(wearable_raw, dict):
        wearable = wearable_raw
    else:
        wearable = {}

    loc_mob = raw.get("location_and_mobility") or {}
    evidence_blk = raw.get("evidence") or {}
    entities = raw.get("entities") or {}
    details = raw.get("details") or {}

    caller_id = raw.get("caller_id") or phone_call.get("caller_id") or wa_msg.get("sender_id")
    if not caller_id and isinstance(raw.get("entities_involved"), list) and raw["entities_involved"]:
        caller_id = raw["entities_involved"][0]
    if not caller_id and isinstance(entities.get("people"), list) and entities["people"]:
        caller_id = entities["people"][0].get("person_id")
    if not caller_id:
        caller_id = details.get("caller_id") or details.get("caller_name")

    subtype = (
        raw.get("subtype")
        or ctx_sum.get("situation_subtype")
        or perception.get("situation_subtype")
        or raw.get("event_type")
        or (raw.get("trigger") or {}).get("primary_event_type")
        or "incoming_call"
    )
    if subtype in {"incoming_phone_call", "incoming_call_during_meeting"}:
        subtype = "incoming_call"
    if subtype not in CANDIDATE_ACTIONS_BY_SUBTYPE:
        subtype = "incoming_call"

    activity = (
        raw.get("activity")
        or ctx_sum.get("user_activity")
        or perception.get("detected_user_activity")
        or details.get("user_calendar_status")
        or ("in_meeting" if cur_event.get("is_ongoing") else "unknown")
    )
    if activity == "possibly_in_meeting":
        activity = "in_meeting"

    event_title = (
        raw.get("event_title")
        or cur_event.get("title")
        or ("Ongoing Calendar Event" if cur_event.get("is_ongoing") else None)
        or "unknown"
    )

    stress = (
        raw.get("stress")
        or ctx_sum.get("stress_level")
        or wearable.get("stress_indicator")
        or perception.get("detected_user_state")
        or "unknown"
    )

    dnd = raw.get("dnd")
    if dnd is None:
        dnd = digital.get("dnd_enabled")
    if dnd is None:
        dnd = False

    location = (
        raw.get("location")
        or loc_mob.get("location")
        or loc_mob.get("location_type")
        or cur_event.get("location")
        or "unknown"
    )

    urgency = (
        raw.get("urgency")
        or perception.get("urgency")
        or details.get("urgency")
        or "medium"
    )

    data_quality = raw.get("data_quality") or evidence_blk.get("data_quality") or "good"
    perc_conf = raw.get("perception_confidence")
    if perc_conf is None:
        perc_conf = perception.get("confidence", 0.90)

    return {
        "situation_id": raw.get("situation_id") or "SIT_0001",
        "user_id": raw.get("user_id") or default_user_id,
        "subtype": str(subtype),
        "caller_id": caller_id,
        "event_title": str(event_title),
        "activity": str(activity),
        "stress": str(stress),
        "dnd": bool(dnd),
        "location": str(location),
        "urgency": str(urgency),
        "data_quality": str(data_quality),
        "perception_confidence": float(perc_conf),
        "trigger_summary": raw.get("trigger_summary") or ctx_sum.get("trigger_summary"),
        "raw_perception": raw if perception or comm or details else None,
    }




# =============================================================================
# ACTION PARAMETER & DRAFT MESSAGE BUILDERS
# =============================================================================

def _build_draft_message(subtype: str, caller_name: str, activity: str, event_title: str) -> str:
    act_clean = activity.replace("_", " ")
    if subtype == "upcoming_conflict":
        return f"Hi {caller_name}, wrapping up {act_clean} now — I may be 5 minutes late to {event_title}."
    if subtype == "incoming_email":
        return f"Dear {caller_name}, thank you for the update. I have noted the timeline and will follow up shortly."
    if subtype == "incoming_message":
        return f"Hey {caller_name}, currently in {act_clean} — I'll check your message and reply right after!"
    return f"Hey {caller_name}, I'm currently in {act_clean} ({event_title}) — will call you back shortly!"



def build_action_parameters(
    action_type: str,
    snapshot: dict[str, Any],
    caller_name: str,
    draft_message: str | None,
) -> dict[str, Any]:
    caller_id = snapshot.get("caller_id")
    sit_id = snapshot.get("situation_id", "SIT")
    activity = str(snapshot.get("activity", "busy")).replace("_", " ")

    if action_type in {"send_message", "draft_reply"}:
        msg = draft_message or _build_draft_message(
            str(snapshot.get("subtype", "incoming_call")),
            caller_name,
            str(snapshot.get("activity", "in_meeting")),
            str(snapshot.get("event_title", "my session")),
        )
        return {
            "recipient_id": caller_id,
            "channel": "whatsapp",
            "purpose": f"Let {caller_name} know the user is in {activity} and will get back to them",
            "message": msg,
        }
    if action_type in {"silence_call", "answer_call"}:
        return {"call_id": f"CALL_{sit_id}"}
    if action_type == "send_watch_notification":
        return {
            "device": "galaxy_watch",
            "recipient_id": caller_id,
            "title": f"{caller_name} • {snapshot.get('subtype', '').replace('_', ' ').title()}",
            "message": f"Alert forwarded silently to watch during {activity}.",
        }
    if action_type == "defer_notification":
        return {"defer_minutes": 30, "subtype": snapshot.get("subtype")}
    if action_type == "add_calendar_reminder":
        return {"event_title": f"Follow up with {caller_name}", "source": snapshot.get("subtype")}
    if action_type == "summarize_email":
        return {"sender_id": caller_id, "summary_lines": 2}
    if action_type == "enable_dnd":
        return {"duration_minutes": 30}
    if action_type == "suggest_break":
        return {"break_minutes": 5, "activity": "breathing_and_hydration"}
    if action_type == "flag_for_user":
        return {"guardrail": "HR_004", "manual_review_required": True, "sender_id": caller_id}
    return {}


