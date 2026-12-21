"""THE ONLY FILE THAT KNOWS FIELD NAMES of the Snapshot / Value / Relationship / Episodic memory.

If the memory schema changes (a field renamed, moved or added), edit the dotted paths below.
No other file needs to change. A name can list several paths: the first one found wins, so
old and new schema versions both keep working.

Use from other modules:  A.get("value", doc, "priority", 1.0)
"""
from typing import Any, Dict, List, Optional

# ---- how to recognise what a memory document is (by its id)
ID_KEY = "_id"
ID_PREFIX = {"episode": "EP_", "value": "VAL_", "relationship": "REL_"}

# ---- Situation Snapshot  (Persona-Memory/Situation_Snapshot.json)
SNAPSHOT_SKIP_SECTIONS = {"schema_version", "situation_id", "user_id", "timestamps", "persona_context",
                          "evidence", "privacy_and_permissions", "other_signals"}

PATHS: Dict[str, Dict[str, List[str]]] = {
    "snapshot": {
        "situation_id": ["situation_id"],
        "user_id": ["user_id"],
        "detected_at": ["timestamps.situation_detected_at"],
        "situation_type": ["perception.situation_type"],
        "situation_subtype": ["perception.situation_subtype"],
        "people": ["entities.people"],
        # ---- phone call (single object `phone_call` or list `phone_calls`)
        "caller_id": ["communication.phone_call.caller_id", "communication.phone_calls.0.caller_id"],
        "call_id": ["communication.phone_call.call_id", "communication.phone_calls.0.call_id"],
        "call_frequency": ["communication.phone_call.call_frequency", "communication.phone_calls.0.call_frequency"],
        # ---- messages (WhatsApp, SMS, other apps)
        "message_id": ["communication.whatsapp.message_id", "communication.whatsapp_messages.0.message_id",
                       "communication.sms.message_id", "communication.sms_messages.0.message_id",
                       "communication.other_messaging_apps.message_id", "communication.other_messaging_apps.0.message_id"],
        "whatsapp_sender": ["communication.whatsapp.sender_id", "communication.whatsapp_messages.0.sender_id"],
        "sms_sender": ["communication.sms.sender_id", "communication.sms_messages.0.sender_id"],
        "other_app_platform": ["communication.other_messaging_apps.platform", "communication.other_messaging_apps.0.platform"],
        "unread_messages": ["communication.whatsapp.unread_message_count", "communication.whatsapp_messages.0.unread_message_count"],
        # ---- email
        "email_id": ["communication.email.email_id", "communication.emails.0.email_id"],
        "email_deadline": ["communication.email.extracted_deadline", "communication.emails.0.extracted_deadline"],
        "email_requires_response": ["communication.email.requires_response", "communication.emails.0.requires_response"],
        "email_intent": ["communication.email.extracted_intent", "communication.emails.0.extracted_intent"],
        # ---- the other person in the situation (caller / sender / notification sender). First one found wins.
        "counterpart_id": ["communication.phone_call.caller_id", "communication.phone_calls.0.caller_id",
                           "communication.whatsapp.sender_id", "communication.whatsapp_messages.0.sender_id",
                           "communication.sms.sender_id", "communication.sms_messages.0.sender_id",
                           "communication.email.sender_id", "communication.emails.0.sender_id",
                           "communication.other_messaging_apps.sender_id", "communication.other_messaging_apps.0.sender_id",
                           "digital_activity.notification_event.sender_id", "digital_activity.notification_events.0.sender_id"],
        # ---- notifications (payment alerts etc.)
        "notification_id": ["digital_activity.notification_event.notification_id",
                            "digital_activity.notification_events.0.notification_id"],
        "notification_category": ["digital_activity.notification_event.category",
                                  "digital_activity.notification_events.0.category"],
        "notification_app": ["digital_activity.notification_event.app_name",
                             "digital_activity.notification_events.0.app_name"],
        # ---- calendar
        "event_title": ["calendar_and_schedule.current_event.title"],
        "event_type": ["calendar_and_schedule.current_event.event_type"],
        "event_ongoing": ["calendar_and_schedule.current_event.is_ongoing"],
        "event_end": ["calendar_and_schedule.current_event.end_time"],
        "calendar_event_id": ["calendar_and_schedule.upcoming_events.0.event_id",
                              "calendar_and_schedule.current_event.event_id"],
        "next_event_time": ["calendar_and_schedule.next_event_time", "calendar_and_schedule.upcoming_events.0.start_time"],
        "schedule_conflict": ["calendar_and_schedule.schedule_conflict"],
        # ---- wearable (single object or list of windows: the newest window first, then the first one)
        "stress": ["wearable_and_health_signals.stress_indicator", "wearable_and_health_signals.-1.stress_indicator",
                   "wearable_and_health_signals.0.stress_indicator"],
        "activity": ["wearable_and_health_signals.activity_recognition", "wearable_and_health_signals.-1.activity_recognition",
                     "wearable_and_health_signals.0.activity_recognition"],
        "heart_rate": ["wearable_and_health_signals.heart_rate_bpm", "wearable_and_health_signals.-1.heart_rate_bpm",
                       "wearable_and_health_signals.0.heart_rate_bpm"],
        "heart_rate_trend": ["wearable_and_health_signals.heart_rate_trend",
                             "wearable_and_health_signals.-1.heart_rate_trend", "wearable_and_health_signals.0.heart_rate_trend"],
        "workout_type": ["wearable_and_health_signals.workout_type", "wearable_and_health_signals.-1.workout_type",
                         "wearable_and_health_signals.0.workout_type"],
        # ---- location, device, time
        "travel_mode": ["location_and_mobility.travel_mode", "location_and_mobility.-1.travel_mode",
                        "location_and_mobility.0.travel_mode"],
        "dnd": ["digital_activity.dnd_enabled"],
        "location": ["location_and_mobility.location", "location_and_mobility.-1.location", "location_and_mobility.0.location"],
        "time_of_day": ["temporal_context.time_of_day"],
        "trigger_event_id": ["trigger.trigger_event_id"],
        # ---- the appraiser's own judgement
        "urgency": ["perception.urgency"],
        "detected_activity": ["perception.detected_user_activity"],
        "perception_confidence": ["perception.confidence"],
        "data_quality": ["evidence.data_quality"],
    },
    "person": {"id": ["person_id"]},
    # ---- Value memory  (schemas/value_memory_sample.json)
    "value": {
        "user_id": ["user_id"],
        "name": ["value_name"],
        "statement": ["statement"],
        "domain": ["domain"],
        "active": ["active"],
        "priority": ["priority_weight"],
        "confidence": ["provenance.confidence"],
        "status": ["validation.status"],
        "roles": ["conditions.applies_to_roles"],
        "min_closeness": ["conditions.min_closeness"],
        "trigger": ["conditions.trigger"],
        "exceptions": ["exceptions"],
        "preferred_action": ["behavioral_preference.preferred_action"],
        "avoid_actions": ["behavioral_preference.avoid_actions"],
        "tone": ["behavioral_preference.tone_guidance"],
        "hard_rules": ["hard_rules.rules"],
    },
    "hard_rule": {"id": ["rule_id"], "text": ["rule"]},
    # ---- Relationship memory  (schemas/relationship_memory_sample.json)
    "relationship": {
        "user_id": ["user_id"],
        "person_id": ["person_id"],
        "name": ["identity.name"],
        "role": ["identity.role"],
        "closeness": ["scores.closeness.value"],
        "trust": ["scores.trust.value"],
        "importance": ["scores.importance.value"],
        "closeness_conf": ["scores.closeness.confidence"],
        "trust_conf": ["scores.trust.confidence"],
        "importance_conf": ["scores.importance.confidence"],
        "status": ["tie_state.current_status"],
        "tension": ["tie_state.recent_tension"],
        "user_patterns": ["behavioral_patterns.user_behavior"],
        "other_patterns": ["behavioral_patterns.other_person_behavior"],
        "preferred_channels": ["communication_preferences.preferred_channels"],
        "response_minutes": ["interaction_stats.average_response_time_minutes"],
        "boundaries": ["relationship_boundaries.known_boundaries"],
    },
    "pattern": {"name": ["pattern"]},
    # ---- Episodic memory  (schemas/Episodic_memory_Sample.json)
    "episode": {
        "user_id": ["user_id"],
        "timestamp": ["timestamp"],
        "subtype": ["context_summary.situation_subtype", "situation_subtype"],
        "entities": ["entities_involved"],
        "activity": ["context_summary.user_activity", "activity"],
        "stress": ["context_summary.stress_level", "stress_level"],
        "trigger_summary": ["context_summary.trigger_summary"],
        "chosen_action": ["decision_and_outcome.selected_action.action_type", "chosen_action"],
        "feedback": ["decision_and_outcome.evaluation.user_feedback_score", "user_feedback_score"],
    },
}

# Which named fields the LLM labeler gets to see for each memory entry.
# To show the LLM a new field: add its name here (and its path above).
LLM_FIELDS = {
    "value": ["name", "statement", "preferred_action", "avoid_actions", "tone", "priority"],
    "relationship": ["name", "role", "closeness", "trust", "importance", "status", "tension",
                     "user_patterns", "other_patterns", "preferred_channels", "response_minutes", "boundaries"],
}
PATTERN_LIST_FIELDS = {"user_patterns", "other_patterns"}   # shown to the LLM as pattern names only


def _dig(doc: Any, path: str) -> Any:
    """Follows a dotted path. A path part can also be a list index ("0", "-1" = last), so one field name can read
    both snapshot layouts: a single object (communication.phone_call.caller_id) and a list of objects
    (communication.phone_calls.0.caller_id)."""
    cur = doc
    for key in path.split("."):
        if isinstance(cur, dict) and key in cur:
            cur = cur[key]
        elif isinstance(cur, list) and key.lstrip("-").isdigit() and -len(cur) <= int(key) < len(cur):
            cur = cur[int(key)]
        else:
            return None
    return cur


def get(entity: str, doc: Any, name: str, default: Any = None) -> Any:
    """Value of the named field, or `default`. An unknown `name` raises KeyError on purpose
    (it means a typo in the code, not a data problem)."""
    for path in PATHS[entity][name]:
        v = _dig(doc, path)
        if v is not None:
            return v
    return default


def num(entity: str, doc: Any, name: str, default: Optional[float] = None) -> Optional[float]:
    """Like get(), but always a float (or `default` if missing / not a number)."""
    v = get(entity, doc, name)
    try:
        return float(v) if v is not None and not isinstance(v, bool) else default
    except (TypeError, ValueError):
        return default


def snap_id(name: str) -> str:
    """Citable id of a snapshot field, e.g. snap_id('event_ongoing')."""
    return "SNAP." + PATHS["snapshot"][name][0]


def doc_id(doc: Dict[str, Any]) -> str:
    return str(doc.get(ID_KEY, ""))


def kind_of(an_id: str) -> Optional[str]:
    if an_id.startswith("SNAP."):
        return "snapshot"
    for kind, prefix in ID_PREFIX.items():
        if an_id.startswith(prefix):
            return kind
    return None


def pattern_names(items: Any) -> List[str]:
    if not isinstance(items, list):
        return []
    return [n for n in (get("pattern", p, "name") for p in items) if n]