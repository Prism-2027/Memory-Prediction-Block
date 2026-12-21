"""Reads a Situation Snapshot (plain dict). Field names come from schema_adapter."""
from datetime import datetime, timezone
from typing import Any, Callable, Dict, List, Optional, Set

from prediction_code import config
from prediction_code import schema_adapter as A
def _g(snapshot: Dict[str, Any], name: str, default=None):
    return A.get("snapshot", snapshot, name, default)


def flatten_snapshot(snapshot: Dict[str, Any]) -> Dict[str, Any]:
    """Citable view: {"SNAP.communication.phone_call.call_frequency": 3, ...}.
    Null / empty values are dropped, so only real facts can be cited."""
    out: Dict[str, Any] = {}

    def walk(prefix: str, node: Any):
        if isinstance(node, dict):
            for k, v in node.items():
                walk(f"{prefix}.{k}", v)
        elif isinstance(node, list):
            for i, v in enumerate(node):
                walk(f"{prefix}.{i}", v)
        elif node is not None and node != "":
            out[prefix] = node

    for key, val in snapshot.items():
        if key in A.SNAPSHOT_SKIP_SECTIONS or key.startswith("_"):
            continue
        walk(f"SNAP.{key}", val)
    return out


def parse_time(ts: Any) -> Optional[datetime]:
    if not isinstance(ts, str) or not ts:
        return None
    try:
        dt = datetime.fromisoformat(ts.replace("Z", "+00:00"))
    except ValueError:
        return None
    return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)


def snapshot_time(snapshot: Dict[str, Any]) -> datetime:
    """'Now' for the prediction = when the situation was detected (keeps runs reproducible)."""
    return parse_time(_g(snapshot, "detected_at")) or datetime.now(timezone.utc)


def primary_person_id(snapshot: Dict[str, Any]) -> Optional[str]:
    people = _g(snapshot, "people", [])
    if isinstance(people, list) and people and isinstance(people[0], dict):
        pid = A.get("person", people[0], "id")
        if pid:
            return pid
    return _g(snapshot, "counterpart_id")


# ---- Triggers: names used in Value Memory `conditions.trigger`.
# To add a trigger, add ONE entry: name -> function(snapshot) -> bool
def _low(s: Dict[str, Any], name: str) -> str:
    return str(_g(s, name) or "").lower()


def _subtype(s: Dict[str, Any]) -> str:
    return _low(s, "situation_subtype")


def _activity(s: Dict[str, Any]) -> str:
    """What the user is doing: the wearable's activity, else the appraiser's detected_user_activity."""
    return _low(s, "activity") or _low(s, "detected_activity")


def _working_out(s: Dict[str, Any]) -> bool:
    return any(w in _activity(s) for w in ("workout", "gym", "exercise")) or bool(_g(s, "workout_type"))


def _is_urgent(s: Dict[str, Any]) -> bool:
    return _low(s, "urgency") in config.URGENT_LEVELS


def _is_late_night(s: Dict[str, Any]) -> bool:
    if _low(s, "time_of_day") in ("night", "late_night"):
        return True
    t = parse_time(_g(s, "detected_at"))       # keeps the offset written in the timestamp, so .hour is the local hour
    if t is None:
        return False
    start, end = config.LATE_NIGHT_HOURS
    return t.hour >= start or t.hour < end


NOTIFICATION_SUBTYPES = ("incoming_message", "incoming_email", "payment_notification")

TRIGGER_RULES: Dict[str, Callable[[Dict[str, Any]], bool]] = {
    # one trigger per situation_subtype (the subtype name itself)
    "incoming_call": lambda s: _subtype(s) == "incoming_call",
    "incoming_message": lambda s: _subtype(s) == "incoming_message",
    "incoming_email": lambda s: _subtype(s) == "incoming_email",
    "upcoming_conflict": lambda s: _subtype(s) == "upcoming_conflict",
    "payment_notification": lambda s: _subtype(s) == "payment_notification",
    "stress_spike": lambda s: _subtype(s) == "stress_spike",
    # more specific triggers (the names real Value Memory entries use)
    "repeated_incoming_calls": lambda s: (_subtype(s) == "incoming_call"
                                          and (_g(s, "call_frequency") or 0) >= config.REPEATED_CALL_MIN),
    "repeated_incoming_messages": lambda s: (_subtype(s) == "incoming_message"
                                             and (_g(s, "unread_messages") or 0) >= config.REPEATED_MESSAGE_MIN),
    "incoming_call_or_urgent_message": lambda s: (_subtype(s) == "incoming_call"
                                                  or (_subtype(s) == "incoming_message" and _is_urgent(s))),
    "non_urgent_notification_during_event": lambda s: (_subtype(s) in NOTIFICATION_SUBTYPES
                                                       and bool(_g(s, "event_ongoing")) and not _is_urgent(s)),
    "email_with_deadline_or_action_item": lambda s: (_subtype(s) == "incoming_email" and (
        bool(_g(s, "email_deadline")) or bool(_g(s, "email_requires_response")) or bool(_g(s, "email_intent")))),
    "late_night_notification": lambda s: _subtype(s) in NOTIFICATION_SUBTYPES and _is_late_night(s),
    "message_during_workout": lambda s: _subtype(s) == "incoming_message" and _working_out(s),
}


# ---- State flags: used for Value Memory `exceptions` (driving, in_exam, ...) and episode matching.
# To add a flag, add ONE entry: name -> function(snapshot) -> bool
FLAG_RULES: Dict[str, Callable[[Dict[str, Any]], bool]] = {
    "driving": lambda s: _low(s, "travel_mode") == "driving" or _low(s, "activity") in ("driving", "in_vehicle"),
    "in_exam": lambda s: _low(s, "event_type") == "exam" or "exam" in _low(s, "event_title"),
    "sleeping": lambda s: _low(s, "activity") == "sleeping",
    "in_meeting": lambda s: bool(_g(s, "event_ongoing")) and _low(s, "event_type") in ("meeting", "work", "class"),
    "high_stress": lambda s: _low(s, "stress") in ("high", "very_high"),
    # activities that also appear in episodes (user_activity): commuting, studying, coding_session, gym_workout
    "commuting": lambda s: "commut" in _activity(s),
    "studying": lambda s: "study" in _activity(s),
    "coding": lambda s: "cod" in _activity(s),
    "working_out": _working_out,
}


def _evaluate(rules: Dict[str, Callable[[Dict[str, Any]], bool]], snapshot: Dict[str, Any]) -> Set[str]:
    out: Set[str] = set()
    for name, rule in rules.items():
        try:
            if rule(snapshot):
                out.add(name)
        except (TypeError, ValueError):       # malformed field -> rule simply does not fire
            pass
    return out


def derive_triggers(snapshot: Dict[str, Any]) -> Set[str]:
    return _evaluate(TRIGGER_RULES, snapshot)


def derive_state_flags(snapshot: Dict[str, Any]) -> Set[str]:
    return _evaluate(FLAG_RULES, snapshot)


def key_fields(snapshot: Dict[str, Any]) -> List[str]:
    """The fields that matter for this situation_subtype (config.KEY_FIELDS_BY_SUBTYPE, else config.KEY_FIELDS)."""
    return config.KEY_FIELDS_BY_SUBTYPE.get(_g(snapshot, "situation_subtype"), config.KEY_FIELDS)


def missing_key_fields(snapshot: Dict[str, Any]) -> List[str]:
    return [n for n in key_fields(snapshot) if _g(snapshot, n) in (None, "", "unknown")]


def message_channel(snapshot: Dict[str, Any]) -> Optional[str]:
    """Channel an incoming message arrived on (whatsapp, sms or the other app's name), None if unknown.
    A reply is proposed on the same channel."""
    if _g(snapshot, "whatsapp_sender"):
        return "whatsapp"
    if _g(snapshot, "sms_sender"):
        return "sms"
    other = _low(snapshot, "other_app_platform")
    return other if other in config.TEXT_CHANNELS else None