"""Reads a Situation Snapshot (plain dict). Field names come from schema_adapter."""
from datetime import datetime, timezone
from typing import Any, Callable, Dict, List, Optional, Set

from prediction_block import config
from prediction_block import schema_adapter as A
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
    return _g(snapshot, "caller_id")


# ---- Triggers: names used in Value Memory `conditions.trigger`.
# To add a trigger, add ONE entry: name -> function(snapshot) -> bool
TRIGGER_RULES: Dict[str, Callable[[Dict[str, Any]], bool]] = {
    "incoming_call": lambda s: _g(s, "situation_subtype") == "incoming_call",
    "repeated_incoming_calls": lambda s: (_g(s, "situation_subtype") == "incoming_call"
                                          and (_g(s, "call_frequency") or 0) >= config.REPEATED_CALL_MIN),
}


def _low(s: Dict[str, Any], name: str) -> str:
    return str(_g(s, name) or "").lower()


# ---- State flags: used for Value Memory `exceptions` (driving, in_exam, ...) and episode matching.
# To add a flag, add ONE entry: name -> function(snapshot) -> bool
FLAG_RULES: Dict[str, Callable[[Dict[str, Any]], bool]] = {
    "driving": lambda s: _low(s, "travel_mode") == "driving" or _low(s, "activity") in ("driving", "in_vehicle"),
    "in_exam": lambda s: _low(s, "event_type") == "exam" or "exam" in _low(s, "event_title"),
    "sleeping": lambda s: _low(s, "activity") == "sleeping",
    "in_meeting": lambda s: bool(_g(s, "event_ongoing")) and _low(s, "event_type") in ("meeting", "work", "class"),
    "high_stress": lambda s: _low(s, "stress") in ("high", "very_high"),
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


def missing_key_fields(snapshot: Dict[str, Any]) -> List[str]:
    return [n for n in config.KEY_FIELDS if _g(snapshot, n) in (None, "", "unknown")]
