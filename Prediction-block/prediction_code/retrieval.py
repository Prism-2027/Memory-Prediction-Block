"""Step 2: pull only the memory that matters for this snapshot (every entry keeps its id)."""
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Set, Tuple

from prediction_code import config
from prediction_code import schema_adapter as A
from prediction_code import snapshot_utils as su
from prediction_code.memory_loader import MemoryStore


@dataclass
class MemoryBundle:
    user_id: str
    person_id: Optional[str]
    relationship: Optional[Dict[str, Any]] = None
    values: List[Dict[str, Any]] = field(default_factory=list)              # matched value entries
    suppressed_values: List[Tuple[str, str]] = field(default_factory=list)  # (VAL id, exception)
    hard_rules: List[Dict[str, Any]] = field(default_factory=list)          # every HR_xxx rule
    episodes: List[Tuple[Dict[str, Any], float]] = field(default_factory=list)
    triggers: Set[str] = field(default_factory=set)
    flags: Set[str] = field(default_factory=set)

    def citable_ids(self) -> Set[str]:
        """Ids the LLM may cite (episodes are scored by code, never cited by the LLM)."""
        ids = {A.doc_id(v) for v in self.values}
        if self.relationship:
            ids.add(A.doc_id(self.relationship))
        return ids


@dataclass
class MatchContext:
    snapshot: Dict[str, Any]
    relationship: Optional[Dict[str, Any]]
    triggers: Set[str]
    flags: Set[str]


# ---- Conditions a value entry must satisfy to apply. Each returns True if OK.
# To support a NEW condition in the value model: write one small function and append it to
# CONDITION_CHECKS (and add its field to schema_adapter.PATHS["value"]).
def check_domain(val, ctx: MatchContext) -> bool:
    """A value applies if its domain is the situation_type or is listed for it in config.SITUATION_DOMAINS
    (real values use topical domains such as "focus" or "academic")."""
    stype = A.get("snapshot", ctx.snapshot, "situation_type")
    dom = A.get("value", val, "domain")
    if not (stype and dom) or dom == stype:
        return True
    return dom in config.SITUATION_DOMAINS.get(stype, ())


def check_roles(val, ctx: MatchContext) -> bool:
    roles = A.get("value", val, "roles")
    if not roles:
        return True
    return bool(ctx.relationship) and A.get("relationship", ctx.relationship, "role") in roles


def check_min_closeness(val, ctx: MatchContext) -> bool:
    need = A.num("value", val, "min_closeness")
    if need is None:
        return True
    have = A.num("relationship", ctx.relationship, "closeness") if ctx.relationship else None
    return have is not None and have >= need


def check_trigger(val, ctx: MatchContext) -> bool:
    trig = A.get("value", val, "trigger")
    return not trig or trig in ctx.triggers


CONDITION_CHECKS: List[Callable[[Dict[str, Any], MatchContext], bool]] = [
    check_domain, check_roles, check_min_closeness, check_trigger]


def value_applies(val: Dict[str, Any], ctx: MatchContext) -> bool:
    return all(check(val, ctx) for check in CONDITION_CHECKS)


def _trigger_phrase(subtype: Optional[str], snapshot: Dict[str, Any], who: Optional[str]) -> Optional[str]:
    """Short phrase about what happened, written like the trigger_summary of an episode
    (Rahul called twice ... / Important email from Vikram mentioning an updated deadline)."""
    if subtype == "incoming_call":
        calls = A.get("snapshot", snapshot, "call_frequency")
        return (f"{who} called {calls} times" if calls else f"call from {who}") if who else None
    if subtype == "incoming_message":
        return f"unread message from {who}" if who else "unread message"
    if subtype == "incoming_email":
        deadline = " mentioning a deadline" if A.get("snapshot", snapshot, "email_deadline") else ""
        return (f"email from {who}" if who else "email") + deadline
    if subtype == "upcoming_conflict":
        return "scheduled meeting starts soon"
    if subtype == "payment_notification":
        return "payment request received"
    if subtype == "stress_spike":
        return "elevated heart rate"
    return None


def episode_context(snapshot: Dict[str, Any], person_id: Optional[str], flags: Set[str],
                    person_name: Optional[str] = None) -> Dict[str, Any]:
    stress = next((lvl for f, lvl in config.STRESS_FLAG_LEVEL.items() if f in flags), None)
    subtype = A.get("snapshot", snapshot, "situation_subtype")
    kw = [kw for f, kw in config.FLAG_KEYWORDS.items() if f in flags]
    # Query text for the embedding model. It mirrors how an episode is written
    # ("incoming_call | meeting | high | Rahul called twice ... during a calendar block"),
    # and fields that are unknown are left out instead of printing "None".
    who = person_name or person_id
    title = A.get("snapshot", snapshot, "event_title")
    # call snapshots keep the original wording; the other situations name what the user is really doing
    # ("studying", not the matching keyword "study")
    activity = None if subtype == "incoming_call" else A.get("snapshot", snapshot, "detected_activity")
    what = activity if activity and activity != "unknown" else (", ".join(kw) or None)
    parts = [subtype, what if subtype != "incoming_call" else (", ".join(kw) or None),
             f"{stress} stress" if stress else None,
             _trigger_phrase(subtype, snapshot, who),
             f"during {title}" if title else None]
    return {"subtype": subtype, "person_id": person_id, "stress_level": stress,
            "activity_keywords": kw, "text": " | ".join(str(x) for x in parts if x)}


def build_bundle(snapshot: Dict[str, Any], store: MemoryStore) -> MemoryBundle:
    user_id = A.get("snapshot", snapshot, "user_id")
    person_id = su.primary_person_id(snapshot)
    bundle = MemoryBundle(user_id=user_id, person_id=person_id,
                          triggers=su.derive_triggers(snapshot), flags=su.derive_state_flags(snapshot))
    bundle.relationship = store.get_relationship(user_id, person_id) if person_id else None
    ctx = MatchContext(snapshot, bundle.relationship, bundle.triggers, bundle.flags)

    rules_from_store = getattr(store, "get_hard_rules", None)       # new: rules come from their own place
    if rules_from_store:
        bundle.hard_rules = [r for r in rules_from_store(user_id) if isinstance(r, dict)]
    for val in store.get_values(user_id):
        if not rules_from_store:                                    # old stores: rules sit inside the value entry
            bundle.hard_rules.extend(r for r in (A.get("value", val, "hard_rules", []) or []) if isinstance(r, dict))
        if not value_applies(val, ctx):
            continue
        hit = next((e for e in (A.get("value", val, "exceptions", []) or []) if e in bundle.flags), None)
        if hit:
            bundle.suppressed_values.append((A.doc_id(val), hit))
        else:
            bundle.values.append(val)

    name = A.get("relationship", bundle.relationship, "name") if bundle.relationship else None
    bundle.episodes = store.search_episodes(
        user_id, episode_context(snapshot, person_id, bundle.flags, name), config.TOP_K_EPISODES)
    return bundle