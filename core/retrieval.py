"""core/retrieval.py — Memory fetching, MiniLM Hybrid RAG, value pre-filtering & role rules."""

from __future__ import annotations

import hashlib
import json
import math
import re
from pathlib import Path
from typing import Any

from pymongo import MongoClient

from core.config import (
    MAX_EVIDENCE_ITEMS,
    REPEATED_CALL_MIN,
    ROLE_RULES_PATH,
    SEMANTIC_WEIGHT,
    SITUATION_DOMAINS,
    SITUATION_TYPE_MAP,
    STRENGTH_WEIGHT,
    URGENT_LEVELS,
)
from core.db import (
    ep_context,
    ep_eval,
    parse_age_days,
    rel_identity,
    val_meta,
)

# =============================================================================
# 4. FAST INDEXED MEMORY FETCH & RAG (OPTIMIZED FOR 10,000+ EPISODES)
# =============================================================================

def fetch_memory(client: MongoClient, read_db: str, user_id: str, snapshot: dict[str, Any]) -> dict[str, Any]:
    db = client[read_db]

    subtype = snapshot.get("subtype", "incoming_call")
    caller_id = snapshot.get("caller_id")
    user_filter = {"$or": [{"user_id": user_id}, {"user_id": None}]}
    sub_filter = {"$or": [{"context_summary.situation_subtype": subtype}, {"situation_subtype": subtype}]}

    # Targeted query: prioritize episodes matching this caller + subtype, then recent subtype episodes
    ep_map: dict[str, dict[str, Any]] = {}
    if caller_id:
        caller_eps = list(
            db["Episodic_Memory"]
            .find({"$and": [user_filter, sub_filter, {"entities_involved": caller_id}]})
            .sort("timestamp", -1)
            .limit(80)
        )
        for e in caller_eps:
            ep_map[str(e.get("_id"))] = e

    recent_sub_eps = list(
        db["Episodic_Memory"]
        .find({"$and": [user_filter, sub_filter]})
        .sort("timestamp", -1)
        .limit(120)
    )
    for e in recent_sub_eps:
        ep_map.setdefault(str(e.get("_id")), e)

    episodes = list(ep_map.values())

    # Fetch caller relationship directly + sample relationships list
    caller_rel = None
    if caller_id:
        caller_rel = db["Relationship_Memory"].find_one(
            {"$and": [user_filter, {"$or": [{"person_id": caller_id}, {"_id": caller_id}]}]}
        )
    relationships = [caller_rel] if caller_rel else list(db["Relationship_Memory"].find(user_filter).limit(95))

    values = list(db["Value_Model"].find({"active": {"$ne": False}, "$or": [{"user_id": user_id}, {"user_id": None}]}))
    hard_rule_docs = list(db["Hard_Rules"].find({"active": {"$ne": False}}))

    similar_episodes = search_episodes(episodes, snapshot, top_k=5)

    active_rule_ids: set[str] = set()
    for doc in hard_rule_docs:
        for rule in doc.get("rules", []):
            if rule.get("rule_id"):
                active_rule_ids.add(rule["rule_id"])

    return {
        "episodes": episodes,
        "similar_episodes": similar_episodes,
        "relationship": caller_rel,
        "all_relationships": relationships,
        "values": values,
        "hard_rule_docs": hard_rule_docs,
        "active_rule_ids": active_rule_ids,
    }


# =============================================================================
# 4b. HYBRID RAG EMBEDDER, VALUE PRE-FILTERING & ROLE RULES (SYNCED WITH prediction_code)
# =============================================================================

_EMBEDDER_INSTANCE: Any = None
_EMBEDDER_KIND: str = "uninitialized"
_EP_VEC_CACHE: dict[str, list[float]] = {}
_ROLE_RULES_CACHE: dict[tuple[str, int], list[dict[str, Any]]] = {}


class _HashEmbedder:
    """Fast deterministic offline stand-in if MiniLM cannot be loaded locally."""
    def __init__(self, dim: int = 256):
        self.dim = dim

    def embed(self, texts: list[str]) -> list[list[float]]:
        out: list[list[float]] = []
        for t in texts:
            v = [0.0] * self.dim
            for w in re.findall(r"[a-z0-9_]+", t.lower()):
                v[int(hashlib.md5(w.encode()).hexdigest(), 16) % self.dim] += 1.0
            n = math.sqrt(sum(x * x for x in v)) or 1.0
            out.append([x / n for x in v])
        return out


class _LocalMiniLMEmbedder:
    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2"):
        from sentence_transformers import SentenceTransformer
        self.model = SentenceTransformer(model_name, local_files_only=True)

    def embed(self, texts: list[str]) -> list[list[float]]:
        return self.model.encode(texts, normalize_embeddings=True).tolist()


def get_embedder() -> tuple[Any, str]:
    """Lazily initialize MiniLM local embedder (offline) with HashEmbedder fallback."""
    global _EMBEDDER_INSTANCE, _EMBEDDER_KIND
    if _EMBEDDER_INSTANCE is None:
        try:
            _EMBEDDER_INSTANCE = _LocalMiniLMEmbedder()
            _EMBEDDER_KIND = "minilm_local"
        except Exception:
            _EMBEDDER_INSTANCE = _HashEmbedder()
            _EMBEDDER_KIND = "hash_fallback"
    return _EMBEDDER_INSTANCE, _EMBEDDER_KIND


def _cosine(a: list[float], b: list[float]) -> float:
    return sum(x * y for x, y in zip(a, b))


def _episode_text(ep: dict[str, Any]) -> str:
    sub, act, stress, trig = ep_context(ep)
    parts = [p for p in (sub, act, stress, trig) if p and p != "unknown"]
    return " | ".join(parts)


def _snapshot_query_text(snapshot: dict[str, Any]) -> str:
    sub = str(snapshot.get("subtype", ""))
    act = str(snapshot.get("activity", ""))
    stress = str(snapshot.get("stress", ""))
    trig = str(snapshot.get("trigger_summary") or snapshot.get("event_title") or "")
    parts = [p for p in (sub, act, stress, trig) if p and p != "unknown"]
    return " | ".join(parts)


def derive_state_flags(snapshot: dict[str, Any]) -> set[str]:
    act = str(snapshot.get("activity", "")).strip().lower()
    ev_title = str(snapshot.get("event_title", "")).strip().lower()
    stress = str(snapshot.get("stress", "")).strip().lower()
    flags: set[str] = set()
    if act in {"driving", "in_vehicle"}:
        flags.add("driving")
    if act == "in_exam" or "exam" in ev_title:
        flags.add("in_exam")
    if act == "sleeping":
        flags.add("sleeping")
    if act in {"in_meeting", "critical_meeting"} or "meeting" in ev_title:
        flags.add("in_meeting")
    if stress in {"high", "very_high"}:
        flags.add("high_stress")
    if "commut" in act:
        flags.add("commuting")
    if "study" in act:
        flags.add("studying")
    if "cod" in act or act == "deep_work":
        flags.add("coding")
    if any(w in act for w in ("workout", "gym", "exercise")):
        flags.add("working_out")
    return flags


def derive_triggers(snapshot: dict[str, Any], flags: set[str]) -> set[str]:
    sub = str(snapshot.get("subtype", "")).strip().lower()
    urg = str(snapshot.get("urgency", "")).strip().lower()
    is_urgent = urg in URGENT_LEVELS
    call_freq = int(snapshot.get("call_frequency") or 1)
    triggers: set[str] = {sub} if sub else set()

    if sub == "incoming_call":
        triggers.add("incoming_call_or_urgent_message")
        if call_freq >= REPEATED_CALL_MIN:
            triggers.add("repeated_incoming_calls")
    if sub == "incoming_message":
        if is_urgent:
            triggers.add("incoming_call_or_urgent_message")
        if "working_out" in flags:
            triggers.add("message_during_workout")
    if sub in {"incoming_message", "incoming_email", "payment_notification"}:
        if "in_meeting" in flags and not is_urgent:
            triggers.add("non_urgent_notification_during_event")
        if "sleeping" in flags:
            triggers.add("late_night_notification")
    if sub == "incoming_email":
        triggers.add("email_with_deadline_or_action_item")
    return triggers


def filter_values_for_snapshot(
    values: list[dict[str, Any]],
    snapshot: dict[str, Any],
    relationship: dict[str, Any] | None,
) -> tuple[list[dict[str, Any]], list[tuple[str, str]], set[str], set[str]]:
    """
    Synced with prediction_code/retrieval.py:
      - check_domain, check_roles, check_min_closeness, check_trigger
      - suppress values whose `exceptions` match active state flags
    """
    flags = derive_state_flags(snapshot)
    triggers = derive_triggers(snapshot, flags)
    subtype = str(snapshot.get("subtype", "incoming_call"))
    sit_type = SITUATION_TYPE_MAP.get(subtype, "communication")
    allowed_domains = SITUATION_DOMAINS.get(sit_type, {sit_type})

    _, _, rel_role = rel_identity(relationship) if relationship else ("", "", "")
    rel_closeness = None
    if relationship:
        raw_c = (relationship.get("scores") or {}).get("closeness", {}).get("value")
        if raw_c is not None:
            rel_closeness = float(raw_c)

    matched: list[dict[str, Any]] = []
    suppressed: list[tuple[str, str]] = []

    for v in values:
        vm = val_meta(v)
        vid = vm["value_id"]

        # 1. Domain check
        dom = vm["domain"].lower()
        if dom and dom != sit_type and dom not in allowed_domains:
            continue

        # 2. Role check
        roles = [r.lower() for r in vm["applies_to_roles"]]
        if roles and (not relationship or rel_role.lower() not in roles):
            continue

        # 3. Minimum closeness check
        conds = v.get("conditions") or {}
        need_c = conds.get("min_closeness")
        if need_c is not None and (rel_closeness is None or rel_closeness < float(need_c)):
            continue

        # 4. Trigger check (exact trigger match OR broad subtype alignment for extended rules)
        trig = vm["trigger"].lower()
        if trig and trig not in triggers:
            # Allow extended bulk-import triggers whose subtype prefix matches active subtype
            if subtype == "incoming_call" and "call" not in trig:
                continue
            if subtype == "incoming_message" and "message" not in trig:
                continue
            if subtype == "incoming_email" and "email" not in trig:
                continue
            if subtype == "upcoming_conflict" and "conflict" not in trig and "delay" not in trig and "meeting" not in trig:
                continue
            if subtype == "payment_notification" and "payment" not in trig and "split_bill" not in trig:
                continue
            if subtype == "stress_spike" and "stress" not in trig:
                continue

        # 5. Exception suppression (driving, in_exam, sleeping, etc.)
        hit_exc = next((e for e in vm["exceptions"] if str(e).strip().lower() in flags), None)
        if hit_exc:
            suppressed.append((vid, str(hit_exc)))
            continue

        matched.append(v)

    return matched, suppressed, triggers, flags


def load_role_rules(path: Path | None = None) -> list[dict[str, Any]]:
    p = path or ROLE_RULES_PATH
    if not p.exists():
        return []
    key = (str(p), p.stat().st_mtime_ns)
    if key not in _ROLE_RULES_CACHE:
        try:
            data = json.loads(p.read_text(encoding="utf-8-sig"))
            rules_list = data.get("rules", []) if isinstance(data, dict) else []
            _ROLE_RULES_CACHE[key] = [r for r in rules_list if isinstance(r, dict) and r.get("name")]
        except Exception:
            _ROLE_RULES_CACHE[key] = []
    return _ROLE_RULES_CACHE[key]


def apply_role_rules(
    relationship: dict[str, Any] | None,
    candidates: list[str],
    banned: dict[str, str],
    confirm: dict[str, str],
) -> tuple[list[str], dict[str, str], dict[str, str], list[str]]:
    """Apply settings/role_rules.json on top of Hard_Rules (ban beats confirmation)."""
    applied_role_rules: list[str] = []
    if not relationship:
        return [a for a in candidates if a not in banned], banned, confirm, applied_role_rules

    _, _, role = rel_identity(relationship)
    role_norm = role.strip().lower().replace(" ", "_").replace("-", "_")
    scores = relationship.get("scores") or {}
    cands = set(candidates)

    for rule in load_role_rules():
        rule_roles = {str(r).strip().lower().replace(" ", "_").replace("-", "_") for r in rule.get("roles", [])}
        if rule_roles and role_norm not in rule_roles:
            continue
        score_ok = True
        for metric in ("closeness", "trust", "importance"):
            need = rule.get(f"min_{metric}")
            if need is not None:
                have = (scores.get(metric) or {}).get("value")
                if have is None or float(have) < float(need):
                    score_ok = False
                    break
        if not score_ok:
            continue

        rid = f"ROLE_{str(rule['name']).strip().lower().replace(' ', '_')}"
        hit = False
        for act in rule.get("ban", []):
            if act in cands:
                banned.setdefault(act, rid)
                hit = True
        for act in rule.get("needs_confirmation", []):
            if act in cands:
                confirm.setdefault(act, rid)
                hit = True
        if hit:
            applied_role_rules.append(rid)

    # Ban always beats confirmation
    for act in banned:
        confirm.pop(act, None)

    allowed = [a for a in candidates if a not in banned]
    return allowed, banned, confirm, applied_role_rules


def validate_llm_labels(
    raw: Any,
    allowed_ids: set[str],
    candidate_types: set[str],
    banned: set[str],
) -> tuple[list[dict[str, Any]], list[str]]:
    """Synced with prediction_code/validator.py (rejects hallucinated IDs, EP_*, duplicates, >12 items)."""
    valid: list[dict[str, Any]] = []
    errors: list[str] = []
    items = raw.get("evidence") if isinstance(raw, dict) else None
    if not isinstance(items, list):
        return [], ["output is not a JSON object with an 'evidence' list"]
    seen: set[tuple[str, str]] = set()
    for i, e in enumerate(items):
        if len(valid) >= MAX_EVIDENCE_ITEMS:
            errors.append(f"item {i}: exceeds MAX_EVIDENCE_ITEMS ({MAX_EVIDENCE_ITEMS})")
            break
        if not isinstance(e, dict):
            errors.append(f"item {i}: not an object")
            continue
        eid, action = e.get("id"), e.get("action")
        if isinstance(eid, str) and eid.startswith("EP_"):
            errors.append(f"item {i}: {eid} is an episode; episodes are scored by code")
        elif not isinstance(eid, str) or (eid not in allowed_ids and not eid.startswith("SNAP.")):
            errors.append(f"item {i}: id {eid!r} does not exist in the input")
        elif action not in candidate_types or action in banned:
            errors.append(f"item {i}: action {action!r} is not an allowed candidate")
        elif e.get("direction") not in ("supports", "opposes"):
            errors.append(f"item {i}: bad direction {e.get('direction')!r}")
        elif e.get("strength") not in STRENGTH_WEIGHT:
            errors.append(f"item {i}: bad strength {e.get('strength')!r}")
        elif (eid, action) in seen:
            errors.append(f"item {i}: duplicate label for ({eid}, {action})")
        else:
            seen.add((eid, action))
            valid.append(e)
    return valid, errors


def search_episodes(
    episodes: list[dict[str, Any]],
    snapshot: dict[str, Any],
    top_k: int = 5,
    use_semantic: bool = True,
) -> list[tuple[dict[str, Any], float]]:
    """
    Hybrid RAG Retrieval (R1–R4):
      R1: sim_struct = 0.4*subtype + 0.3*caller + 0.2*activity + 0.1*stress
      R2: cos(a, b)  = max(0, a · b) via MiniLM (or Hash fallback)
      R3: sim_final  = (1 - 0.5) * sim_struct + 0.5 * cos(a, b)
      R4: keep sim_final >= 0.30, top K = 5
    """
    snap_sub = str(snapshot.get("subtype", "")).strip().lower()
    snap_caller = str(snapshot.get("caller_id") or "").strip().lower()
    snap_act = str(snapshot.get("activity", "")).strip().lower()
    snap_stress = str(snapshot.get("stress", "")).strip().lower()

    # Optional Hybrid Semantic similarity (R2)
    sem_scores: dict[str, float] = {}
    if use_semantic and episodes:
        embedder, _ = get_embedder()
        missing_eps = []
        missing_texts = []
        for ep in episodes:
            eid = str(ep.get("_id") or ep.get("episode_id") or "")
            if eid not in _EP_VEC_CACHE:
                missing_eps.append(eid)
                missing_texts.append(_episode_text(ep))
        if missing_texts:
            vecs = embedder.embed(missing_texts)
            for eid, vec in zip(missing_eps, vecs):
                _EP_VEC_CACHE[eid] = vec
        q_vec = embedder.embed([_snapshot_query_text(snapshot)])[0]
        for ep in episodes:
            eid = str(ep.get("_id") or ep.get("episode_id") or "")
            if eid in _EP_VEC_CACHE:
                sem_scores[eid] = max(0.0, _cosine(q_vec, _EP_VEC_CACHE[eid]))

    scored: list[tuple[dict[str, Any], float]] = []
    for ep in episodes:
        ep_sub, ep_act, ep_stress, _ = ep_context(ep)
        ep_sub = ep_sub.strip().lower()
        ep_act = ep_act.strip().lower()
        ep_stress = ep_stress.strip().lower()
        ep_entities = [str(e).strip().lower() for e in ep.get("entities_involved", [])]

        act_match = 1.0 if (
            snap_act and snap_act != "unknown" and (
                snap_act in ep_act
                or (snap_act == "in_meeting" and "meeting" in ep_act)
                or (snap_act == "deep_work" and ep_act in {"studying", "coding_session", "deep_work"})
            )
        ) else 0.0

        sim_structured = (
            0.4 * (1.0 if ep_sub and ep_sub == snap_sub else 0.0)
            + 0.3 * (1.0 if snap_caller and snap_caller in ep_entities else 0.0)
            + 0.2 * act_match
            + 0.1 * (1.0 if ep_stress and snap_stress != "unknown" and ep_stress == snap_stress else 0.0)
        )
        eid = str(ep.get("_id") or ep.get("episode_id") or "")
        if use_semantic and eid in sem_scores:
            sim_final = (1.0 - SEMANTIC_WEIGHT) * sim_structured + SEMANTIC_WEIGHT * sem_scores[eid]
        else:
            sim_final = sim_structured

        if sim_final >= 0.30:
            scored.append((ep, round(sim_final, 4)))

    scored.sort(key=lambda x: (x[1], str(x[0].get("timestamp", ""))), reverse=True)
    return scored[:top_k]


