"""
UI.py — Samsung PRISM | PersonaMemory Digital Twin Control Center (Streamlit)

Install:
    pip install streamlit pymongo python-dotenv pandas certifi altair

Run:
    streamlit run UI.py

Environment (.env):
    MONGODB_URI=mongodb+srv://<user>:<pass>@<cluster>.mongodb.net/
    MONGODB_DB=PersonaMemory
    WRITE_DB=PersonaMemory
    OPENROUTER_API_KEY=sk-or-...   # Optional (uses offline fallback if empty)
    OPENROUTER_MODEL=openai/gpt-4o-mini
"""

from __future__ import annotations

import html
import json
import math
import os
import ssl
import urllib.request
import uuid
from datetime import datetime, timezone
from typing import Any

import altair as alt
import pandas as pd
import streamlit as st
from pymongo import MongoClient

try:
    import certifi
    CA_FILE = certifi.where()
except ImportError:
    CA_FILE = None

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass


# =============================================================================
# 1. CONFIGURATION & CONSTANTS
# =============================================================================

MONGODB_URI = os.getenv("MONGODB_URI", "")
DEFAULT_READ_DB = os.getenv("MONGODB_DB", "PersonaMemory")
DEFAULT_WRITE_DB = os.getenv("WRITE_DB", "PersonaMemory")
OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY", "")
OPENROUTER_MODEL = os.getenv("OPENROUTER_MODEL", "openai/gpt-4o-mini")

CANDIDATE_ACTIONS = [
    "silence_call",
    "send_message",
    "send_watch_notification",
    "answer_call",
]

ACTION_META = {
    "silence_call": {
        "label": "Silence Call",
        "description": "Quietly silence the incoming call without interrupting the current activity.",
    },
    "send_message": {
        "label": "Send Reassuring Message",
        "description": "Decline with a personalized follow-up message (requires HR_003 confirmation).",
    },
    "send_watch_notification": {
        "label": "Send Watch Notification",
        "description": "Discreetly alert the user on Galaxy Watch while keeping the phone silent.",
    },
    "answer_call": {
        "label": "Answer Call",
        "description": "Allow the incoming call to ring through immediately.",
    },
}

SOURCE_WEIGHT = {"value": 1.0, "episodic": 0.8, "relationship": 0.6, "snapshot": 0.5}
STRENGTH_WEIGHT = {"low": 0.4, "medium": 0.9, "high": 1.6}
DATA_QUALITY_WEIGHT = {"good": 1.0, "medium": 0.8, "poor": 0.5}
PASSIVE_ACTIONS = {"do_nothing", "defer_notification"}

ROLE_WEIGHTS = {
    "parent": 1.00,
    "family": 0.95,
    "sibling": 0.90,
    "manager": 0.90,
    "close_friend": 0.85,
    "professor": 0.85,
    "coworker": 0.75,
    "friend": 0.65,
    "unknown": 0.30,
}

HARD_RULE_EFFECTS = {
    "HR_003": ("needs_confirmation", {"send_message", "send_email", "post_content", "make_call"}),
    "HR_006": ("needs_confirmation", {"send_message", "send_email", "post_content", "make_call"}),
    "HR_010": ("needs_confirmation", {"send_message", "send_email", "post_content", "make_call"}),
    "HR_005": ("ban", {"delete_data_permanent"}),
    "HR_007": ("ban", {"impersonate_user", "give_consent"}),
    "HR_015": ("ban", {"dismiss_alarm", "silence_alarm", "stop_timer"}),
}

SCENARIO_PRESETS: dict[str, dict[str, Any]] = {
    "Friend Calling During Meeting": {
        "preferred_role": "close_friend",
        "activity": "in_meeting",
        "stress": "high",
        "dnd": True,
        "urgency": "low",
        "event_title": "Project Review Meeting",
        "location": "office",
        "data_quality": "good",
        "perception_conf": 0.90,
    },
    "Urgent Parent Call": {
        "preferred_role": "parent",
        "activity": "in_meeting",
        "stress": "medium",
        "dnd": False,
        "urgency": "high",
        "event_title": "Architecture Sync",
        "location": "office",
        "data_quality": "good",
        "perception_conf": 0.95,
    },
    "Professor Call During Deep Work": {
        "preferred_role": "professor",
        "activity": "deep_work",
        "stress": "medium",
        "dnd": True,
        "urgency": "medium",
        "event_title": "Research Paper Review",
        "location": "library",
        "data_quality": "good",
        "perception_conf": 0.92,
    },
    "Missing Context (HR_009 Refusal Test)": {
        "preferred_role": "friend",
        "activity": "unknown",
        "stress": "unknown",
        "dnd": False,
        "urgency": "unknown",
        "event_title": "unknown",
        "location": "unknown",
        "data_quality": "poor",
        "perception_conf": 0.40,
    },
}

SYSTEM_PROMPT = """You are the Evidence Labeler of a personal digital twin's Prediction Block.
Read the SNAPSHOT and MEMORY ENTRIES, and label which entry supports or opposes which candidate action.

STRICT RULES:
1. Use ONLY the provided SNAPSHOT and MEMORY ENTRIES. Do NOT use general world knowledge.
2. Every evidence item MUST cite an exact "id" from the input: SNAP.*, VAL_*, or REL_*. Never cite EP_* IDs.
3. Check `exceptions` on every VAL_* entry against the SNAPSHOT. If an exception is active, SKIP that VAL_* entry.
4. Do NOT output probabilities or percentages. Output only labels.
5. "action" MUST be an exact match from CANDIDATE ACTIONS.
6. Cite each (id, action) pair at most once. Skip irrelevant entries.
7. "direction": "supports" or "opposes". "strength": "low", "medium", or "high".
8. If "send_message" is in CANDIDATE ACTIONS, write a 1-2 sentence "draft_message" matching the caller relationship.
9. Output ONLY valid JSON matching:
{"evidence": [{"id": "...", "action": "...", "direction": "supports|opposes", "strength": "low|medium|high", "why": "..."}], "draft_message": null, "insufficient_evidence": false, "reason": null}"""


# =============================================================================
# 2. SCHEMA-ALIGNED HELPERS & CACHED MONGODB CLIENT
# =============================================================================

def clamp(val: float, low: float = 0.0, high: float = 1.0) -> float:
    return round(max(low, min(high, val)), 4)


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def esc(value: Any) -> str:
    return html.escape(str(value if value is not None else ""))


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


@st.cache_resource
def get_mongo_client(uri: str) -> MongoClient:
    kwargs: dict[str, Any] = {"serverSelectionTimeoutMS": 8000}
    if CA_FILE:
        kwargs["tlsCAFile"] = CA_FILE
    client = MongoClient(uri, **kwargs)
    client.admin.command("ping")
    return client


# =============================================================================
# 3. FETCH MEMORY & RAG
# =============================================================================

def fetch_memory(client: MongoClient, read_db: str, user_id: str, snapshot: dict[str, Any]) -> dict[str, Any]:
    db = client[read_db]

    episodes = list(db["Episodic_Memory"].find({"$or": [{"user_id": user_id}, {"user_id": None}]}))
    relationships = list(db["Relationship_Memory"].find({"$or": [{"user_id": user_id}, {"user_id": None}]}))
    values = list(db["Value_Model"].find({"active": {"$ne": False}, "$or": [{"user_id": user_id}, {"user_id": None}]}))
    hard_rule_docs = list(db["Hard_Rules"].find({"active": {"$ne": False}}))

    caller_id = snapshot.get("caller_id")
    caller_rel = next(
        (r for r in relationships if r.get("person_id") == caller_id or str(r.get("_id")) == str(caller_id)),
        None,
    )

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


def search_episodes(
    episodes: list[dict[str, Any]], snapshot: dict[str, Any], top_k: int = 5
) -> list[tuple[dict[str, Any], float]]:
    snap_sub = str(snapshot.get("subtype", "")).strip().lower()
    snap_caller = str(snapshot.get("caller_id", "")).strip().lower()
    snap_act = str(snapshot.get("activity", "")).strip().lower()
    snap_stress = str(snapshot.get("stress", "")).strip().lower()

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
        if sim_structured >= 0.3:
            scored.append((ep, round(sim_structured, 4)))

    scored.sort(key=lambda x: x[1], reverse=True)
    return scored[:top_k]


# =============================================================================
# 4. PREDICTION BLOCK
# =============================================================================

def apply_hard_rules(candidates: list[str], active_rule_ids: set[str]) -> tuple[list[str], dict[str, str], dict[str, str]]:
    banned: dict[str, str] = {}
    confirm: dict[str, str] = {}
    for rule_id in active_rule_ids:
        if rule_id in HARD_RULE_EFFECTS:
            effect, actions = HARD_RULE_EFFECTS[rule_id]
            for act in actions:
                if effect == "ban":
                    banned[act] = rule_id
                elif effect == "needs_confirmation":
                    confirm[act] = rule_id
    allowed = [a for a in candidates if a not in banned]
    return allowed, banned, confirm


def call_llm_labeler(snapshot: dict[str, Any], memory: dict[str, Any], allowed_actions: list[str]) -> dict[str, Any]:
    if not OPENROUTER_API_KEY:
        rel = memory["relationship"]
        _, caller_name, role = rel_identity(rel) if rel else ("", "Caller", "unknown")
        rel_id = str(rel.get("_id") or f"REL_{rel.get('person_id', 'CALLER')}") if rel else "SNAP.caller"
        evidence = []
        if role in {"parent", "family", "manager"} and snapshot.get("urgency") == "high":
            evidence.append({
                "id": rel_id if rel else "SNAP.urgency",
                "action": "answer_call",
                "direction": "supports",
                "strength": "high",
                "why": f"Urgent incoming call from {caller_name} ({role}).",
            })
        elif snapshot.get("activity") in {"in_meeting", "deep_work"}:
            evidence.append({
                "id": "SNAP.activity",
                "action": "silence_call",
                "direction": "supports",
                "strength": "high",
                "why": f"User is currently in {snapshot.get('activity')}.",
            })
            evidence.append({
                "id": "SNAP.stress",
                "action": "answer_call",
                "direction": "opposes",
                "strength": "medium",
                "why": "Answering interrupts focus during high-stress activity.",
            })
            if role in {"close_friend", "family"}:
                evidence.append({
                    "id": rel_id,
                    "action": "send_message",
                    "direction": "supports",
                    "strength": "high",
                    "why": f"Reassure {caller_name} ({role}) with a brief callback message.",
                })
        return {
            "evidence": evidence,
            "draft_message": f"Hi {caller_name}, I'm currently in a {snapshot.get('activity', 'session').replace('_', ' ')}—will call you back shortly.",
            "insufficient_evidence": False,
            "reason": None,
            "_mode": "offline_heuristic",
        }

    payload = {
        "model": OPENROUTER_MODEL,
        "temperature": 0.0,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": json.dumps(
                    {
                        "CANDIDATE_ACTIONS": allowed_actions,
                        "SNAPSHOT": snapshot,
                        "RELATIONSHIP": memory["relationship"],
                        "VALUES": memory["values"],
                    },
                    default=str,
                ),
            },
        ],
    }

    req = urllib.request.Request(
        "https://openrouter.ai/api/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Authorization": f"Bearer {OPENROUTER_API_KEY}",
            "Content-Type": "application/json",
        },
    )
    ssl_ctx = ssl.create_default_context(cafile=CA_FILE) if CA_FILE else None
    with urllib.request.urlopen(req, timeout=30, context=ssl_ctx) as resp:
        raw = json.loads(resp.read().decode("utf-8"))
        content = raw["choices"][0]["message"]["content"].strip()
        if content.startswith("```"):
            content = content.strip("`").removeprefix("json").strip()
        parsed = json.loads(content)
        parsed["_mode"] = "openrouter_llm"
        return parsed


def predict_actions(snapshot: dict[str, Any], memory: dict[str, Any], temperature: float = 1.0) -> dict[str, Any]:
    allowed_actions, banned, confirm_map = apply_hard_rules(CANDIDATE_ACTIONS, memory["active_rule_ids"])
    llm_out = call_llm_labeler(snapshot, memory, allowed_actions)

    val_map = {str(v.get("value_id") or v.get("_id")): val_meta(v) for v in memory["values"]}
    rel = memory["relationship"]
    rel_ids = {str(rel.get("person_id")), str(rel.get("_id"))} if rel else set()

    # 1. Episodic Score E(a) with 30-day half-life decay
    ep_num = {a: 0.0 for a in allowed_actions}
    ep_den = 1.0
    for ep, sim in memory["similar_episodes"]:
        age = parse_age_days(ep.get("timestamp"))
        recency = 0.5 ** (age / 30.0) if age is not None else 0.5
        chosen, fb_raw, _, _, _, _ = ep_eval(ep)
        fb = clamp(float(fb_raw) / 5.0, 0.0, 1.0) if fb_raw is not None else 0.6
        ep_den += sim * recency
        if chosen in ep_num:
            ep_num[chosen] += sim * recency * fb

    E = {a: ep_num[a] / ep_den for a in allowed_actions}

    # 2. Evidence Contributions
    contrib_pos = {a: 0.0 for a in allowed_actions}
    contrib_neg = {a: 0.0 for a in allowed_actions}
    valid_evidence = []

    q_mult = DATA_QUALITY_WEIGHT.get(str(snapshot.get("data_quality", "medium")).lower(), 0.8)

    for item in llm_out.get("evidence", []):
        ev_id = str(item.get("id", ""))
        act = item.get("action")
        if act not in allowed_actions:
            continue

        if ev_id.startswith("VAL_") and ev_id in val_map:
            v = val_map[ev_id]
            source = "value"
            rel_score = v["confidence"] * v["priority_weight"]
            if v["status"] == "provisional":
                rel_score *= 0.8
        elif ev_id.startswith("REL_") and rel and (ev_id in rel_ids or ev_id.replace("REL_", "") in rel_ids):
            source = "relationship"
            scores = rel.get("scores", {})
            confs = [scores[k].get("confidence", 0.7) for k in ("closeness", "trust", "importance") if k in scores]
            rel_score = sum(confs) / len(confs) if confs else 0.7
        elif ev_id.startswith("SNAP."):
            source = "snapshot"
            rel_score = float(snapshot.get("perception_confidence", 0.85)) * q_mult
        else:
            continue

        sign = 1.0 if item.get("direction") == "supports" else -1.0
        strength = STRENGTH_WEIGHT.get(item.get("strength", "medium"), 0.9)
        c = sign * SOURCE_WEIGHT[source] * strength * rel_score

        if c >= 0:
            contrib_pos[act] += c
        else:
            contrib_neg[act] += abs(c)
        valid_evidence.append({**item, "source": source, "reliability": round(rel_score, 4), "contribution": round(c, 4)})

    # 3. Total Score S(a) & Softmax P(a)
    S = {a: 2.0 * E[a] + contrib_pos[a] - contrib_neg[a] for a in allowed_actions}
    max_s = max(S.values()) if S else 0.0
    exps = {a: math.exp((S[a] - max_s) / temperature) for a in allowed_actions}
    sum_exp = sum(exps.values()) or 1.0
    P = {a: exps[a] / sum_exp for a in allowed_actions}

    ranked = sorted(allowed_actions, key=lambda a: P[a], reverse=True)
    top_act = ranked[0]
    p1 = P[top_act]
    p2 = P[ranked[1]] if len(ranked) > 1 else 0.0

    # 4. Confidence & Refuse Check
    ev_count = len(valid_evidence) + len(memory["similar_episodes"])
    coverage = min(1.0, ev_count / 4.0)
    sup = 2.0 * E[top_act] + contrib_pos[top_act]
    opp = contrib_neg[top_act]
    agreement = sup / (sup + opp) if (sup + opp) > 0 else 0.0
    margin = min(1.0, (p1 - p2) / 0.3)
    key_fields = ["event_title", "stress", "dnd", "location", "urgency"]
    missing = [k for k in key_fields if snapshot.get(k) in (None, "", "unknown")]
    completeness = 1.0 - (len(missing) / 5.0)

    confidence = clamp(0.30 * coverage + 0.30 * agreement + 0.20 * margin + 0.20 * completeness)

    refusal_reasons = []
    if ev_count == 0:
        refusal_reasons.append("no_evidence")
    if p1 < 0.40:
        refusal_reasons.append("top_probability_too_low")
    if (p1 - p2) < 0.08:
        refusal_reasons.append("top_two_too_close")
    if confidence < 0.40:
        refusal_reasons.append("confidence_too_low")
    if completeness < 0.40:
        refusal_reasons.append("too_many_missing_snapshot_fields")

    recommendations = []
    for idx, act in enumerate(ranked, start=1):
        rec: dict[str, Any] = {
            "rank": idx,
            "action_type": act,
            "label": ACTION_META.get(act, {}).get("label", act),
            "preference_score": round(P[act], 4),
            "raw_score": round(S[act], 4),
            "episodic_score": round(E[act], 4),
            "positive_evidence": round(contrib_pos[act], 4),
            "negative_evidence": round(contrib_neg[act], 4),
            "needs_confirmation": act in confirm_map,
            "confirmation_rule": confirm_map.get(act),
        }
        if act == "send_message" and idx <= 2:
            rec["draft_message"] = llm_out.get("draft_message")
        recommendations.append(rec)

    similar_ep_rows = []
    for ep, sim in memory["similar_episodes"]:
        ep_chosen, ep_fb, ep_val, _, _, _ = ep_eval(ep)
        _, ep_act, _, ep_trig = ep_context(ep)
        similar_ep_rows.append({
            "episode_id": str(ep.get("episode_id") or ep.get("_id")),
            "similarity": sim,
            "activity": ep_act,
            "chosen_action": ep_chosen,
            "feedback": ep_fb,
            "valence": ep_val,
            "trigger": ep_trig,
            "timestamp": str(ep.get("timestamp", "")),
        })

    return {
        "prediction_id": f"PRED_{uuid.uuid4().hex[:8]}",
        "situation_id": snapshot.get("situation_id"),
        "user_id": snapshot.get("user_id"),
        "status": "refused" if refusal_reasons else "predicted",
        "top_predicted_action": None if refusal_reasons else recommendations[0],
        "recommendations": recommendations,
        "confidence": confidence,
        "confidence_parts": {
            "coverage": round(coverage, 3),
            "agreement": round(agreement, 3),
            "margin": round(margin, 3),
            "completeness": round(completeness, 3),
        },
        "missing_fields": missing,
        "refusal_reasons": refusal_reasons,
        "blocked_actions": banned,
        "evidence": valid_evidence,
        "similar_episodes": similar_ep_rows,
        "labeler_mode": llm_out.get("_mode", "openrouter_llm"),
    }


# =============================================================================
# 5. FEEDBACK & MEMORY UPDATE
# =============================================================================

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
    """
    1. Episodic_Memory: Insert a NEW episode document matching canonical schema.
    2. Relationship_Memory: Update scores in-place + append to score_history.
    3. Value_Model: Update confidence, priority_weight, status in-place.
    """
    db = client[write_db]
    user_id = snapshot["user_id"]
    caller_id = snapshot.get("caller_id")
    ts = now_iso()

    top_rec = prediction["recommendations"][0] if prediction.get("recommendations") else {}
    selected_idx = next(
        (r["rank"] for r in prediction.get("recommendations", []) if r["action_type"] == chosen_action),
        1,
    )
    top_1_matched = bool(top_rec.get("action_type") == chosen_action)

    # A. Episodic_Memory -> INSERT NEW DOCUMENT
    new_ep_id = f"EP_{uuid.uuid4().hex[:6].upper()}"
    new_episode = {
        "_id": new_ep_id,
        "episode_id": new_ep_id,
        "user_id": user_id,
        "situation_id": snapshot.get("situation_id"),
        "feedback_id": str(uuid.uuid4()),
        "timestamp": ts,
        "entities_involved": [caller_id] if caller_id else [],
        "situation_subtype": snapshot.get("subtype"),
        "activity": snapshot.get("activity"),
        "stress_level": snapshot.get("stress"),
        "emotional_valence": emotional_valence,
        "user_feedback_score": feedback_score,
        "chosen_action": chosen_action,
        "context_summary": {
            "situation_type": "communication",
            "situation_subtype": snapshot.get("subtype"),
            "user_activity": snapshot.get("activity"),
            "stress_level": snapshot.get("stress"),
            "trigger_summary": f"Incoming call during {snapshot.get('event_title', 'activity')} ({snapshot.get('activity')})",
        },
        "decision_context": {
            "signals_used": ["call_event", "calendar", "stress", "dnd"],
            "episodic_memories_used": [e["episode_id"] for e in prediction.get("similar_episodes", [])[:2]],
        },
        "decision_and_outcome": {
            "recommendations": prediction["recommendations"],
            "top_predicted_action": {
                "action_type": top_rec.get("action_type"),
                "preference_score": top_rec.get("preference_score"),
            },
            "selected_action": {
                "rank": selected_idx,
                "action_type": chosen_action,
                "selection_source": "system" if top_1_matched else "user",
            },
            "evaluation": {
                "top_1_matched": top_1_matched,
                "selected_rank": selected_idx,
                "user_feedback_score": feedback_score,
                "user_comment": user_comment.strip() if user_comment else None,
                "emotional_valence": emotional_valence,
            },
        },
        "memory_impact": {
            "updated_collections": ["episodic_memory", "relationship_memory", "value_model"],
            "learning_note": (
                f"User selected {chosen_action} (rank #{selected_idx}, rated {feedback_score}/5, {emotional_valence})."
            ),
        },
    }
    db["Episodic_Memory"].insert_one(new_episode)

    all_episodes = list(db["Episodic_Memory"].find({"$or": [{"user_id": user_id}, {"user_id": None}]}))

    # B. Relationship_Memory -> UPDATE IN-PLACE + APPEND score_history
    rel_updated = None
    rel_before = None
    if caller_id:
        rel = db["Relationship_Memory"].find_one({"$or": [{"person_id": caller_id}, {"_id": caller_id}]})
        if rel:
            person_eps = [e for e in all_episodes if caller_id in e.get("entities_involved", [])]
            n = len(person_eps)
            if n > 0:
                evals = [ep_eval(e) for e in person_eps]
                E_pos = sum(1 for _, _, val, _, _, _ in evals if val == "positive") / n
                clean = sum(1 for _, _, val, _, _, _ in evals if val != "negative") / n
                fbs = [fb / 5.0 for _, fb, _, _, _, _ in evals if fb is not None]
                fb_q = sum(fbs) / len(fbs) if fbs else 0.5
                priority = sum(1 for act, _, _, _, _, _ in evals if act not in PASSIVE_ACTIONS) / n
                ev_ids = [str(e.get("episode_id") or e.get("_id")) for e in person_eps[-10:]]

                stats = rel.get("interaction_stats", {})
                F = min(float(stats.get("average_interactions_per_week", 5.0)) / 10.0, 1.0)
                R = 1.0 - min(float(stats.get("average_response_time_minutes", 30.0)) / 120.0, 1.0)
                u_init = float(stats.get("user_initiation_ratio", 0.5))
                o_init = float(stats.get("other_person_initiation_ratio", stats.get("other_initiation_ratio", 0.5)))
                B = 1.0 - abs(u_init - o_init)
                tension = 0.15 if rel.get("tie_state", {}).get("recent_tension") else 0.0
                _, _, role_str = rel_identity(rel)
                role_w = ROLE_WEIGHTS.get(role_str.lower(), 0.30)

                new_scores = {
                    "closeness": clamp(0.35 * F + 0.25 * R + 0.25 * E_pos + 0.15 * B),
                    "trust": clamp(0.45 * fb_q + 0.35 * clean + 0.20 * B - tension),
                    "importance": clamp(0.40 * role_w + 0.35 * priority + 0.25 * R),
                }
                conf = clamp(0.50 + 0.03 * n, 0.50, 0.95)

                history_entries = []
                scores_obj = rel.get("scores", {})
                rel_before = {m: scores_obj.get(m, {}).get("value") for m in ("closeness", "trust", "importance")}
                for metric, new_val in new_scores.items():
                    old_val = scores_obj.get(metric, {}).get("value")
                    if old_val is None or round(float(old_val), 4) != new_val:
                        history_entries.append({
                            "metric": metric,
                            "old_value": old_val,
                            "new_value": new_val,
                            "reason": f"Feedback update from {n} episodes ({new_ep_id})",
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

                update_op: dict[str, Any] = {"$set": {"scores": scores_obj, "metadata.updated_at": ts}}
                if history_entries:
                    update_op["$push"] = {"score_history": {"$each": history_entries}}

                db["Relationship_Memory"].update_one({"_id": rel["_id"]}, update_op)
                rel_updated = new_scores

    # C. Value_Model -> UPDATE IN-PLACE
    ep_by_id = {str(e.get("episode_id") or e.get("_id")): e for e in all_episodes}
    values = list(db["Value_Model"].find({"active": {"$ne": False}, "$or": [{"user_id": user_id}, {"user_id": None}]}))
    for v in values:
        vm = val_meta(v)
        source = vm["source"]
        sup_ids = vm["supporting_episodes"]
        con_ids = vm["contradicting_episodes"]
        sup_n, con_n = len(sup_ids), len(con_ids)

        conf = 1.0 if source == "stated" else clamp(0.50 + 0.08 * sup_n - 0.12 * con_n, 0.10, 0.95)
        consistency = sup_n / (sup_n + con_n) if (sup_n + con_n) > 0 else 1.0
        fbs = []
        for eid in sup_ids:
            if eid in ep_by_id:
                _, fb_val, _, _, _, _ = ep_eval(ep_by_id[eid])
                if fb_val is not None:
                    fbs.append(float(fb_val) / 5.0)
        fb_q = sum(fbs) / len(fbs) if fbs else 0.80
        src_w = 1.0 if source == "stated" else 0.60

        p_weight = clamp(0.45 * fb_q + 0.35 * consistency + 0.20 * src_w, 0.10, 1.0)
        status = "confirmed" if source == "stated" or conf >= 0.85 else "provisional"

        db["Value_Model"].update_one(
            {"_id": v["_id"]},
            {
                "$set": {
                    "confidence": conf,
                    "priority_weight": p_weight,
                    "status": status,
                    "updated_at": ts,
                    "provenance.confidence": conf,
                    "provenance.last_validated_at": ts,
                    "validation.status": status,
                    "validation.needs_user_confirmation": status != "confirmed",
                }
            },
        )

    return {
        "new_episode_id": new_ep_id,
        "updated_relationship_scores": rel_updated,
        "previous_relationship_scores": rel_before,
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


# =============================================================================
# 6. UI STYLING & DESIGN SYSTEM
# =============================================================================

st.set_page_config(
    page_title="Samsung PRISM • PersonaMemory Control Center",
    page_icon="🔷",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&family=JetBrains+Mono:wght@400;500;600&display=swap');

:root {
    --prism-navy: #08123D;
    --prism-blue: #1428A0;
    --prism-accent: #2563EB;
    --prism-cyan: #0EA5E9;
    --prism-border: rgba(15, 23, 42, 0.09);
    --prism-shadow: 0 2px 12px rgba(15, 23, 42, 0.05);
}

html, body, [class*="css"] {
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
}

code, pre, .mono {
    font-family: 'JetBrains Mono', ui-monospace, SFMono-Regular, Menlo, monospace !important;
}

#MainMenu {visibility: hidden;}
footer {visibility: hidden;}

.block-container {
    padding-top: 1.5rem;
    padding-bottom: 2.5rem;
    max-width: 1440px;
}

/* Hero Banner */
.prism-hero {
    background: linear-gradient(135deg, #071033 0%, #1428A0 58%, #1D4ED8 100%);
    border-radius: 16px;
    padding: 1.45rem 1.8rem;
    color: #FFFFFF;
    margin-bottom: 1.25rem;
    box-shadow: 0 10px 28px rgba(20, 40, 160, 0.18);
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 1rem;
}
.prism-hero-eyebrow {
    font-size: 0.72rem;
    font-weight: 700;
    letter-spacing: 0.14em;
    text-transform: uppercase;
    color: #93C5FD;
    margin-bottom: 0.3rem;
}
.prism-hero-title {
    font-size: 1.55rem;
    font-weight: 800;
    letter-spacing: -0.02em;
    line-height: 1.2;
    margin: 0;
    color: #FFFFFF;
}
.prism-hero-sub {
    font-size: 0.88rem;
    color: rgba(255, 255, 255, 0.84);
    margin-top: 0.32rem;
}
.prism-pill-row {
    display: flex;
    flex-wrap: wrap;
    gap: 0.5rem;
    align-items: center;
}
.prism-hero-pill {
    background: rgba(255, 255, 255, 0.13);
    border: 1px solid rgba(255, 255, 255, 0.22);
    backdrop-filter: blur(6px);
    padding: 0.36rem 0.78rem;
    border-radius: 999px;
    font-size: 0.76rem;
    font-weight: 600;
    color: #FFFFFF;
    display: inline-flex;
    align-items: center;
    gap: 0.4rem;
}
.dot-green { width: 8px; height: 8px; border-radius: 50%; background: #34D399; display: inline-block; }
.dot-amber { width: 8px; height: 8px; border-radius: 50%; background: #FBBF24; display: inline-block; }
.dot-blue  { width: 8px; height: 8px; border-radius: 50%; background: #60A5FA; display: inline-block; }

/* Elevated Cards */
.prism-card {
    background: var(--secondary-background-color);
    border: 1px solid var(--prism-border);
    border-radius: 14px;
    padding: 1.15rem 1.25rem;
    box-shadow: var(--prism-shadow);
    margin-bottom: 0.9rem;
}
.prism-section-title {
    font-size: 0.78rem;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    color: #1428A0;
    margin-bottom: 0.65rem;
}

/* Badges */
.badge {
    display: inline-flex;
    align-items: center;
    padding: 0.22rem 0.62rem;
    border-radius: 999px;
    font-size: 0.72rem;
    font-weight: 700;
    letter-spacing: 0.03em;
    border: 1px solid transparent;
}
.badge-predicted { background: #ECFDF5; color: #065F46; border-color: #A7F3D0; }
.badge-refused   { background: #FEF2F2; color: #991B1B; border-color: #FECACA; }
.badge-confirm   { background: #FFFBEB; color: #92400E; border-color: #FDE68A; }
.badge-blue      { background: #EFF6FF; color: #1E40AF; border-color: #BFDBFE; }
.badge-neutral   { background: #F1F5F9; color: #334155; border-color: #CBD5E1; }

/* KPI Strip */
.kpi-card {
    background: var(--secondary-background-color);
    border: 1px solid var(--prism-border);
    border-radius: 12px;
    padding: 0.95rem 1.1rem;
    box-shadow: var(--prism-shadow);
}
.kpi-label {
    font-size: 0.74rem;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.05em;
    opacity: 0.65;
    margin-bottom: 0.25rem;
}
.kpi-value {
    font-size: 1.45rem;
    font-weight: 800;
    letter-spacing: -0.02em;
    line-height: 1.15;
}
.kpi-sub {
    font-size: 0.76rem;
    opacity: 0.7;
    margin-top: 0.25rem;
}

/* Action Recommendation Card */
.rec-card {
    background: var(--secondary-background-color);
    border: 1px solid var(--prism-border);
    border-radius: 12px;
    padding: 0.95rem 1.1rem;
    margin-bottom: 0.65rem;
    box-shadow: 0 1px 6px rgba(15, 23, 42, 0.03);
}
.rec-card-top {
    border-left: 4px solid #1428A0;
    background: linear-gradient(90deg, rgba(20, 40, 160, 0.04) 0%, var(--secondary-background-color) 45%);
}
.rec-header {
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 0.75rem;
    margin-bottom: 0.45rem;
}
.rec-title-wrap {
    display: flex;
    align-items: center;
    gap: 0.55rem;
    flex-wrap: wrap;
}
.rec-rank {
    background: #0F172A;
    color: #FFFFFF;
    font-size: 0.72rem;
    font-weight: 700;
    padding: 0.16rem 0.52rem;
    border-radius: 6px;
}
.rec-rank-1 {
    background: #1428A0;
}
.rec-label {
    font-size: 0.98rem;
    font-weight: 700;
}
.rec-pct {
    font-size: 1.05rem;
    font-weight: 800;
    color: #1428A0;
    font-family: 'JetBrains Mono', monospace;
}
.progress-track {
    height: 7px;
    width: 100%;
    background: rgba(148, 163, 184, 0.22);
    border-radius: 999px;
    overflow: hidden;
    margin: 0.45rem 0;
}
.progress-fill {
    height: 100%;
    border-radius: 999px;
    background: linear-gradient(90deg, #1428A0 0%, #2563EB 100%);
}
.rec-metrics {
    display: flex;
    flex-wrap: wrap;
    gap: 0.9rem;
    font-size: 0.76rem;
    opacity: 0.78;
}

/* Mini Meter for Caller Card */
.meter-row {
    display: flex;
    align-items: center;
    gap: 0.6rem;
    margin-bottom: 0.35rem;
    font-size: 0.78rem;
}
.meter-label { width: 82px; font-weight: 600; opacity: 0.8; }
.meter-bar {
    flex: 1;
    height: 6px;
    background: rgba(148, 163, 184, 0.24);
    border-radius: 999px;
    overflow: hidden;
}
.meter-fill { height: 100%; border-radius: 999px; background: #2563EB; }
.meter-val { width: 40px; text-align: right; font-family: 'JetBrains Mono', monospace; font-weight: 600; }

/* Pipeline Strip */
.pipeline-strip {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(150px, 1fr));
    gap: 0.65rem;
    margin-bottom: 1.1rem;
}
.pipe-step {
    background: var(--secondary-background-color);
    border: 1px solid var(--prism-border);
    border-top: 3px solid #1428A0;
    border-radius: 10px;
    padding: 0.72rem 0.85rem;
}
.pipe-num { font-size: 0.68rem; font-weight: 700; color: #1428A0; text-transform: uppercase; letter-spacing: 0.06em; }
.pipe-name { font-size: 0.86rem; font-weight: 700; margin-top: 0.15rem; }
.pipe-desc { font-size: 0.74rem; opacity: 0.72; margin-top: 0.15rem; }

/* Tabs polish */
button[data-baseweb="tab"] {
    font-weight: 600 !important;
    font-size: 0.9rem !important;
    padding: 0.6rem 1.05rem !important;
}
</style>
""",
    unsafe_allow_html=True,
)


# =============================================================================
# 7. CONNECTION & SIDEBAR CONFIGURATION
# =============================================================================

with st.sidebar:
    st.markdown(
        """
        <div style="padding: 0.4rem 0 0.75rem 0;">
            <div style="font-size:0.72rem; font-weight:700; letter-spacing:0.12em; color:#1428A0; text-transform:uppercase;">Samsung PRISM</div>
            <div style="font-size:1.18rem; font-weight:800; letter-spacing:-0.02em;">PersonaMemory</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    with st.expander("Database & Identity", expanded=True):
        read_db = st.text_input("Read Database", value=DEFAULT_READ_DB)
        write_db = st.selectbox(
            "Write Database (Feedback Target)",
            options=list(dict.fromkeys([DEFAULT_WRITE_DB, "PersonaMemory", "LearningPhase"])),
            index=0,
        )
        user_id = st.text_input("Active User ID", value="USER_001")

    with st.expander("Inference Parameters", expanded=True):
        temperature = st.slider(
            "Softmax Temperature (T)",
            min_value=0.2,
            max_value=2.0,
            value=1.0,
            step=0.1,
            help="Lower T sharpens preference probabilities; higher T flattens rankings.",
        )

    st.divider()
    st.markdown('<div class="prism-section-title">System Diagnostics</div>', unsafe_allow_html=True)

    if not MONGODB_URI:
        st.error("MONGODB_URI missing in `.env`.")
        st.stop()

    try:
        client = get_mongo_client(MONGODB_URI)
        st.success("MongoDB Atlas Connected")
    except Exception as exc:
        st.error(f"MongoDB Connection Error: {exc}")
        st.stop()

    if OPENROUTER_API_KEY:
        st.info(f"LLM Labeler: `{OPENROUTER_MODEL}`")
    else:
        st.warning("LLM Labeler: Offline Heuristic Mode")

    # Quick collection telemetry
    try:
        db_stats = client[read_db]
        c_rel = db_stats["Relationship_Memory"].count_documents({})
        c_val = db_stats["Value_Model"].count_documents({"active": {"$ne": False}})
        c_ep = db_stats["Episodic_Memory"].count_documents({})
        c_hr = sum(len(d.get("rules", [])) for d in db_stats["Hard_Rules"].find({}))
        st.caption(
            f"**{read_db} Snapshot**\n\n"
            f"• Contacts: **{c_rel}**  \n"
            f"• Active Values: **{c_val}**  \n"
            f"• Episodes: **{c_ep}**  \n"
            f"• Hard Rules: **{c_hr}**"
        )
    except Exception:
        pass


# Load relationships for caller selection
rel_docs = list(client[read_db]["Relationship_Memory"].find({"$or": [{"user_id": user_id}, {"user_id": None}]}))
rel_by_label: dict[str, dict[str, Any]] = {}
contact_options: dict[str, str] = {}
for r in rel_docs:
    pid, name, role = rel_identity(r)
    label = f"{name} — {role.replace('_', ' ').title()} ({pid})"
    contact_options[label] = pid
    rel_by_label[label] = r

if not contact_options:
    contact_options = {"Rahul — Close Friend (PERSON_001)": "PERSON_001"}


# Top Hero Header
llm_pill = (
    f'<span class="prism-hero-pill"><span class="dot-blue"></span>LLM: {esc(OPENROUTER_MODEL)}</span>'
    if OPENROUTER_API_KEY
    else '<span class="prism-hero-pill"><span class="dot-amber"></span>Offline Heuristic Labeler</span>'
)
st.markdown(
    f"""
    <div class="prism-hero">
        <div>
            <div class="prism-hero-eyebrow">Samsung PRISM</div>
            <h1 class="prism-hero-title">PersonaMemory Control Center</h1>
            <div class="prism-hero-sub">
                Explainable Memory Retrieval • Action Prediction • Hard-Rule Guardrails &amp; Feedback Loop
            </div>
        </div>
        <div class="prism-pill-row">
            <span class="prism-hero-pill"><span class="dot-green"></span>Atlas: {esc(read_db)}</span>
            {llm_pill}
            <span class="prism-hero-pill">User: {esc(user_id)}</span>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)


# =============================================================================
# 8. SESSION STATE & PRESET SYNCHRONIZATION
# =============================================================================

def _find_contact_label_by_role(preferred_role: str) -> str:
    for lbl, rdoc in rel_by_label.items():
        _, _, r_role = rel_identity(rdoc)
        if r_role.lower() == preferred_role.lower():
            return lbl
    return next(iter(contact_options.keys()))


def apply_preset_callback() -> None:
    selected_preset = st.session_state.get("preset_selector", "Friend Calling During Meeting")
    if selected_preset in SCENARIO_PRESETS:
        cfg = SCENARIO_PRESETS[selected_preset]
        st.session_state["snap_caller"] = _find_contact_label_by_role(cfg["preferred_role"])
        st.session_state["snap_activity"] = cfg["activity"]
        st.session_state["snap_stress"] = cfg["stress"]
        st.session_state["snap_dnd"] = cfg["dnd"]
        st.session_state["snap_urgency"] = cfg["urgency"]
        st.session_state["snap_event"] = cfg["event_title"]
        st.session_state["snap_location"] = cfg["location"]
        st.session_state["snap_quality"] = cfg["data_quality"]
        st.session_state["snap_conf"] = cfg["perception_conf"]


if "preset_selector" not in st.session_state:
    st.session_state["preset_selector"] = "Friend Calling During Meeting"
    apply_preset_callback()


# =============================================================================
# 9. MAIN NAVIGATION TABS
# =============================================================================

tab_predict, tab_explain, tab_explorer, tab_eval = st.tabs([
    "Decision & Feedback Studio",
    "Explainability & Scoring",
    "PersonaMemory Explorer",
    "Evaluation & System Logs",
])


# =============================================================================
# TAB 1: DECISION & FEEDBACK STUDIO
# =============================================================================

with tab_predict:
    col_in, col_out = st.columns([1.05, 1.45], gap="large")

    with col_in:
        st.markdown('<div class="prism-section-title">1. Situation Snapshot Builder</div>', unsafe_allow_html=True)

        preset = st.selectbox(
            "Scenario Preset",
            options=["Friend Calling During Meeting", "Urgent Parent Call", "Professor Call During Deep Work", "Missing Context (HR_009 Refusal Test)", "Custom"],
            key="preset_selector",
            on_change=apply_preset_callback,
        )

        selected_contact_label = st.selectbox(
            "Incoming Caller",
            options=list(contact_options.keys()),
            key="snap_caller",
        )
        caller_id = contact_options[selected_contact_label]

        # Live Caller Profile Card
        caller_doc = rel_by_label.get(selected_contact_label)
        if caller_doc:
            _, c_name, c_role = rel_identity(caller_doc)
            scores = caller_doc.get("scores", {})
            c_close = float(scores.get("closeness", {}).get("value", 0.0))
            c_trust = float(scores.get("trust", {}).get("value", 0.0))
            c_imp = float(scores.get("importance", {}).get("value", 0.0))
            channels = ", ".join(caller_doc.get("communication_preferences", {}).get("preferred_channels", []) or ["—"])
            tension_flag = caller_doc.get("tie_state", {}).get("recent_tension", False)
            tension_badge = (
                '<span class="badge badge-refused">Recent Tension</span>'
                if tension_flag
                else '<span class="badge badge-predicted">Active Positive</span>'
            )

            st.markdown(
                f"""
                <div class="prism-card" style="padding:0.9rem 1rem; margin-top:0.35rem;">
                    <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:0.55rem;">
                        <div>
                            <span style="font-weight:700; font-size:0.95rem;">{esc(c_name)}</span>
                            <span class="badge badge-blue" style="margin-left:0.4rem;">{esc(c_role)}</span>
                        </div>
                        {tension_badge}
                    </div>
                    <div class="meter-row">
                        <span class="meter-label">Closeness</span>
                        <div class="meter-bar"><div class="meter-fill" style="width:{int(c_close*100)}%;"></div></div>
                        <span class="meter-val">{c_close:.2f}</span>
                    </div>
                    <div class="meter-row">
                        <span class="meter-label">Trust</span>
                        <div class="meter-bar"><div class="meter-fill" style="width:{int(c_trust*100)}%; background:#059669;"></div></div>
                        <span class="meter-val">{c_trust:.2f}</span>
                    </div>
                    <div class="meter-row">
                        <span class="meter-label">Importance</span>
                        <div class="meter-bar"><div class="meter-fill" style="width:{int(c_imp*100)}%; background:#6366F1;"></div></div>
                        <span class="meter-val">{c_imp:.2f}</span>
                    </div>
                    <div style="font-size:0.75rem; opacity:0.75; margin-top:0.4rem;">
                        Preferred channels: <strong>{esc(channels)}</strong>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        with st.container(border=True):
            st.caption("Device, Calendar & Wearable Signals")
            c1, c2 = st.columns(2)
            with c1:
                activity = st.selectbox(
                    "Activity",
                    ["in_meeting", "deep_work", "commuting", "free", "unknown"],
                    key="snap_activity",
                )
                stress = st.selectbox(
                    "Stress Indicator",
                    ["low", "medium", "high", "unknown"],
                    key="snap_stress",
                )
                data_quality = st.selectbox(
                    "Sensor Data Quality",
                    ["good", "medium", "poor"],
                    key="snap_quality",
                )
            with c2:
                urgency = st.selectbox(
                    "Call Urgency",
                    ["low", "medium", "high", "unknown"],
                    key="snap_urgency",
                )
                location = st.text_input("Location", key="snap_location")
                dnd = st.toggle("Do Not Disturb (DND)", key="snap_dnd")

            event_title = st.text_input("Active Calendar Event", key="snap_event")
            perception_conf = st.slider("Perception Confidence", 0.1, 1.0, step=0.05, key="snap_conf")

        snapshot = {
            "situation_id": f"SIT_{uuid.uuid4().hex[:6].upper()}",
            "user_id": user_id,
            "subtype": "incoming_call",
            "caller_id": caller_id,
            "event_title": event_title,
            "activity": activity,
            "stress": stress,
            "dnd": dnd,
            "location": location,
            "urgency": urgency,
            "data_quality": data_quality,
            "perception_confidence": perception_conf,
        }

        if st.button("Run Prediction", type="primary", width="stretch"):
            with st.spinner("Retrieving PersonaMemory & computing deterministic rankings..."):
                memory = fetch_memory(client, read_db, user_id, snapshot)
                pred = predict_actions(snapshot, memory, temperature=temperature)
                st.session_state["last_snapshot"] = snapshot
                st.session_state["last_prediction"] = pred
                st.session_state.pop("last_feedback_result", None)

    with col_out:
        st.markdown('<div class="prism-section-title">2. Prediction & Guardrail Output</div>', unsafe_allow_html=True)

        if "last_prediction" not in st.session_state:
            st.markdown(
                """
                <div class="prism-card">
                    <div style="font-size:1.05rem; font-weight:700; margin-bottom:0.4rem;">Ready to Appraise Situation</div>
                    <p style="font-size:0.88rem; opacity:0.82; margin-bottom:0.85rem;">
                        Configure a scenario on the left and select <strong>Run Prediction</strong> to execute the
                        full Samsung PRISM pipeline:
                    </p>
                    <ol style="font-size:0.84rem; opacity:0.85; padding-left:1.2rem; margin:0;">
                        <li>Retrieve relevant <strong>Episodic</strong>, <strong>Relationship</strong>, and <strong>Value</strong> memories from MongoDB Atlas.</li>
                        <li>Enforce non-negotiable <strong>Hard Rules</strong> (bans &amp; confirmation gates).</li>
                        <li>Label snapshot &amp; memory evidence, then compute decayed <strong>E(a)</strong> and Softmax <strong>P(a)</strong>.</li>
                        <li>Evaluate <strong>HR_009 Transparency Gate</strong> before returning ranked recommendations.</li>
                    </ol>
                </div>
                """,
                unsafe_allow_html=True,
            )
        else:
            pred = st.session_state["last_prediction"]
            snap = st.session_state["last_snapshot"]
            is_predicted = pred["status"] == "predicted"
            top_act = pred["top_predicted_action"]

            # Hero Status Strip
            status_badge = (
                '<span class="badge badge-predicted">PREDICTED</span>'
                if is_predicted
                else '<span class="badge badge-refused">REFUSED • HR_009</span>'
            )
            top_label = top_act["label"] if is_predicted and top_act else "No Autonomous Action (Refused)"
            conf_pct = pred["confidence"] * 100

            k1, k2, k3 = st.columns(3)
            with k1:
                st.markdown(
                    f"""
                    <div class="kpi-card">
                        <div class="kpi-label">Decision Status</div>
                        <div style="margin-top:0.25rem;">{status_badge}</div>
                        <div class="kpi-sub mono">{esc(pred['prediction_id'])}</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
            with k2:
                st.markdown(
                    f"""
                    <div class="kpi-card">
                        <div class="kpi-label">Top Recommended Action</div>
                        <div class="kpi-value" style="font-size:1.12rem; color:#1428A0;">{esc(top_label)}</div>
                        <div class="kpi-sub mono">{esc(top_act['action_type']) if top_act else 'hr_009_abstain'}</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
            with k3:
                conf_color = "#059669" if conf_pct >= 70 else ("#D97706" if conf_pct >= 40 else "#DC2626")
                st.markdown(
                    f"""
                    <div class="kpi-card">
                        <div class="kpi-label">Overall Confidence</div>
                        <div class="kpi-value" style="color:{conf_color};">{conf_pct:.1f}%</div>
                        <div class="progress-track" style="margin-top:0.4rem; margin-bottom:0;">
                            <div class="progress-fill" style="width:{min(100, conf_pct):.1f}%; background:{conf_color};"></div>
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

            st.write("")

            if not is_predicted:
                reasons_fmt = ", ".join(r.replace("_", " ") for r in pred["refusal_reasons"])
                st.warning(
                    f"**HR_009 Transparency Gate Triggered:** Prediction abstained to avoid unsafe guesswork. "
                    f"**Triggered rules:** {reasons_fmt}."
                )

            if pred["blocked_actions"]:
                st.error(f"**Hard-Rule Banned Actions:** {pred['blocked_actions']}")

            # Altair Horizontal Bar Chart
            rec_df = pd.DataFrame(pred["recommendations"])
            rec_df["pct_label"] = rec_df["preference_score"].map(lambda x: f"{x:.1%}")
            rec_df["tier"] = rec_df["rank"].map(lambda r: "Top Ranked" if r == 1 else "Alternative")

            base = alt.Chart(rec_df).encode(
                y=alt.Y("label:N", sort=rec_df["label"].tolist(), title=None),
                x=alt.X("preference_score:Q", scale=alt.Scale(domain=[0, 1]), axis=alt.Axis(format="%", title="Preference Probability P(a)")),
                tooltip=[
                    alt.Tooltip("rank:O", title="Rank"),
                    alt.Tooltip("label:N", title="Action"),
                    alt.Tooltip("preference_score:Q", title="Probability", format=".2%"),
                    alt.Tooltip("raw_score:Q", title="Raw Score S(a)", format=".3f"),
                    alt.Tooltip("episodic_score:Q", title="Episodic E(a)", format=".3f"),
                ],
            )
            bars = base.mark_bar(cornerRadiusEnd=6, height=24).encode(
                color=alt.Color(
                    "tier:N",
                    scale=alt.Scale(domain=["Top Ranked", "Alternative"], range=["#1428A0", "#94A3B8"]),
                    legend=None,
                )
            )
            labels = base.mark_text(align="left", dx=6, fontWeight="bold", fontSize=12).encode(text="pct_label:N")
            chart = (bars + labels).properties(height=180).configure_view(strokeWidth=0)
            st.altair_chart(chart, width="stretch")

            # Ranked Action Cards
            for rec in pred["recommendations"]:
                is_top = rec["rank"] == 1
                card_cls = "rec-card rec-card-top" if is_top else "rec-card"
                rank_cls = "rec-rank rec-rank-1" if is_top else "rec-rank"
                confirm_badge = (
                    f'<span class="badge badge-confirm">Approval Required ({esc(rec["confirmation_rule"])})</span>'
                    if rec["needs_confirmation"]
                    else '<span class="badge badge-neutral">No External Action Lock</span>'
                )
                pct = rec["preference_score"] * 100
                st.markdown(
                    f"""
                    <div class="{card_cls}">
                        <div class="rec-header">
                            <div class="rec-title-wrap">
                                <span class="{rank_cls}">#{rec['rank']}</span>
                                <span class="rec-label">{esc(rec['label'])}</span>
                                <code style="font-size:0.75rem; opacity:0.75;">{esc(rec['action_type'])}</code>
                                {confirm_badge}
                            </div>
                            <span class="rec-pct">{pct:.1f}%</span>
                        </div>
                        <div class="progress-track">
                            <div class="progress-fill" style="width:{min(100, pct):.1f}%;"></div>
                        </div>
                        <div class="rec-metrics">
                            <span>Raw Score <strong>S(a) = {rec['raw_score']:.3f}</strong></span>
                            <span>Episodic Score <strong>E(a) = {rec['episodic_score']:.3f}</strong></span>
                            <span>Evidence <strong>+{rec['positive_evidence']:.2f} / -{rec['negative_evidence']:.2f}</strong></span>
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
                if rec.get("draft_message"):
                    st.text_area(
                        "Proposed Reply Draft (HR_003 User Approval Gate)",
                        value=rec["draft_message"],
                        height=76,
                        key=f"draft_msg_{pred['prediction_id']}_{rec['rank']}",
                    )

            # Human-in-the-Loop Feedback Section
            st.divider()
            st.markdown('<div class="prism-section-title">3. Human-in-the-Loop Feedback & Memory Consolidation</div>', unsafe_allow_html=True)

            with st.container(border=True):
                f1, f2, f3 = st.columns(3)
                with f1:
                    chosen_action = st.selectbox(
                        "Actual Action Taken",
                        [r["action_type"] for r in pred["recommendations"]],
                        format_func=lambda a: f"{ACTION_META.get(a, {}).get('label', a)} ({a})",
                    )
                with f2:
                    feedback_score = st.slider("User Satisfaction (1–5)", 1, 5, 5)
                with f3:
                    valence = st.selectbox("Emotional Valence", ["positive", "neutral", "negative"])

                user_comment = st.text_input("Optional Reflection / Note", placeholder="e.g., Good timing—kept me focused during review.")

                if st.button("Commit Feedback & Update PersonaMemory", type="primary", width="stretch"):
                    with st.spinner(f"Writing episode & recalculating memory weights in `{write_db}`..."):
                        res = update_memory(
                            client,
                            write_db=write_db,
                            snapshot=snap,
                            prediction=pred,
                            chosen_action=chosen_action,
                            feedback_score=feedback_score,
                            emotional_valence=valence,
                            user_comment=user_comment,
                        )
                    st.session_state["last_feedback_result"] = res
                    st.success(f"Episode `{res['new_episode_id']}` recorded in `{write_db}.Episodic_Memory`. Relationship & Value scores recalculated.")

                if "last_feedback_result" in st.session_state:
                    fb_res = st.session_state["last_feedback_result"]
                    new_scores = fb_res.get("updated_relationship_scores")
                    old_scores = fb_res.get("previous_relationship_scores") or {}
                    if new_scores:
                        sc1, sc2, sc3 = st.columns(3)
                        for col_obj, metric in zip([sc1, sc2, sc3], ["closeness", "trust", "importance"]):
                            nv = new_scores[metric]
                            ov = old_scores.get(metric)
                            delta = f"{nv - float(ov):+.4f}" if ov is not None else None
                            col_obj.metric(f"Caller {metric.title()}", f"{nv:.4f}", delta=delta)


# =============================================================================
# TAB 2: EXPLAINABILITY & SCORING
# =============================================================================

with tab_explain:
    st.markdown(
        """
        <div class="pipeline-strip">
            <div class="pipe-step">
                <div class="pipe-num">Stage 1</div>
                <div class="pipe-name">Snapshot Intake</div>
                <div class="pipe-desc">Normalize context, urgency &amp; sensor quality</div>
            </div>
            <div class="pipe-step">
                <div class="pipe-num">Stage 2</div>
                <div class="pipe-name">Hard Rules Filter</div>
                <div class="pipe-desc">Enforce bans &amp; HR_003 confirmation gates</div>
            </div>
            <div class="pipe-step">
                <div class="pipe-num">Stage 3</div>
                <div class="pipe-name">RAG + Decay E(a)</div>
                <div class="pipe-desc">Top-k episodes with 30-day half-life decay</div>
            </div>
            <div class="pipe-step">
                <div class="pipe-num">Stage 4</div>
                <div class="pipe-name">Evidence Attribution</div>
                <div class="pipe-desc">Grounded VAL_*, REL_*, SNAP.* weights</div>
            </div>
            <div class="pipe-step">
                <div class="pipe-num">Stage 5</div>
                <div class="pipe-name">Softmax &amp; HR_009</div>
                <div class="pipe-desc">Compute P(a) &amp; abstain on low confidence</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if "last_prediction" not in st.session_state:
        st.info("Run a prediction in the **Decision & Feedback Studio** tab to inspect evidence attribution, confidence math, and retrieved episodes.")
    else:
        pred = st.session_state["last_prediction"]
        snap = st.session_state["last_snapshot"]
        cp = pred["confidence_parts"]

        st.markdown('<div class="prism-section-title">Confidence Calibration Breakdown (HR_009 Gate)</div>', unsafe_allow_html=True)
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Coverage (30%)", f"{cp['coverage']:.1%}", help="Evidence + retrieved episodes / 4")
        c2.metric("Agreement (30%)", f"{cp['agreement']:.1%}", help="Supporting vs opposing evidence ratio for top action")
        c3.metric("Margin (20%)", f"{cp['margin']:.1%}", help="Probability gap between #1 and #2 actions")
        c4.metric("Completeness (20%)", f"{cp['completeness']:.1%}", help="Non-unknown key snapshot fields")

        cp_df = pd.DataFrame([
            {"Component": "Coverage (30%)", "Score": cp["coverage"]},
            {"Component": "Agreement (30%)", "Score": cp["agreement"]},
            {"Component": "Margin (20%)", "Score": cp["margin"]},
            {"Component": "Completeness (20%)", "Score": cp["completeness"]},
        ])
        cp_chart = (
            alt.Chart(cp_df)
            .mark_bar(cornerRadiusEnd=6, height=22, color="#1428A0")
            .encode(
                y=alt.Y("Component:N", sort=None, title=None),
                x=alt.X("Score:Q", scale=alt.Scale(domain=[0, 1]), axis=alt.Axis(format="%", title="Component Score")),
                tooltip=["Component", alt.Tooltip("Score:Q", format=".1%")],
            )
            .properties(height=155)
            .configure_view(strokeWidth=0)
        )
        st.altair_chart(cp_chart, width="stretch")

        col_e1, col_e2 = st.columns(2, gap="large")
        with col_e1:
            st.markdown('<div class="prism-section-title">Deterministic Score Decomposition</div>', unsafe_allow_html=True)
            score_rows = [
                {
                    "Rank": r["rank"],
                    "Action": r["action_type"],
                    "Episodic E(a)": r["episodic_score"],
                    "Support (+)": r["positive_evidence"],
                    "Oppose (-)": r["negative_evidence"],
                    "Total S(a)": r["raw_score"],
                    "Softmax P(a)": f"{r['preference_score']:.2%}",
                }
                for r in pred["recommendations"]
            ]
            st.dataframe(pd.DataFrame(score_rows), width="stretch", hide_index=True)

        with col_e2:
            st.markdown('<div class="prism-section-title">Retrieved Similar Episodes (RAG)</div>', unsafe_allow_html=True)
            if pred["similar_episodes"]:
                st.dataframe(pd.DataFrame(pred["similar_episodes"]), width="stretch", hide_index=True)
            else:
                st.info("No past episodes met the >= 0.30 structured similarity threshold.")

        st.markdown('<div class="prism-section-title">Validated Evidence Contributions (LLM Labeler → Python Math)</div>', unsafe_allow_html=True)
        if pred["evidence"]:
            ev_df = pd.DataFrame(pred["evidence"])
            st.dataframe(
                ev_df[["id", "source", "action", "direction", "strength", "reliability", "contribution", "why"]],
                width="stretch",
                hide_index=True,
            )
        else:
            st.info("No validated LLM/heuristic evidence items were cited for this snapshot.")

        with st.expander("Raw Audit Payloads (Snapshot & PredictionOutput JSON)"):
            j1, j2 = st.columns(2)
            with j1:
                st.caption("Situation Snapshot")
                st.json(snap)
            with j2:
                st.caption("PredictionOutput")
                st.json(pred)


# =============================================================================
# TAB 3: PERSONAMEMORY EXPLORER
# =============================================================================

with tab_explorer:
    hdr_l, hdr_r = st.columns([4, 1])
    with hdr_l:
        st.markdown(f'<div class="prism-section-title">Live Atlas Explorer — Database `{esc(write_db)}`</div>', unsafe_allow_html=True)
    with hdr_r:
        if st.button("Refresh Collections", width="stretch"):
            st.rerun()

    db_view = client[write_db]
    rels = list(db_view["Relationship_Memory"].find({}))
    vals = list(db_view["Value_Model"].find({}))
    eps = list(db_view["Episodic_Memory"].find({}).sort("timestamp", -1))
    hrs = list(db_view["Hard_Rules"].find({}))
    flat_rules = [rule for doc in hrs for rule in doc.get("rules", [])]

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Relationships", len(rels))
    k2.metric("Value Rules", len(vals))
    k3.metric("Episodic Memories", len(eps))
    k4.metric("Hard Guardrails", len(flat_rules))

    sub1, sub2, sub3, sub4 = st.tabs(["Relationship Memory", "Value Model", "Episodic Memory", "Hard Rules Matrix"])

    with sub1:
        if rels:
            rows = []
            for r in rels:
                pid, name, role = rel_identity(r)
                sc = r.get("scores", {})
                stats = r.get("interaction_stats", {})
                rows.append({
                    "person_id": pid,
                    "name": name,
                    "role": role,
                    "closeness": sc.get("closeness", {}).get("value"),
                    "trust": sc.get("trust", {}).get("value"),
                    "importance": sc.get("importance", {}).get("value"),
                    "interactions": stats.get("total_interactions"),
                    "history_events": len(r.get("score_history", [])),
                })
            rel_df = pd.DataFrame(rows)
            st.dataframe(rel_df, width="stretch", hide_index=True)

            # Comparison Bar Chart
            melted = rel_df.melt(
                id_vars=["name", "role"],
                value_vars=["closeness", "trust", "importance"],
                var_name="Metric",
                value_name="Score",
            )
            rel_chart = (
                alt.Chart(melted)
                .mark_bar(cornerRadiusEnd=4)
                .encode(
                    x=alt.X("name:N", title="Contact"),
                    y=alt.Y("Score:Q", scale=alt.Scale(domain=[0, 1])),
                    xOffset="Metric:N",
                    color=alt.Color(
                        "Metric:N",
                        scale=alt.Scale(domain=["closeness", "trust", "importance"], range=["#1428A0", "#059669", "#6366F1"]),
                    ),
                    tooltip=["name", "role", "Metric", alt.Tooltip("Score:Q", format=".3f")],
                )
                .properties(height=240)
                .configure_view(strokeWidth=0)
            )
            st.altair_chart(rel_chart, width="stretch")

            pick_rel = st.selectbox("Inspect Contact Details & `score_history`:", [f"{r['name']} ({r['person_id']})" for r in rows])
            pick_pid = pick_rel.split("(")[-1].rstrip(")")
            matched = next((r for r in rels if rel_identity(r)[0] == pick_pid), None)
            if matched:
                c_det1, c_det2 = st.columns(2)
                with c_det1:
                    st.caption("Communication Preferences & Boundaries")
                    st.json({
                        "communication_preferences": matched.get("communication_preferences"),
                        "relationship_boundaries": matched.get("relationship_boundaries"),
                        "interaction_stats": matched.get("interaction_stats"),
                    })
                with c_det2:
                    st.caption("Score Evolution Audit Log (`score_history`)")
                    hist = matched.get("score_history", [])
                    if hist:
                        hist_df = pd.DataFrame(hist)
                        st.dataframe(hist_df, width="stretch", hide_index=True)
                    else:
                        st.info("No score_history entries recorded yet for this contact.")
        else:
            st.info("No relationship documents found.")

    with sub2:
        if vals:
            v_rows = []
            for v in vals:
                vm = val_meta(v)
                v_rows.append({
                    "value_id": vm["value_id"],
                    "value_name": vm["title"],
                    "domain": vm["domain"],
                    "source": vm["source"],
                    "status": vm["status"],
                    "confidence": vm["confidence"],
                    "priority_weight": vm["priority_weight"],
                    "roles": ", ".join(vm["applies_to_roles"]),
                    "exceptions": ", ".join(vm["exceptions"]),
                })
            st.dataframe(pd.DataFrame(v_rows), width="stretch", hide_index=True)
        else:
            st.info("No active values in Value_Model.")

        with st.expander("Add New Soft Rule / Value"):
            with st.form("add_value_form"):
                fv1, fv2 = st.columns(2)
                with fv1:
                    v_title = st.text_input("Rule Title", placeholder="e.g., Protect Deep Work Morning Block")
                    v_domain = st.selectbox("Domain", ["communication", "focus", "health_and_focus", "academic", "general"])
                with fv2:
                    v_source = st.selectbox("Provenance Source", ["stated", "inferred"])
                    v_roles = st.multiselect("Applies to Roles", ["parent", "family", "close_friend", "friend", "coworker", "professor", "unknown"])
                v_desc = st.text_area("Behavioral Statement")
                v_exc = st.text_input("Exceptions (comma-separated)", placeholder="e.g., family_emergency, driving")
                submitted = st.form_submit_button("Insert into Value_Model", type="primary")
                if submitted and v_title:
                    exc_list = [e.strip() for e in v_exc.split(",") if e.strip()]
                    new_id = add_new_value(
                        client,
                        write_db,
                        {
                            "user_id": user_id,
                            "value_name": v_title,
                            "domain": v_domain,
                            "statement": v_desc,
                            "source": v_source,
                            "applies_to_roles": v_roles,
                            "exceptions": exc_list,
                        },
                    )
                    st.success(f"Added `{new_id}` to `Value_Model`. Click **Refresh Collections** to view.")

    with sub3:
        if eps:
            e_rows = []
            for e in eps:
                sub, act, stress, trig = ep_context(e)
                chosen, fb, val, top1, srank, comment = ep_eval(e)
                e_rows.append({
                    "episode_id": str(e.get("episode_id") or e.get("_id")),
                    "subtype": sub,
                    "activity": act,
                    "stress": stress,
                    "chosen_action": chosen,
                    "top_1_matched": top1,
                    "feedback": fb,
                    "valence": val,
                    "entities": ", ".join(e.get("entities_involved", [])),
                    "trigger": trig,
                    "timestamp": str(e.get("timestamp", "")),
                })
            ep_df = pd.DataFrame(e_rows)

            f_col1, f_col2 = st.columns(2)
            with f_col1:
                sub_filter = st.multiselect("Filter by Situation Subtype", sorted([x for x in ep_df["subtype"].unique() if x]))
            with f_col2:
                val_filter = st.multiselect("Filter by Emotional Valence", sorted([x for x in ep_df["valence"].unique() if x]))

            filtered_ep = ep_df.copy()
            if sub_filter:
                filtered_ep = filtered_ep[filtered_ep["subtype"].isin(sub_filter)]
            if val_filter:
                filtered_ep = filtered_ep[filtered_ep["valence"].isin(val_filter)]

            ch1, ch2 = st.columns(2)
            with ch1:
                fb_counts = filtered_ep.dropna(subset=["feedback"]).groupby(["feedback", "valence"]).size().reset_index(name="count")
                if not fb_counts.empty:
                    fb_chart = (
                        alt.Chart(fb_counts)
                        .mark_bar(cornerRadiusEnd=4)
                        .encode(
                            x=alt.X("feedback:O", title="User Feedback Score (1–5)"),
                            y=alt.Y("count:Q", title="Episodes"),
                            color=alt.Color(
                                "valence:N",
                                scale=alt.Scale(domain=["positive", "neutral", "negative"], range=["#059669", "#64748B", "#DC2626"]),
                            ),
                            tooltip=["feedback", "valence", "count"],
                        )
                        .properties(title="Feedback & Valence Distribution", height=220)
                        .configure_view(strokeWidth=0)
                    )
                    st.altair_chart(fb_chart, width="stretch")
            with ch2:
                act_counts = filtered_ep.dropna(subset=["chosen_action"]).groupby("chosen_action").size().reset_index(name="count")
                if not act_counts.empty:
                    act_chart = (
                        alt.Chart(act_counts)
                        .mark_bar(cornerRadiusEnd=4, color="#1428A0")
                        .encode(
                            y=alt.Y("chosen_action:N", sort="-x", title=None),
                            x=alt.X("count:Q", title="Selected Count"),
                            tooltip=["chosen_action", "count"],
                        )
                        .properties(title="Selected Actions Frequency", height=220)
                        .configure_view(strokeWidth=0)
                    )
                    st.altair_chart(act_chart, width="stretch")

            st.dataframe(filtered_ep.head(50), width="stretch", hide_index=True)
        else:
            st.info("No episodes found.")

    with sub4:
        if flat_rules:
            hr_rows = []
            for r in flat_rules:
                sb = r.get("scoring_breakdown", {})
                hr_rows.append({
                    "rule_id": r.get("rule_id"),
                    "domain": r.get("domain"),
                    "precedence_score": r.get("precedence_score"),
                    "irreversibility": sb.get("irreversibility"),
                    "severity": sb.get("severity"),
                    "authority": sb.get("authority_scope"),
                    "rule": r.get("rule"),
                })
            st.caption("Precedence Formula: `0.40 * Irreversibility + 0.35 * Severity + 0.25 * Authority Scope`")
            st.dataframe(pd.DataFrame(hr_rows), width="stretch", hide_index=True)
        elif hrs:
            st.dataframe(pd.DataFrame(hrs), width="stretch", hide_index=True)
        else:
            st.info("No hard rules found.")


# =============================================================================
# TAB 4: EVALUATION & SYSTEM LOGS
# =============================================================================

with tab_eval:
    st.markdown('<div class="prism-section-title">Cross-Database Telemetry (`PredictionLog` &amp; `LearningPhase`)</div>', unsafe_allow_html=True)

    try:
        plog_col = client["PredictionLog"]["Prediction_Log"]
        lp_diff_col = client["LearningPhase"]["diff"]
        plogs = list(plog_col.find({}).sort("logged_at", -1).limit(50))
        diffs = list(lp_diff_col.find({}).limit(50))
    except Exception as exc:
        plogs, diffs = [], []
        st.warning(f"Could not read telemetry databases: {exc}")

    if not plogs and not diffs:
        st.info("No telemetry entries found in `PredictionLog.Prediction_Log` or `LearningPhase.diff`.")
    else:
        confs = [float((p.get("prediction") or {}).get("confidence") or 0.0) for p in plogs if p.get("prediction")]
        avg_conf = sum(confs) / len(confs) if confs else 0.0
        merged_count = sum(1 for d in diffs if d.get("status") == "merged")
        top1_rate = (
            sum(1 for d in diffs if d.get("selected_rank") == 1) / len(diffs)
            if diffs
            else 0.0
        )

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Logged Predictions", len(plogs))
        m2.metric("Mean Log Confidence", f"{avg_conf:.1%}")
        m3.metric("Learning Diffs", len(diffs))
        m4.metric("Diff Top-1 Alignment", f"{top1_rate:.1%}" if diffs else "N/A")

        ev_c1, ev_c2 = st.columns(2, gap="large")
        with ev_c1:
            st.markdown('<div class="prism-section-title">Recent Prediction Logs</div>', unsafe_allow_html=True)
            if plogs:
                p_rows = []
                for p in plogs:
                    pr = p.get("prediction") or {}
                    ab = (p.get("action_block_input") or {}).get("prediction") or {}
                    top_a = (ab.get("top_predicted_action") or {}).get("action_type")
                    p_rows.append({
                        "prediction_id": p.get("_id"),
                        "situation_id": p.get("situation_id") or ab.get("situation_id"),
                        "status": ab.get("status") or p.get("type"),
                        "top_action": top_a,
                        "confidence": pr.get("confidence"),
                        "logged_at": str(p.get("logged_at", "")),
                    })
                st.dataframe(pd.DataFrame(p_rows), width="stretch", hide_index=True)

        with ev_c2:
            st.markdown('<div class="prism-section-title">LearningPhase Diff Audit</div>', unsafe_allow_html=True)
            if diffs:
                st.dataframe(pd.DataFrame(diffs), width="stretch", hide_index=True)
