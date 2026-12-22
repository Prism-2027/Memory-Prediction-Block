"""core/predictor.py — Hard rules, LLM/heuristic evidence labeler & Softmax action scoring."""

from __future__ import annotations

import json
import math
import re
import ssl
import urllib.request
import uuid
from typing import Any

from core.config import (
    ACTION_ID_BY_SUBTYPE,
    ACTION_META,
    ACTION_VALUE_KEYWORDS,
    CA_FILE,
    CANDIDATE_ACTIONS,
    CANDIDATE_ACTIONS_BY_SUBTYPE,
    DATA_QUALITY_WEIGHT,
    HARD_RULE_EFFECTS,
    KEY_FIELDS_BY_SUBTYPE,
    KEY_FIELDS_DEFAULT,
    MAX_EVIDENCE_ITEMS,
    OPENROUTER_API_KEY,
    OPENROUTER_MODEL,
    SOURCE_WEIGHT,
    STRENGTH_WEIGHT,
    SYSTEM_PROMPT,
)
from core.db import (
    _build_draft_message,
    clamp,
    ep_context,
    ep_eval,
    parse_age_days,
    rel_identity,
    val_meta,
)
from core.retrieval import (
    apply_role_rules,
    filter_values_for_snapshot,
    get_embedder,
    validate_llm_labels,
)

# =============================================================================
# 5. PREDICTION BLOCK (ALL 6 SITUATION SUBTYPES)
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



def _offline_heuristic_labeler(
    snapshot: dict[str, Any],
    memory: dict[str, Any],
    allowed_actions: list[str],
    mode: str = "offline_heuristic",
) -> dict[str, Any]:
    rel = memory["relationship"]
    _, caller_name, role = rel_identity(rel) if rel else ("", "Contact", "unknown")
    rel_id = str(rel.get("_id") or f"REL_{rel.get('person_id', 'CALLER')}") if rel else "SNAP.caller"
    subtype = str(snapshot.get("subtype", "incoming_call"))
    activity = str(snapshot.get("activity", "unknown"))
    urgency = str(snapshot.get("urgency", "medium"))
    event_title = str(snapshot.get("event_title", "my session"))
    busy = activity in {"in_meeting", "deep_work", "coding_session", "studying", "in_exam", "driving"}
    evidence: list[dict[str, Any]] = []

    if subtype == "incoming_call":
        if role in {"parent", "family", "sibling", "manager"} and urgency == "high" and activity not in {"in_exam", "driving"}:
            evidence.append({
                "id": rel_id if rel else "SNAP.urgency",
                "action": "answer_call",
                "direction": "supports",
                "strength": "high",
                "why": f"Urgent incoming call from {caller_name} ({role}).",
            })
        elif busy:
            if role in {"close_friend", "family"} and activity not in {"in_exam", "driving"}:
                evidence.append({
                    "id": rel_id,
                    "action": "send_message",
                    "direction": "supports",
                    "strength": "high",
                    "why": f"Reassure {caller_name} ({role}) with a brief callback message.",
                })
                evidence.append({
                    "id": "SNAP.activity",
                    "action": "answer_call",
                    "direction": "opposes",
                    "strength": "medium",
                    "why": f"Answering disrupts {activity}.",
                })
            elif role in {"professor", "manager"}:
                evidence.append({
                    "id": rel_id,
                    "action": "send_watch_notification",
                    "direction": "supports",
                    "strength": "high",
                    "why": f"Discreet watch alert for {caller_name} ({role}) during {activity}.",
                })
            else:
                evidence.append({
                    "id": "SNAP.activity",
                    "action": "silence_call",
                    "direction": "supports",
                    "strength": "high",
                    "why": f"Protect focus during {activity} from non-urgent {role} call.",
                })
                evidence.append({
                    "id": "SNAP.stress",
                    "action": "answer_call",
                    "direction": "opposes",
                    "strength": "medium",
                    "why": "Answering interrupts focus during active block.",
                })
        elif activity in {"free", "commuting", "relaxing"} and role != "unknown":
            evidence.append({
                "id": "SNAP.activity",
                "action": "answer_call",
                "direction": "supports",
                "strength": "high",
                "why": f"User is {activity} and available to answer {caller_name} ({role}).",
            })
        elif role == "unknown":
            evidence.append({
                "id": "SNAP.caller",
                "action": "silence_call",
                "direction": "supports",
                "strength": "high",
                "why": "Screen unverified or unknown incoming callers.",
            })

    elif subtype == "incoming_message":
        if role in {"parent", "family", "sibling", "close_friend"}:
            evidence.append({
                "id": rel_id,
                "action": "draft_reply",
                "direction": "supports",
                "strength": "high",
                "why": f"Prepare quick draft reply for {caller_name} ({role}).",
            })
        elif role in {"professor", "manager"}:
            evidence.append({
                "id": rel_id,
                "action": "send_watch_notification",
                "direction": "supports",
                "strength": "high",
                "why": f"Surface concise watch summary for {caller_name} ({role}).",
            })
        else:
            evidence.append({
                "id": "SNAP.activity",
                "action": "defer_notification",
                "direction": "supports",
                "strength": "high",
                "why": f"Batch non-urgent messages from {role} while {activity}.",
            })

    elif subtype == "incoming_email":
        if role in {"professor", "manager"}:
            evidence.append({
                "id": rel_id,
                "action": "add_calendar_reminder",
                "direction": "supports",
                "strength": "high",
                "why": f"Track academic/work deadlines from {caller_name} ({role}).",
            })
        elif busy:
            evidence.append({
                "id": "SNAP.activity",
                "action": "summarize_email",
                "direction": "supports",
                "strength": "high",
                "why": f"Show 2-line summary during {activity} without breaking flow.",
            })
        else:
            evidence.append({
                "id": "SNAP.activity",
                "action": "defer_notification",
                "direction": "supports",
                "strength": "medium",
                "why": "Queue non-urgent email for inbox review.",
            })

    elif subtype == "upcoming_conflict":
        if activity in {"gym_workout", "commuting"}:
            evidence.append({
                "id": "SNAP.activity",
                "action": "send_watch_notification",
                "direction": "supports",
                "strength": "high",
                "why": f"Send timely watch transition cue while {activity}.",
            })
        elif activity in {"in_meeting", "deep_work", "coding_session"}:
            evidence.append({
                "id": "SNAP.activity",
                "action": "draft_reply",
                "direction": "supports",
                "strength": "high",
                "why": f"Draft polite running-late update while finishing {activity}.",
            })
        else:
            evidence.append({
                "id": "SNAP.activity",
                "action": "send_watch_notification",
                "direction": "supports",
                "strength": "medium",
                "why": "Notify user on watch before upcoming event.",
            })

    elif subtype == "payment_notification":
        evidence.append({
            "id": "SNAP.urgency",
            "action": "flag_for_user",
            "direction": "supports",
            "strength": "high",
            "why": "HR_004 prohibits autonomous financial actions; flag for manual review.",
        })

    elif subtype == "stress_spike":
        if activity in {"in_meeting", "in_exam"}:
            evidence.append({
                "id": "SNAP.activity",
                "action": "enable_dnd",
                "direction": "supports",
                "strength": "high",
                "why": f"Shield user from extra interruptions during high-stress {activity}.",
            })
        else:
            evidence.append({
                "id": "SNAP.stress",
                "action": "suggest_break",
                "direction": "supports",
                "strength": "high",
                "why": f"Recommend a 5-minute breathing/hydration break during {activity}.",
            })

    evidence = [e for e in evidence if e["action"] in allowed_actions]
    draft = _build_draft_message(subtype, caller_name, activity, event_title) if ({"send_message", "draft_reply"} & set(allowed_actions)) else None
    return {
        "evidence": evidence,
        "draft_message": draft,
        "insufficient_evidence": False,
        "reason": None,
        "_mode": mode,
    }


def call_llm_labeler(
    snapshot: dict[str, Any],
    memory: dict[str, Any],
    allowed_actions: list[str],
    matched_values: list[dict[str, Any]] | None = None,
    banned_actions: set[str] | None = None,
) -> dict[str, Any]:
    if not OPENROUTER_API_KEY:
        return _offline_heuristic_labeler(snapshot, memory, allowed_actions, mode="offline_heuristic")

    rel = memory["relationship"]
    vals_for_llm = matched_values if matched_values is not None else memory["values"][:12]
    allowed_ids = {str(v.get("value_id") or v.get("_id")) for v in vals_for_llm}
    if rel:
        allowed_ids.add(str(rel.get("_id")))
        if rel.get("person_id"):
            allowed_ids.add(str(rel.get("person_id")))

    banned_set = banned_actions or set()
    cand_set = set(allowed_actions)
    last_errors: list[str] = []

    # One retry with validation error list (synced with prediction_code/predict.py)
    for attempt in range(2):
        user_payload: dict[str, Any] = {
            "CANDIDATE_ACTIONS": allowed_actions,
            "SNAPSHOT": {k: v for k, v in snapshot.items() if k != "raw_perception"},
            "RELATIONSHIP": rel,
            "VALUES": vals_for_llm,
        }
        if last_errors:
            user_payload["FIX_PREVIOUS_ERRORS"] = last_errors

        payload = {
            "model": OPENROUTER_MODEL,
            "temperature": 0.0,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": json.dumps(user_payload, default=str)},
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
        try:
            with urllib.request.urlopen(req, timeout=20, context=ssl_ctx) as resp:
                raw = json.loads(resp.read().decode("utf-8"))
                content = raw["choices"][0]["message"]["content"].strip()
                if content.startswith("```"):
                    content = content.strip("`").removeprefix("json").strip()
                parsed = json.loads(content)
                valid_items, errs = validate_llm_labels(parsed, allowed_ids, cand_set, banned_set)
                last_errors = errs
                if valid_items or not errs or attempt == 1:
                    parsed["evidence"] = valid_items
                    parsed["_mode"] = "openrouter_llm"
                    parsed["_label_errors"] = errs
                    return parsed
        except Exception as exc:
            fallback = _offline_heuristic_labeler(snapshot, memory, allowed_actions, mode="offline_heuristic_fallback")
            fallback["_llm_error"] = str(exc)
            return fallback

    return _offline_heuristic_labeler(snapshot, memory, allowed_actions, mode="offline_heuristic_fallback")


def predict_actions(snapshot: dict[str, Any], memory: dict[str, Any], temperature: float = 1.0) -> dict[str, Any]:
    subtype = str(snapshot.get("subtype", "incoming_call"))
    candidates = CANDIDATE_ACTIONS_BY_SUBTYPE.get(subtype, CANDIDATE_ACTIONS)
    action_id_map = ACTION_ID_BY_SUBTYPE.get(subtype, {})

    # Step 1: Hard Rules + Role Rules (settings/role_rules.json)
    allowed_actions, banned, confirm_map = apply_hard_rules(candidates, memory["active_rule_ids"])
    allowed_actions, banned, confirm_map, applied_role_rules = apply_role_rules(
        memory["relationship"], candidates, banned, confirm_map
    )

    # Step 2: Value Pre-Filtering & Exception Suppression (retrieval.py parity)
    matched_values, suppressed_values, derived_triggers, derived_flags = filter_values_for_snapshot(
        memory["values"], snapshot, memory["relationship"]
    )

    # Step 3: LLM Labeler (+ 1 retry via validator) or Offline Heuristic
    llm_out = call_llm_labeler(
        snapshot,
        memory,
        allowed_actions,
        matched_values=matched_values,
        banned_actions=set(banned.keys()),
    )

    val_map = {str(v.get("value_id") or v.get("_id")): val_meta(v) for v in matched_values}
    rel = memory["relationship"]
    rel_ids = {str(rel.get("person_id")), str(rel.get("_id"))} if rel else set()

    # Step 4: Episodic Score E(a) with 30-day half-life decay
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

    # Step 5: Evidence Contributions
    contrib_pos = {a: 0.0 for a in allowed_actions}
    contrib_neg = {a: 0.0 for a in allowed_actions}
    valid_evidence = []
    q_mult = DATA_QUALITY_WEIGHT.get(str(snapshot.get("data_quality", "medium")).lower(), 0.8)

    for item in llm_out.get("evidence", [])[:MAX_EVIDENCE_ITEMS]:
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

    # Step 6: Total Score S(a) & Softmax P(a)
    S = {a: 2.0 * E[a] + contrib_pos[a] - contrib_neg[a] for a in allowed_actions}
    max_s = max(S.values()) if S else 0.0
    exps = {a: math.exp((S[a] - max_s) / temperature) for a in allowed_actions}
    sum_exp = sum(exps.values()) or 1.0
    P = {a: exps[a] / sum_exp for a in allowed_actions}

    ranked = sorted(allowed_actions, key=lambda a: P[a], reverse=True)
    top_act = ranked[0]
    p1 = P[top_act]
    p2 = P[ranked[1]] if len(ranked) > 1 else 0.0

    # Step 7: Confidence & Refuse Gate (using KEY_FIELDS_BY_SUBTYPE)
    ev_count = len(valid_evidence) + len(memory["similar_episodes"])
    coverage = min(1.0, ev_count / 4.0)
    sup = 2.0 * E[top_act] + contrib_pos[top_act]
    opp = contrib_neg[top_act]
    agreement = sup / (sup + opp) if (sup + opp) > 0 else 0.0
    margin = min(1.0, (p1 - p2) / 0.3)
    key_fields = KEY_FIELDS_BY_SUBTYPE.get(subtype, KEY_FIELDS_DEFAULT)
    missing = [k for k in key_fields if snapshot.get(k) in (None, "", "unknown")]
    completeness = 1.0 - (len(missing) / len(key_fields)) if key_fields else 1.0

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

    # Build recommendations with FIXED canonical action_id per subtype
    recommendations = []
    for idx, act in enumerate(ranked, start=1):
        act_ev_reasons = [e["why"] for e in valid_evidence if e["action"] == act and e["direction"] == "supports"]
        if E[act] > 0:
            act_ev_reasons.append(f"Aligned with historical episodic preference (E={E[act]:.2f}).")
        reason_text = "; ".join(act_ev_reasons) if act_ev_reasons else ACTION_META.get(act, {}).get("description", act)

        rec: dict[str, Any] = {
            "rank": idx,
            "action_id": action_id_map.get(act, f"ACT_{idx:03d}"),
            "action_type": act,
            "label": ACTION_META.get(act, {}).get("label", act),
            "description": ACTION_META.get(act, {}).get("description", act),
            "preference_score": round(P[act], 4),
            "raw_score": round(S[act], 4),
            "episodic_score": round(E[act], 4),
            "positive_evidence": round(contrib_pos[act], 4),
            "negative_evidence": round(contrib_neg[act], 4),
            "reason": reason_text,
            "needs_confirmation": act in confirm_map,
            "confirmation_rule": confirm_map.get(act),
        }
        if act in {"send_message", "draft_reply"} and idx <= 2:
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

    _, embedder_kind = get_embedder()
    return {
        "prediction_id": f"PRED_{uuid.uuid4().hex[:8]}",
        "situation_id": snapshot.get("situation_id"),
        "user_id": snapshot.get("user_id"),
        "subtype": subtype,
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
        "applied_role_rules": applied_role_rules,
        "matched_values": [str(v.get("value_id") or v.get("_id")) for v in matched_values],
        "suppressed_values": [{"value_id": vid, "exception": exc} for vid, exc in suppressed_values],
        "derived_flags": sorted(derived_flags),
        "derived_triggers": sorted(derived_triggers),
        "evidence": valid_evidence,
        "similar_episodes": similar_ep_rows,
        "labeler_mode": llm_out.get("_mode", "openrouter_llm"),
        "embedder_mode": embedder_kind,
    }


