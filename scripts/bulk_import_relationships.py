"""
bulk_import_relationships.py — Bootstrap 90 Relationship_Memory Documents from Bulk-Imported Episodic_Memory

Deletes all existing documents in `Relationship_Memory` and creates 90 documents
(`REL_USER001_PERSON001` .. `REL_USER001_PERSON090`) matching the 90 contacts used in
`bulk_import_episodic.py`.

Formulas implemented (Bulk Import Initialization Reference — Role-Free & EMA-Free):
  Interaction Factors (normalized to [0.0, 1.0]):
    - F = min(average_interactions_per_week / 10.0, 1.0)
    - R = 1.0 - min(average_response_time_minutes / 120.0, 1.0)
    - B = clamp(1.0 - |U - O|, 0.0, 1.0)

  Episodic Signals (across all n episodes where person_id in entities_involved):
    - E          = count(emotional_valence == "positive") / n   (default 0.5 if n == 0)
    - N_clean    = count(emotional_valence != "negative") / n   (default 0.5 if n == 0)
    - A_priority = count(active actions) / n                    (default 0.5 if n == 0)
                   passive actions = {"do_nothing", "defer_notification"}
    - P_fb       = 0.50 (bulk-import neutral fallback since user_feedback_score is null)

  Initial Scores (clamped to [0.0, 1.0]):
    - Closeness  = clamp(0.35*F + 0.25*R + 0.25*E + 0.15*B, 0.0, 1.0)
    - Trust      = clamp(0.45*P_fb + 0.35*N_clean + 0.20*B - T_pen, 0.0, 1.0)
                   T_pen = 0.15 if recent_tension else 0.0
    - Importance = clamp(0.58*A_priority + 0.42*R, 0.0, 1.0)    (role-free)
    - Confidence = min(0.50 + 0.03*n, 0.95)

Usage:
    # Run bulk_import_episodic.py first, then run this script:
    .venv/bin/python bulk_import_relationships.py

    # Dry-run locally using in-memory generated episodes (does NOT touch MongoDB):
    .venv/bin/python bulk_import_relationships.py --dry-run
"""

from __future__ import annotations

import argparse
import json
import os
import random
from collections import Counter, defaultdict
from datetime import datetime, timezone
from typing import Any

from pymongo import MongoClient

from bulk_import_episodic import CONTACTS, generate_bulk_episodes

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


PASSIVE_ACTIONS = {"do_nothing", "defer_notification"}
P_FB_FALLBACK = 0.50


# =============================================================================
# 1. ROLE-BASED ASSUMPTION PROFILES (FOR NON-EPISODIC FIELDS ONLY)
# =============================================================================

# Base profiles for fields that cannot be directly inferred from episodic memory:
# response time range (minutes), user initiation ratio range (U), tension probability,
# boundaries, and shared context templates.
ROLE_ASSUMPTIONS: dict[str, dict[str, Any]] = {
    "parent": {
        "resp_min_range": (3, 18),
        "u_init_range": (0.38, 0.58),
        "tension_prob": 0.05,
        "connections": ["Family", "Home"],
        "activities": ["Family calls", "Weekend visits", "Family dinners"],
        "interests": ["Family updates", "Health", "Festivals"],
        "boundaries": ["Always respond promptly to urgent family matters"],
        "sensitive_topics": ["Personal health concerns", "Family finances"],
        "restrictions": ["Never ignore repeated calls without follow-up"],
    },
    "sibling": {
        "resp_min_range": (5, 25),
        "u_init_range": (0.40, 0.62),
        "tension_prob": 0.08,
        "connections": ["Family", "Home"],
        "activities": ["Casual chats", "Movies", "Family events"],
        "interests": ["Music", "Travel", "Sports"],
        "boundaries": ["Respect quiet study and work hours unless urgent"],
        "sensitive_topics": ["Family disagreements"],
        "restrictions": ["Keep personal discussions private"],
    },
    "family": {
        "resp_min_range": (10, 40),
        "u_init_range": (0.32, 0.55),
        "tension_prob": 0.08,
        "connections": ["Extended family", "Home"],
        "activities": ["Family gatherings", "Holiday check-ins"],
        "interests": ["Family news", "Travel", "Traditions"],
        "boundaries": ["Prefer polite, respectful tone during calls"],
        "sensitive_topics": ["Personal career pressure", "Finances"],
        "restrictions": ["Avoid sharing private personal updates automatically"],
    },
    "close_friend": {
        "resp_min_range": (6, 22),
        "u_init_range": (0.40, 0.60),
        "tension_prob": 0.07,
        "connections": ["College", "Mutual friends"],
        "activities": ["Gaming", "Casual outings", "Weekend hangouts"],
        "interests": ["Technology", "Movies", "Music", "Food"],
        "boundaries": ["Prefers not to discuss highly personal matters in group chats"],
        "sensitive_topics": ["Personal family matters"],
        "restrictions": ["Avoid sharing private conversations without user approval"],
    },
    "manager": {
        "resp_min_range": (8, 30),
        "u_init_range": (0.30, 0.52),
        "tension_prob": 0.14,
        "connections": ["Workplace", "Engineering team"],
        "activities": ["1-on-1 syncs", "Project reviews", "Sprint planning"],
        "interests": ["System architecture", "Product delivery", "Career growth"],
        "boundaries": ["Keep work communication concise and professional"],
        "sensitive_topics": ["Compensation", "Performance reviews"],
        "restrictions": ["Never send external work replies without user confirmation"],
    },
    "professor": {
        "resp_min_range": (12, 42),
        "u_init_range": (0.35, 0.60),
        "tension_prob": 0.06,
        "connections": ["University", "Research lab"],
        "activities": ["Project advising", "Lab reviews", "Academic seminars"],
        "interests": ["Research", "AI systems", "Publications"],
        "boundaries": ["Maintain formal, respectful communication tone"],
        "sensitive_topics": ["Grades", "Evaluation feedback"],
        "restrictions": ["Avoid casual slang and confirm all formal replies"],
    },
    "coworker": {
        "resp_min_range": (18, 65),
        "u_init_range": (0.35, 0.65),
        "tension_prob": 0.12,
        "connections": ["Workplace", "Project team"],
        "activities": ["Standups", "Code reviews", "Team lunches"],
        "interests": ["Software engineering", "Productivity", "Tech news"],
        "boundaries": ["Defer non-urgent work pings outside working hours"],
        "sensitive_topics": ["Team politics", "Salaries"],
        "restrictions": ["Do not share confidential project details externally"],
    },
    "friend": {
        "resp_min_range": (20, 70),
        "u_init_range": (0.32, 0.68),
        "tension_prob": 0.09,
        "connections": ["College", "Social circle"],
        "activities": ["Group hangouts", "Events", "Casual chats"],
        "interests": ["Movies", "Travel", "Sports", "Food"],
        "boundaries": ["Minimize interruptions during work or study blocks"],
        "sensitive_topics": ["Personal finances"],
        "restrictions": ["Avoid automated generic carrier replies"],
    },
    "unknown": {
        "resp_min_range": (65, 120),
        "u_init_range": (0.05, 0.25),
        "tension_prob": 0.15,
        "connections": ["External"],
        "activities": [],
        "interests": [],
        "boundaries": ["Do not share personal information with unverified contacts"],
        "sensitive_topics": ["Personal details", "Financial information"],
        "restrictions": ["Require explicit user approval before any reply or callback"],
    },
}

# Preserve exact known contact metadata for PERSON_001..PERSON_005
KNOWN_IDENTITY_OVERRIDES: dict[str, dict[str, Any]] = {
    "PERSON_001": {
        "aliases": ["Rahul Sharma", "Bro"],
        "contact_identifiers": [
            {"platform": "phone", "value": "+91-9876543210"},
            {"platform": "email", "value": "rahul@example.com"},
        ],
    },
    "PERSON_002": {
        "aliases": ["Maa", "Mummy"],
        "contact_identifiers": [
            {"platform": "phone", "value": "+91-9811001122"},
            {"platform": "whatsapp", "value": "+91-9811001122"},
        ],
    },
    "PERSON_003": {
        "aliases": ["Dr. Sharma", "Sharma Sir"],
        "contact_identifiers": [
            {"platform": "email", "value": "prof.sharma@university.edu"},
            {"platform": "phone", "value": "+91-9815500999"},
        ],
    },
    "PERSON_004": {
        "aliases": ["Ananya Verma"],
        "contact_identifiers": [
            {"platform": "phone", "value": "+91-9876504321"},
            {"platform": "whatsapp", "value": "+91-9876504321"},
            {"platform": "email", "value": "ananya.v@example.com"},
        ],
    },
    "PERSON_005": {
        "aliases": ["Vikram Mehta"],
        "contact_identifiers": [
            {"platform": "email", "value": "vikram.mehta@company.com"},
            {"platform": "phone", "value": "+91-9820011223"},
        ],
    },
}


# =============================================================================
# 2. HELPERS & EPISODE INFERENCE
# =============================================================================

def clamp(val: float, low: float = 0.0, high: float = 1.0) -> float:
    return max(low, min(high, val))


def parse_ts(ts: Any) -> datetime | None:
    if not ts:
        return None
    try:
        dt = ts if isinstance(ts, datetime) else datetime.fromisoformat(str(ts).replace("Z", "+00:00"))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt
    except Exception:
        return None


def time_bucket(dt: datetime) -> str:
    hour = dt.hour
    if 5 <= hour < 12:
        return "morning"
    if 12 <= hour < 17:
        return "afternoon"
    if 17 <= hour < 22:
        return "evening"
    return "night"


def build_identity(contact: dict[str, str], idx: int) -> dict[str, Any]:
    pid = contact["id"]
    name = contact["name"]
    role = contact["role"]

    if pid in KNOWN_IDENTITY_OVERRIDES:
        ov = KNOWN_IDENTITY_OVERRIDES[pid]
        return {
            "name": name,
            "aliases": ov["aliases"],
            "role": role,
            "contact_identifiers": ov["contact_identifiers"],
        }

    slug = "".join(ch.lower() if ch.isalnum() else "." for ch in name).strip(".")
    while ".." in slug:
        slug = slug.replace("..", ".")
    phone = f"+91-98{idx:04d}{(1000 + idx * 37) % 10000:04d}"

    aliases = [name.split()[0]] if " " in name and not name.startswith(("Prof.", "Dr.", "Unknown")) else []
    identifiers = [{"platform": "phone", "value": phone}]

    if role in {"professor"}:
        identifiers.append({"platform": "email", "value": f"{slug}@university.edu"})
    elif role in {"manager", "coworker"}:
        identifiers.append({"platform": "email", "value": f"{slug}@company.com"})
    elif role != "unknown":
        identifiers.append({"platform": "whatsapp", "value": phone})
        identifiers.append({"platform": "email", "value": f"{slug}@example.com"})

    return {
        "name": name,
        "aliases": aliases,
        "role": role,
        "contact_identifiers": identifiers,
    }


def extract_episode_fields(ep: dict[str, Any]) -> tuple[str, str, str, str, str, str]:
    """Return (ep_id, subtype, activity, action_type, valence, trigger_summary)."""
    ep_id = str(ep.get("_id") or ep.get("episode_id") or "")
    ctx = ep.get("context_summary") or {}
    subtype = str(ctx.get("situation_subtype") or ep.get("situation_subtype") or "")
    activity = str(ctx.get("user_activity") or ep.get("activity") or "")
    trigger = str(ctx.get("trigger_summary") or "")

    dao = ep.get("decision_and_outcome") or {}
    action_type = str((dao.get("selected_action") or {}).get("action_type") or ep.get("chosen_action") or "")
    valence = str((dao.get("evaluation") or {}).get("emotional_valence") or ep.get("emotional_valence") or "neutral")
    return ep_id, subtype, activity, action_type, valence, trigger


def infer_communication_preferences(
    episodes: list[dict[str, Any]],
    confidence: float,
    evidence_ids: list[str],
    role: str,
) -> dict[str, Any]:
    channel_counts: Counter[str] = Counter()
    time_counts: Counter[str] = Counter()

    for ep in episodes:
        _, subtype, _, _, _, trigger = extract_episode_fields(ep)
        if subtype == "incoming_call":
            channel_counts["call"] += 1
        elif subtype == "incoming_message":
            if "sms" in trigger.lower():
                channel_counts["sms"] += 1
            else:
                channel_counts["whatsapp"] += 1
        elif subtype == "incoming_email":
            channel_counts["email"] += 1

        dt = parse_ts(ep.get("timestamp"))
        if dt:
            time_counts[time_bucket(dt)] += 1

    if channel_counts:
        preferred_channels = [ch for ch, _ in channel_counts.most_common(2)]
    else:
        preferred_channels = ["email", "call"] if role in {"professor", "manager"} else ["call", "whatsapp"]

    if time_counts:
        preferred_times = [tb for tb, _ in time_counts.most_common(2)]
    else:
        preferred_times = ["afternoon", "evening"]

    return {
        "preferred_channels": preferred_channels,
        "preferred_contact_times": preferred_times,
        "source": "inferred",
        "confidence": confidence,
        "evidence_ids": evidence_ids,
    }


def infer_behavioral_patterns(
    episodes: list[dict[str, Any]],
    confidence: float,
    avg_resp_min: int,
    observed_since: str,
    now_str: str,
) -> dict[str, Any]:
    action_counts: Counter[str] = Counter()
    subtype_counts: Counter[str] = Counter()
    action_ev: dict[str, list[str]] = defaultdict(list)
    subtype_ev: dict[str, list[str]] = defaultdict(list)

    for ep in episodes:
        ep_id, subtype, _, action_type, _, _ = extract_episode_fields(ep)
        if action_type:
            action_counts[action_type] += 1
            if len(action_ev[action_type]) < 5:
                action_ev[action_type].append(ep_id)
        if subtype:
            subtype_counts[subtype] += 1
            if len(subtype_ev[subtype]) < 5:
                subtype_ev[subtype].append(ep_id)

    total = max(1, len(episodes))
    action_pattern_names = {
        "answer_call": "usually_answers_calls",
        "send_message": "reassures_with_follow_up_message",
        "silence_call": "silences_calls_during_focus_blocks",
        "send_watch_notification": "checks_discreet_watch_alerts",
        "draft_reply": "prepares_draft_replies_for_approval",
        "defer_notification": "defers_non_urgent_notifications",
        "add_calendar_reminder": "tracks_deadlines_on_calendar",
        "summarize_email": "reviews_concise_email_summaries",
    }

    user_behavior: list[dict[str, Any]] = []
    for act, cnt in action_counts.most_common(3):
        ratio = cnt / total
        freq = "frequent" if ratio >= 0.25 else "occasional"
        user_behavior.append({
            "pattern": action_pattern_names.get(act, f"prefers_{act}"),
            "frequency": freq,
            "confidence": confidence,
            "source": "inferred",
            "evidence_ids": action_ev[act],
        })

    if avg_resp_min <= 20:
        user_behavior.append({
            "pattern": "replies_to_messages_promptly",
            "frequency": "frequent",
            "confidence": confidence,
            "source": "inferred",
            "evidence_ids": [str(ep.get("_id")) for ep in episodes[-3:]],
        })

    subtype_pattern_names = {
        "incoming_call": "initiates_voice_calls",
        "incoming_message": "sends_frequent_chat_messages",
        "incoming_email": "communicates_via_email_updates",
        "upcoming_conflict": "schedules_calendar_meetings",
        "payment_notification": "sends_payment_or_split_requests",
    }
    other_behavior: list[dict[str, Any]] = []
    for sub, cnt in subtype_counts.most_common(2):
        if sub in subtype_pattern_names:
            ratio = cnt / total
            other_behavior.append({
                "pattern": subtype_pattern_names[sub],
                "frequency": "frequent" if ratio >= 0.25 else "occasional",
                "confidence": confidence,
                "source": "inferred",
                "evidence_ids": subtype_ev[sub],
            })

    return {
        "user_behavior": user_behavior,
        "other_person_behavior": other_behavior,
        "observed_since": observed_since,
        "updated_at": now_str,
    }


def infer_shared_events(episodes: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Pick up to 3 notable recent episodes for shared_context.significant_shared_events."""
    selected = episodes[-3:] if episodes else []
    events = []
    for ep in selected:
        ep_id, subtype, _, _, valence, trigger = extract_episode_fields(ep)
        events.append({
            "event_id": ep_id,
            "event_type": subtype or "interaction",
            "description": trigger or f"Historical {subtype} interaction",
            "impact_on_relationship": valence,
            "timestamp": str(ep.get("timestamp", "")),
        })
    return events


# =============================================================================
# 3. CORE RELATIONSHIP BUILDER (EXACT BULK-IMPORT FORMULAS)
# =============================================================================

def build_relationship_documents(
    episodes: list[dict[str, Any]],
    user_id: str = "USER_001",
    seed: int = 42,
) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    now_str = datetime.now(timezone.utc).replace(microsecond=0).isoformat()

    # Group episodes by entity_id and sort chronologically
    eps_by_person: dict[str, list[dict[str, Any]]] = defaultdict(list)
    all_dts: list[datetime] = []
    for ep in episodes:
        dt = parse_ts(ep.get("timestamp"))
        if dt:
            all_dts.append(dt)
        for pid in ep.get("entities_involved", []):
            eps_by_person[str(pid)].append(ep)

    for pid in eps_by_person:
        eps_by_person[pid].sort(key=lambda e: str(e.get("timestamp", "")))

    if all_dts:
        span_days = max(7, int(round((max(all_dts) - min(all_dts)).total_seconds() / 86400.0)))
        global_earliest = min(all_dts)
    else:
        span_days = 30
        global_earliest = datetime.now(timezone.utc)

    docs: list[dict[str, Any]] = []

    for idx, contact in enumerate(CONTACTS, start=1):
        pid = contact["id"]
        role = contact["role"]
        assumptions = ROLE_ASSUMPTIONS.get(role, ROLE_ASSUMPTIONS["unknown"])
        person_eps = eps_by_person.get(pid, [])
        n = len(person_eps)

        # -----------------------------------------------------------------
        # A. Interaction Counts from Episodic_Memory + Synthesized R, U/O
        # -----------------------------------------------------------------
        calls_count = 0
        messages_count = 0
        meetings_count = 0
        pos_count = 0
        non_neg_count = 0
        active_count = 0

        for ep in person_eps:
            _, subtype, _, action_type, valence, _ = extract_episode_fields(ep)
            if subtype == "incoming_call":
                calls_count += 1
            elif subtype in {"incoming_message", "incoming_email"}:
                messages_count += 1
            elif subtype == "upcoming_conflict":
                meetings_count += 1

            if valence == "positive":
                pos_count += 1
            if valence != "negative":
                non_neg_count += 1
            if action_type and action_type not in PASSIVE_ACTIONS:
                active_count += 1

        total_interactions = calls_count + messages_count + meetings_count
        if total_interactions == 0:
            total_interactions = n

        weeks = max(span_days / 7.0, 1.0)
        avg_interactions_per_week = round(total_interactions / weeks, 2)

        # Synthesize response time, initiation ratios, and recent_tension realistically
        resp_low, resp_high = assumptions["resp_min_range"]
        avg_response_time_minutes = rng.randint(resp_low, resp_high)

        u_low, u_high = assumptions["u_init_range"]
        u_ratio = round(rng.uniform(u_low, u_high), 2)
        o_ratio = round(1.0 - u_ratio, 2)

        recent_tension = rng.random() < assumptions["tension_prob"]

        # -----------------------------------------------------------------
        # B. Exact Bulk-Import Initialization Formulas
        # -----------------------------------------------------------------
        # 1. Interaction Factors
        F = min(avg_interactions_per_week / 10.0, 1.0)
        R = 1.0 - min(avg_response_time_minutes / 120.0, 1.0)
        B = clamp(1.0 - abs(u_ratio - o_ratio), 0.0, 1.0)

        # 2. Episodic Signals
        if n > 0:
            E = pos_count / n
            N_clean = non_neg_count / n
            A_priority = active_count / n
        else:
            E = 0.5
            N_clean = 0.5
            A_priority = 0.5
        P_fb = P_FB_FALLBACK  # 0.50 fallback for bulk import

        # 3. Initial Relationship Scores (Clamped to [0.0, 1.0], no EMA, no W_role)
        T_pen = 0.15 if recent_tension else 0.0
        closeness = round(clamp(0.35 * F + 0.25 * R + 0.25 * E + 0.15 * B, 0.0, 1.0), 4)
        trust = round(clamp(0.45 * P_fb + 0.35 * N_clean + 0.20 * B - T_pen, 0.0, 1.0), 4)
        importance = round(clamp(0.58 * A_priority + 0.42 * R, 0.0, 1.0), 4)

        # 4. Initial Confidence: min(0.50 + 0.03 * n, 0.95)
        confidence = round(min(0.50 + 0.03 * n, 0.95), 4)

        # Evidence IDs & timestamps from actual episodes
        evidence_ids = [str(ep.get("_id")) for ep in person_eps[-5:]]
        last_interaction_at = str(person_eps[-1]["timestamp"]) if person_eps else now_str
        first_dt = parse_ts(person_eps[0]["timestamp"]) if person_eps else global_earliest
        observed_since = (first_dt or global_earliest).strftime("%Y-%m-%d")
        created_at = (first_dt or global_earliest).replace(microsecond=0).isoformat()

        # Derive tie_state qualitative descriptors from computed signals
        if recent_tension:
            current_status = "strained"
            trend = "declining"
        elif E >= 0.40 and closeness >= 0.65:
            current_status = "active_positive"
            trend = "strengthening" if E >= 0.50 else "stable"
        elif closeness >= 0.45:
            current_status = "active_neutral"
            trend = "stable"
        else:
            current_status = "low_engagement"
            trend = "stable"

        if B >= 0.70:
            support_balance = "mutual"
        elif u_ratio > o_ratio:
            support_balance = "user_driven"
        else:
            support_balance = "other_driven"

        rel_id = f"REL_{user_id.replace('_', '')}_{pid.replace('_', '')}"

        doc = {
            "_id": rel_id,
            "user_id": user_id,
            "person_id": pid,
            "identity": build_identity(contact, idx),
            "scores": {
                "closeness": {
                    "value": closeness,
                    "source": "inferred",
                    "confidence": confidence,
                    "updated_at": now_str,
                    "evidence_ids": evidence_ids,
                },
                "trust": {
                    "value": trust,
                    "source": "inferred",
                    "confidence": confidence,
                    "updated_at": now_str,
                    "evidence_ids": evidence_ids,
                },
                "importance": {
                    "value": importance,
                    "source": "inferred",
                    "confidence": confidence,
                    "updated_at": now_str,
                    "evidence_ids": evidence_ids,
                },
            },
            "tie_state": {
                "current_status": current_status,
                "recent_tension": recent_tension,
                "relationship_trend": trend,
                "support_balance": support_balance,
                "interaction_reciprocity": round(B, 4),
                "last_interaction_at": last_interaction_at,
                "source": "inferred",
                "confidence": confidence,
                "evidence_ids": evidence_ids,
            },
            "interaction_stats": {
                "total_interactions": total_interactions,
                "calls_count": calls_count,
                "messages_count": messages_count,
                "meetings_count": meetings_count,
                "average_interactions_per_week": avg_interactions_per_week,
                "average_response_time_minutes": avg_response_time_minutes,
                "user_initiation_ratio": u_ratio,
                "other_person_initiation_ratio": o_ratio,
                "calculation_period_days": span_days,
                "updated_at": now_str,
            },
            "communication_preferences": infer_communication_preferences(
                person_eps, confidence, evidence_ids, role
            ),
            "behavioral_patterns": infer_behavioral_patterns(
                person_eps, confidence, avg_response_time_minutes, observed_since, now_str
            ),
            "relationship_boundaries": {
                "known_boundaries": assumptions["boundaries"],
                "sensitive_topics": assumptions["sensitive_topics"],
                "interaction_restrictions": assumptions["restrictions"],
                "source": "inferred",
                "confidence": confidence,
                "evidence_ids": evidence_ids,
            },
            "shared_context": {
                "known_connections": assumptions["connections"],
                "shared_activities": assumptions["activities"],
                "common_interests": assumptions["interests"],
                "significant_shared_events": infer_shared_events(person_eps),
            },
            "score_history": None,
            "metadata": {
                "created_at": created_at,
                "updated_at": now_str,
                "last_verified_at": None,
                "schema_version": "2.0",
            },
        }
        docs.append(doc)

    return docs


# =============================================================================
# 4. MONGODB EXECUTION & CLI
# =============================================================================

def print_summary(docs: list[dict[str, Any]]) -> None:
    roles = Counter(d["identity"]["role"] for d in docs)
    closeness_vals = [d["scores"]["closeness"]["value"] for d in docs]
    trust_vals = [d["scores"]["trust"]["value"] for d in docs]
    imp_vals = [d["scores"]["importance"]["value"] for d in docs]
    tensions = sum(1 for d in docs if d["tie_state"]["recent_tension"])

    print("\n=== Relationship_Memory Bulk Initialization Summary ===")
    print(f"Total documents:   {len(docs)}")
    print(f"ID range:          {docs[0]['_id']} -> {docs[-1]['_id']}")
    print(f"Roles:             {dict(roles)}")
    print(f"Closeness range:   {min(closeness_vals):.4f} .. {max(closeness_vals):.4f} (avg {sum(closeness_vals)/len(docs):.4f})")
    print(f"Trust range:       {min(trust_vals):.4f} .. {max(trust_vals):.4f} (avg {sum(trust_vals)/len(docs):.4f})")
    print(f"Importance range:  {min(imp_vals):.4f} .. {max(imp_vals):.4f} (avg {sum(imp_vals)/len(docs):.4f})")
    print(f"Recent tension:    {tensions} / {len(docs)}")
    print("\nSample document (PERSON_001):")
    print(json.dumps(docs[0], indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Delete existing Relationship_Memory docs and initialize 90 contacts from Episodic_Memory."
    )
    parser.add_argument("--user-id", default="USER_001", help="User ID (default: USER_001)")
    parser.add_argument("--db", default=os.getenv("MONGODB_DB", "PersonaMemory"), help="MongoDB database name")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for synthesized log stats")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Simulate locally using in-memory generated episodes without touching MongoDB",
    )
    args = parser.parse_args()

    if args.dry_run:
        print("[Dry Run] Generating 10,000 in-memory bulk episodes to test formulas...")
        episodes = generate_bulk_episodes(count=10000, user_id=args.user_id, seed=args.seed)
        rel_docs = build_relationship_documents(episodes, user_id=args.user_id, seed=args.seed)
        print_summary(rel_docs)
        print("\n[Dry Run] Skipped MongoDB delete/insert.")
        return

    uri = os.getenv("MONGODB_URI", "")
    if not uri:
        raise SystemExit("ERROR: MONGODB_URI not found in environment or .env file.")

    kwargs: dict[str, Any] = {"serverSelectionTimeoutMS": 10000}
    if CA_FILE:
        kwargs["tlsCAFile"] = CA_FILE

    client = MongoClient(uri, **kwargs)
    try:
        db = client[args.db]
        ep_col = db["Episodic_Memory"]
        rel_col = db["Relationship_Memory"]

        print(f"Loading episodes from {args.db}.Episodic_Memory for user_id={args.user_id}...")
        episodes = list(ep_col.find({"$or": [{"user_id": args.user_id}, {"user_id": None}]}))
        print(f"Loaded {len(episodes)} episodic memory documents.")

        rel_docs = build_relationship_documents(episodes, user_id=args.user_id, seed=args.seed)

        deleted = rel_col.delete_many({}).deleted_count
        print(f"Deleted {deleted} existing documents from {args.db}.Relationship_Memory.")

        res = rel_col.insert_many(rel_docs, ordered=True)
        print(f"Inserted {len(res.inserted_ids)} documents into {args.db}.Relationship_Memory.")

        rel_col.create_index("user_id")
        rel_col.create_index("person_id")

        print_summary(rel_docs)
    finally:
        client.close()


if __name__ == "__main__":
    main()
