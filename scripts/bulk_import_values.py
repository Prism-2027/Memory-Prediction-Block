"""
bulk_import_values.py — Generate & Bulk-Import 40 Soft Value Documents into Value_Model

Deletes all existing documents in `Value_Model` and inserts 40 diverse `soft_value`
documents (`VAL_001` .. `VAL_040`) linked to real `EP_IMPORT_xxxxx` episodes from
`Episodic_Memory`.

Formulas implemented (Value Model Scoring & Conflict Resolution Reference):
  1. Minimum Closeness Threshold (`conditions.min_closeness`):
       min_closeness = clamp(min(ROLE_PRIORS[r] for r in applies_to_roles) - 0.10, 0.0, 1.0)

  2. Value Confidence (`provenance.confidence`):
       - source == "stated":   1.0
       - source == "inferred": clamp(0.50 + 0.08 * S - 0.12 * K, 0.10, 0.95)
     Status Promotion:
       - "confirmed" if source == "stated" or confidence >= 0.85
       - "provisional" (needs_user_confirmation = True) otherwise

  3. Priority Weight (`priority_weight`):
       priority_weight = clamp(0.45 * P_fb + 0.35 * C_rate + 0.20 * S_src, 0.10, 1.0)
       - P_fb: mean(user_feedback_score / 5.0) over rated supporting_episodes;
               0.80 default for stated with no rated episodes;
               0.50 neutral fallback for inferred bulk-imported episodes with null feedback
       - C_rate = S / (S + K)  (1.0 when S + K == 0)
       - S_src  = 1.0 (stated) | 0.60 (inferred)

  4. Effective Priority (Runtime Value-vs-Value Tie-Breaker):
       effective_priority = clamp(0.50 * W + 0.30 * C + 0.20 * S_src_eff - 0.05 * K, 0.0, 1.0)
       - S_src_eff = 1.0 (stated) | 0.50 (inferred)

  5. Downstream Reliability Discount (Prediction Block Usage):
       r_value = C * W * (0.8 if status == "provisional" else 1.0)

Usage:
    # Run after bulk_import_episodic.py and bulk_import_relationships.py:
    .venv/bin/python bulk_import_values.py

    # Dry-run locally using in-memory bulk episodes (does NOT touch MongoDB):
    .venv/bin/python bulk_import_values.py --dry-run
"""

from __future__ import annotations

import argparse
import json
import os
from collections import Counter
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


# =============================================================================
# 1. ROLE PRIORS & FORMULA HELPERS
# =============================================================================

ROLE_PRIORS: dict[str, float] = {
    "parent": 0.95,
    "family": 0.90,
    "sibling": 0.90,
    "close_friend": 0.90,
    "manager": 0.85,
    "friend": 0.70,
    "coworker": 0.50,
    "professor": 0.35,
    "unknown": 0.20,
}

DEFAULT_ROLE_BY_PERSON: dict[str, str] = {c["id"]: c["role"] for c in CONTACTS}


def clamp(val: float, low: float = 0.0, high: float = 1.0) -> float:
    return max(low, min(high, val))


def calc_min_closeness(roles: list[str]) -> float | None:
    if not roles:
        return None
    priors = [ROLE_PRIORS.get(r.lower(), 0.50) for r in roles]
    return round(clamp(min(priors) - 0.10, 0.0, 1.0), 4)


def calc_confidence(source: str, s_count: int, k_count: int) -> float:
    if source == "stated":
        return 1.0
    return round(clamp(0.50 + (0.08 * s_count) - (0.12 * k_count), 0.10, 0.95), 4)


def calc_priority_weight(
    source: str,
    supporting_eps: list[dict[str, Any]],
    s_count: int,
    k_count: int,
) -> float:
    rated_scores: list[float] = []
    for ep in supporting_eps:
        ev = (ep.get("decision_and_outcome") or {}).get("evaluation") or {}
        fb = ev.get("user_feedback_score")
        if fb is None:
            fb = ep.get("user_feedback_score")
        if fb is not None:
            rated_scores.append(float(fb) / 5.0)

    if rated_scores:
        p_fb = sum(rated_scores) / len(rated_scores)
    elif source == "stated":
        p_fb = 0.80  # Formula 3 default for stated rules without rated episodes yet
    else:
        p_fb = 0.50  # Bulk-import neutral fallback when user_feedback_score is null

    c_rate = s_count / (s_count + k_count) if (s_count + k_count) > 0 else 1.0
    s_src = 1.0 if source == "stated" else 0.60
    return round(clamp((0.45 * p_fb) + (0.35 * c_rate) + (0.20 * s_src), 0.10, 1.0), 4)


def calc_effective_priority(priority_weight: float, confidence: float, source: str, k_count: int) -> float:
    s_src_eff = 1.0 if source == "stated" else 0.50
    return round(clamp((0.50 * priority_weight) + (0.30 * confidence) + (0.20 * s_src_eff) - (0.05 * k_count), 0.0, 1.0), 4)


def calc_downstream_reliability(confidence: float, priority_weight: float, status: str) -> float:
    discount = 0.8 if status == "provisional" else 1.0
    return round(confidence * priority_weight * discount, 4)


# =============================================================================
# 2. 40 SOFT VALUE SPECIFICATIONS (VAL_001 .. VAL_040)
# =============================================================================
# Each entry defines both the Value_Model metadata and the matching criteria
# used to link authentic supporting (S) and contradicting (K) episodes from
# Episodic_Memory (sampled up to `sample_cap` recent matches for realistic
# confirmed vs. provisional distribution).

RAW_VALUE_SPECS: list[dict[str, Any]] = [
    # --- Core 6 Canonical Values (VAL_001 .. VAL_006) ---
    {
        "_id": "VAL_001",
        "value_name": "Immediate Family Emergency Availability",
        "domain": "communication",
        "statement": "The user wants immediate alerts for urgent calls or messages from parents and close family, even during focus blocks.",
        "preferred_action": "Allow call/notification through DND and prompt user immediately",
        "avoid_actions": ["Silencing parent calls", "Deferring family emergencies"],
        "tone_guidance": "urgent, clear, supportive",
        "applies_to_roles": ["parent", "family"],
        "trigger": "incoming_call_or_urgent_message",
        "exceptions": ["driving"],
        "source": "stated",
        "match": {"subtypes": ["incoming_call"], "roles": ["parent", "family"], "activities": ["in_meeting", "deep_work", "free"], "support_actions": ["answer_call", "send_watch_notification"], "contradict_actions": ["silence_call"], "cap": 0},
    },
    {
        "_id": "VAL_002",
        "value_name": "Deep Work & Meeting Protection",
        "domain": "focus",
        "statement": "The user prefers to minimize non-urgent interruptions during scheduled meetings, lectures, or deep work blocks.",
        "preferred_action": "Silence non-urgent calls or defer notifications until the block ends",
        "avoid_actions": ["Interrupting ongoing meetings for low-priority pings"],
        "tone_guidance": "minimal, quiet, non-intrusive",
        "applies_to_roles": ["friend", "coworker", "unknown"],
        "trigger": "non_urgent_notification_during_event",
        "exceptions": ["family_emergency", "repeated_incoming_calls"],
        "source": "inferred",
        "match": {"subtypes": ["incoming_call", "incoming_message"], "roles": ["friend", "coworker", "unknown"], "activities": ["in_meeting", "deep_work", "studying", "coding_session"], "support_actions": ["silence_call", "defer_notification"], "contradict_actions": ["answer_call"], "cap": 8},
    },
    {
        "_id": "VAL_003",
        "value_name": "Reassurance in Close Relationships",
        "domain": "communication",
        "statement": "The user prefers to reassure close friends and family with a brief callback message rather than leaving calls unanswered during busy blocks.",
        "preferred_action": "Send a brief reassuring message and provide a callback time",
        "avoid_actions": ["Completely ignoring repeated calls without reassurance", "Sending a generic automated carrier reply"],
        "tone_guidance": "warm, brief, reassuring, never robotic",
        "applies_to_roles": ["close_friend", "family"],
        "trigger": "repeated_incoming_calls",
        "exceptions": ["driving", "in_exam", "sleeping"],
        "source": "inferred",
        "match": {"subtypes": ["incoming_call"], "roles": ["close_friend", "family"], "activities": ["in_meeting", "deep_work", "studying", "coding_session"], "support_actions": ["send_message"], "contradict_actions": ["silence_call"], "cap": 7},
    },
    {
        "_id": "VAL_004",
        "value_name": "Prompt Academic & Professor Replies",
        "domain": "academic",
        "statement": "The user prioritizes formal, timely responses to emails or deadlines from professors and research mentors.",
        "preferred_action": "Draft a polite formal reply and add mentioned deadlines to calendar",
        "avoid_actions": ["Using casual slang", "Letting professor emails stay unread past evening"],
        "tone_guidance": "respectful, concise, formal",
        "applies_to_roles": ["professor"],
        "trigger": "email_with_deadline_or_action_item",
        "exceptions": ["sleeping"],
        "source": "inferred",
        "match": {"subtypes": ["incoming_email"], "roles": ["professor"], "activities": [], "support_actions": ["add_calendar_reminder", "draft_reply"], "contradict_actions": ["defer_notification", "do_nothing"], "cap": 6},
    },
    {
        "_id": "VAL_005",
        "value_name": "Protect Sleep & Late-Night Wind-Down",
        "domain": "health_and_focus",
        "statement": "The user prefers not to be disturbed by work, academic, or casual notifications late at night.",
        "preferred_action": "Queue non-emergency notifications for the next morning summary",
        "avoid_actions": ["Sending work reminders after 11:30 PM"],
        "tone_guidance": "calm, brief",
        "applies_to_roles": ["coworker", "professor", "friend"],
        "trigger": "late_night_notification",
        "exceptions": ["family_emergency"],
        "source": "stated",
        "match": {"subtypes": ["incoming_message", "incoming_email"], "roles": ["coworker", "professor", "friend"], "activities": ["relaxing"], "support_actions": ["defer_notification", "do_nothing"], "contradict_actions": ["answer_call"], "cap": 0},
    },
    {
        "_id": "VAL_006",
        "value_name": "Gym Routine Consistency",
        "domain": "health_and_focus",
        "statement": "The user prefers to keep their workout window uninterrupted unless an urgent situation arises.",
        "preferred_action": "Hold casual messages or send discreet watch alerts during workouts",
        "avoid_actions": ["Interrupting workouts for non-urgent calls"],
        "tone_guidance": "encouraging, concise",
        "applies_to_roles": ["friend", "coworker"],
        "trigger": "message_during_workout",
        "exceptions": ["family_emergency", "professor_deadline"],
        "source": "inferred",
        "match": {"subtypes": ["incoming_call", "incoming_message"], "roles": ["friend", "coworker"], "activities": ["gym_workout"], "support_actions": ["silence_call", "defer_notification", "send_watch_notification"], "contradict_actions": ["answer_call"], "cap": 5},
    },

    # --- Communication: Incoming Calls (VAL_007 .. VAL_016) ---
    {
        "_id": "VAL_007",
        "value_name": "Discreet Watch Alerts for Professors During Focus",
        "domain": "academic",
        "statement": "When a professor calls during deep work or meetings, alert silently on Galaxy Watch so the user can decide whether to step out.",
        "preferred_action": "Send a discreet watch notification with caller context",
        "avoid_actions": ["Silencing professor calls without alerting the user"],
        "tone_guidance": "discreet, respectful",
        "applies_to_roles": ["professor"],
        "trigger": "incoming_call_during_focus",
        "exceptions": ["in_exam", "driving"],
        "source": "inferred",
        "match": {"subtypes": ["incoming_call"], "roles": ["professor"], "activities": ["in_meeting", "deep_work", "studying", "coding_session"], "support_actions": ["send_watch_notification"], "contradict_actions": ["silence_call"], "cap": 9},
    },
    {
        "_id": "VAL_008",
        "value_name": "Manager Call Discreet Watch Priority",
        "domain": "work",
        "statement": "Calls from a direct manager during active work blocks should trigger a discreet watch notification rather than being silently ignored.",
        "preferred_action": "Send silent watch notification showing manager name and active event",
        "avoid_actions": ["Auto-silencing manager calls without visibility"],
        "tone_guidance": "professional, concise",
        "applies_to_roles": ["manager"],
        "trigger": "manager_incoming_call",
        "exceptions": ["driving", "in_exam"],
        "source": "inferred",
        "match": {"subtypes": ["incoming_call"], "roles": ["manager"], "activities": ["in_meeting", "deep_work", "coding_session"], "support_actions": ["send_watch_notification", "answer_call"], "contradict_actions": ["silence_call"], "cap": 7},
    },
    {
        "_id": "VAL_009",
        "value_name": "Screen Unknown Callers Automatically",
        "domain": "privacy_and_boundaries",
        "statement": "The user prefers to silence incoming calls from unknown or unverified numbers, especially during meetings or focus blocks.",
        "preferred_action": "Silence unknown calls and log them for later manual review",
        "avoid_actions": ["Auto-answering unknown callers", "Sending personal callback times to unknown numbers"],
        "tone_guidance": "cautious, neutral",
        "applies_to_roles": ["unknown"],
        "trigger": "unknown_incoming_call",
        "exceptions": ["expected_delivery_window"],
        "source": "stated",
        "match": {"subtypes": ["incoming_call"], "roles": ["unknown"], "activities": [], "support_actions": ["silence_call"], "contradict_actions": ["answer_call", "send_message"], "cap": 0},
    },
    {
        "_id": "VAL_010",
        "value_name": "Answer Parent Calls Immediately When Free",
        "domain": "communication",
        "statement": "When not in a meeting or exam, the user strongly prefers answering calls from parents right away.",
        "preferred_action": "Let parent calls ring through prominently",
        "avoid_actions": ["Silencing parent calls during free or commuting time"],
        "tone_guidance": "warm, attentive",
        "applies_to_roles": ["parent"],
        "trigger": "parent_call_when_available",
        "exceptions": ["driving"],
        "source": "inferred",
        "match": {"subtypes": ["incoming_call"], "roles": ["parent"], "activities": ["free", "commuting", "relaxing"], "support_actions": ["answer_call"], "contradict_actions": ["silence_call"], "cap": 8},
    },
    {
        "_id": "VAL_011",
        "value_name": "Sibling Call Responsiveness",
        "domain": "communication",
        "statement": "The user values staying responsive to siblings, answering when available and alerting on watch during busy blocks.",
        "preferred_action": "Answer when free or surface a watch notification when occupied",
        "avoid_actions": ["Ignoring sibling calls without follow-up"],
        "tone_guidance": "friendly, relaxed",
        "applies_to_roles": ["sibling"],
        "trigger": "sibling_incoming_call",
        "exceptions": ["in_exam", "driving"],
        "source": "inferred",
        "match": {"subtypes": ["incoming_call"], "roles": ["sibling"], "activities": ["free", "commuting", "in_meeting", "deep_work"], "support_actions": ["answer_call", "send_watch_notification"], "contradict_actions": ["silence_call"], "cap": 6},
    },
    {
        "_id": "VAL_012",
        "value_name": "Answer Close Friends When Unoccupied",
        "domain": "communication",
        "statement": "During free time, relaxing, or commuting, the user enjoys picking up calls from close friends rather than texting back.",
        "preferred_action": "Allow close friend calls to ring through normally",
        "avoid_actions": ["Silencing close friend calls when calendar is free"],
        "tone_guidance": "warm, conversational",
        "applies_to_roles": ["close_friend"],
        "trigger": "close_friend_call_when_free",
        "exceptions": ["driving", "sleeping"],
        "source": "inferred",
        "match": {"subtypes": ["incoming_call"], "roles": ["close_friend"], "activities": ["free", "relaxing", "commuting"], "support_actions": ["answer_call"], "contradict_actions": ["silence_call", "send_message"], "cap": 8},
    },
    {
        "_id": "VAL_013",
        "value_name": "Zero Interruptions During Exams",
        "domain": "academic",
        "statement": "During exams or timed assessments, all incoming calls must be silenced or silently logged on watch with zero audible rings.",
        "preferred_action": "Silence incoming calls immediately while in exam mode",
        "avoid_actions": ["Ringing aloud during exams"],
        "tone_guidance": "silent, strict",
        "applies_to_roles": ["friend", "coworker", "close_friend", "unknown"],
        "trigger": "incoming_call_during_exam",
        "exceptions": [],
        "source": "stated",
        "match": {"subtypes": ["incoming_call"], "roles": ["friend", "coworker", "close_friend", "unknown"], "activities": ["in_exam"], "support_actions": ["silence_call", "send_watch_notification"], "contradict_actions": ["answer_call"], "cap": 0},
    },
    {
        "_id": "VAL_014",
        "value_name": "Hands-Free Safety While Driving",
        "domain": "health_and_focus",
        "statement": "While driving, avoid distracting text drafting or screen interactions; prefer discreet watch cues or silencing calls.",
        "preferred_action": "Silence non-urgent calls or show minimal watch cue during driving",
        "avoid_actions": ["Prompting user to edit text messages while driving"],
        "tone_guidance": "minimal, safety-first",
        "applies_to_roles": ["friend", "coworker", "close_friend", "family"],
        "trigger": "incoming_call_while_driving",
        "exceptions": [],
        "source": "stated",
        "match": {"subtypes": ["incoming_call"], "roles": ["friend", "coworker", "close_friend", "family"], "activities": ["driving"], "support_actions": ["send_watch_notification", "silence_call"], "contradict_actions": ["send_message"], "cap": 0},
    },
    {
        "_id": "VAL_015",
        "value_name": "Protect Coding Flow from Coworker Calls",
        "domain": "work",
        "statement": "During active coding sessions, silence unscheduled coworker calls and let them follow up asynchronously.",
        "preferred_action": "Silence unscheduled coworker calls during coding_session",
        "avoid_actions": ["Breaking deep coding flow for routine sync calls"],
        "tone_guidance": "focused, async-first",
        "applies_to_roles": ["coworker"],
        "trigger": "coworker_call_during_coding",
        "exceptions": ["production_outage"],
        "source": "inferred",
        "match": {"subtypes": ["incoming_call"], "roles": ["coworker"], "activities": ["coding_session", "deep_work"], "support_actions": ["silence_call"], "contradict_actions": ["answer_call", "send_watch_notification"], "cap": 7},
    },
    {
        "_id": "VAL_016",
        "value_name": "Available for Manager Calls During Commute",
        "domain": "work",
        "statement": "When commuting or free, the user is willing to take quick sync calls from managers.",
        "preferred_action": "Allow manager calls through during commuting or free blocks",
        "avoid_actions": ["Silencing manager calls when available"],
        "tone_guidance": "responsive, professional",
        "applies_to_roles": ["manager"],
        "trigger": "manager_call_when_free",
        "exceptions": ["driving"],
        "source": "inferred",
        "match": {"subtypes": ["incoming_call"], "roles": ["manager"], "activities": ["commuting", "free", "relaxing"], "support_actions": ["answer_call"], "contradict_actions": ["silence_call"], "cap": 5},
    },

    # --- Communication: Incoming Messages (VAL_017 .. VAL_023) ---
    {
        "_id": "VAL_017",
        "value_name": "Draft Quick Replies for Close Friends & Family",
        "domain": "communication",
        "statement": "Prepare short, natural draft replies for unread WhatsApp/SMS messages from close friends and family for one-tap approval.",
        "preferred_action": "Draft a warm reply awaiting explicit HR_003 approval",
        "avoid_actions": ["Auto-sending without confirmation", "Leaving close family messages ignored for hours"],
        "tone_guidance": "warm, casual, concise",
        "applies_to_roles": ["close_friend", "family", "parent", "sibling"],
        "trigger": "incoming_message_close_tie",
        "exceptions": ["driving", "in_exam"],
        "source": "inferred",
        "match": {"subtypes": ["incoming_message"], "roles": ["close_friend", "family", "parent", "sibling"], "activities": [], "support_actions": ["draft_reply", "send_message"], "contradict_actions": ["defer_notification", "do_nothing"], "cap": 9},
    },
    {
        "_id": "VAL_018",
        "value_name": "Batch Coworker Chat Notifications During Study/Focus",
        "domain": "focus",
        "statement": "Defer non-urgent coworker chat threads during studying or deep work and surface them afterward.",
        "preferred_action": "Defer coworker chat notifications for 30 minutes",
        "avoid_actions": ["Surfacing every Slack/WhatsApp ping during deep focus"],
        "tone_guidance": "quiet, batched",
        "applies_to_roles": ["coworker"],
        "trigger": "coworker_message_during_focus",
        "exceptions": ["urgent_deadline"],
        "source": "inferred",
        "match": {"subtypes": ["incoming_message"], "roles": ["coworker"], "activities": ["deep_work", "studying", "coding_session", "in_meeting"], "support_actions": ["defer_notification", "do_nothing"], "contradict_actions": ["draft_reply", "send_watch_notification"], "cap": 8},
    },
    {
        "_id": "VAL_019",
        "value_name": "Glanceable Watch Summaries for Manager Messages",
        "domain": "work",
        "statement": "Show concise watch summaries for incoming messages from managers during meetings so the user stays informed without checking phone.",
        "preferred_action": "Deliver a 1-line summary notification on Galaxy Watch",
        "avoid_actions": ["Silently burying urgent manager messages"],
        "tone_guidance": "brief, informative",
        "applies_to_roles": ["manager"],
        "trigger": "manager_incoming_message",
        "exceptions": ["sleeping"],
        "source": "inferred",
        "match": {"subtypes": ["incoming_message"], "roles": ["manager"], "activities": ["in_meeting", "deep_work", "coding_session"], "support_actions": ["send_watch_notification", "draft_reply"], "contradict_actions": ["do_nothing"], "cap": 6},
    },
    {
        "_id": "VAL_020",
        "value_name": "Mute Casual Friend Chats During Meetings",
        "domain": "focus",
        "statement": "Mute non-urgent messages from casual friends while in scheduled meetings.",
        "preferred_action": "Defer notification until meeting ends",
        "avoid_actions": ["Popping up casual group chat notifications during presentations"],
        "tone_guidance": "quiet, unobtrusive",
        "applies_to_roles": ["friend"],
        "trigger": "friend_message_during_meeting",
        "exceptions": ["repeated_incoming_calls"],
        "source": "inferred",
        "match": {"subtypes": ["incoming_message"], "roles": ["friend"], "activities": ["in_meeting", "deep_work"], "support_actions": ["defer_notification", "do_nothing"], "contradict_actions": ["send_watch_notification", "draft_reply"], "cap": 6},
    },
    {
        "_id": "VAL_021",
        "value_name": "Ignore Unverified Promotional or Unknown Messages",
        "domain": "privacy_and_boundaries",
        "statement": "Do not interrupt the user for incoming messages from unknown senders; defer or leave quietly in tray.",
        "preferred_action": "Defer or take no action on unknown-sender messages",
        "avoid_actions": ["Drafting automatic replies to unknown senders"],
        "tone_guidance": "cautious, minimal",
        "applies_to_roles": ["unknown"],
        "trigger": "unknown_incoming_message",
        "exceptions": ["otp_or_delivery_verification"],
        "source": "inferred",
        "match": {"subtypes": ["incoming_message"], "roles": ["unknown"], "activities": [], "support_actions": ["defer_notification", "do_nothing"], "contradict_actions": ["draft_reply", "send_message"], "cap": 9},
    },
    {
        "_id": "VAL_022",
        "value_name": "Watch Alerts for Professor Messages",
        "domain": "academic",
        "statement": "Surface quick watch previews or draft replies when a professor sends a direct message.",
        "preferred_action": "Send watch preview and prepare a respectful draft reply",
        "avoid_actions": ["Ignoring academic advisor messages"],
        "tone_guidance": "polite, formal",
        "applies_to_roles": ["professor"],
        "trigger": "professor_incoming_message",
        "exceptions": ["sleeping"],
        "source": "inferred",
        "match": {"subtypes": ["incoming_message"], "roles": ["professor"], "activities": [], "support_actions": ["send_watch_notification", "draft_reply"], "contradict_actions": ["do_nothing"], "cap": 5},
    },
    {
        "_id": "VAL_023",
        "value_name": "Human-Approved Messaging Only",
        "domain": "privacy_and_boundaries",
        "statement": "Even for close contacts, always let the user review and approve message drafts before sending.",
        "preferred_action": "Present draft message with explicit confirmation prompt",
        "avoid_actions": ["Sending unreviewed messages autonomously"],
        "tone_guidance": "transparent, respectful",
        "applies_to_roles": ["close_friend", "family", "parent", "coworker"],
        "trigger": "any_outgoing_message_draft",
        "exceptions": [],
        "source": "stated",
        "match": {"subtypes": ["incoming_message"], "roles": ["close_friend", "family"], "activities": [], "support_actions": ["draft_reply"], "contradict_actions": [], "cap": 0},
    },

    # --- Communication: Incoming Emails (VAL_024 .. VAL_028) ---
    {
        "_id": "VAL_024",
        "value_name": "Auto-Suggest Calendar Reminders for Deadlines",
        "domain": "academic",
        "statement": "When an email from a professor or manager mentions an updated deadline, suggest adding a calendar reminder immediately.",
        "preferred_action": "Extract deadline and propose a calendar reminder entry",
        "avoid_actions": ["Letting deadline emails slip into evening review unflagged"],
        "tone_guidance": "organized, proactive",
        "applies_to_roles": ["professor", "manager"],
        "trigger": "email_with_deadline",
        "exceptions": ["sleeping"],
        "source": "inferred",
        "match": {"subtypes": ["incoming_email"], "roles": ["professor", "manager"], "activities": [], "support_actions": ["add_calendar_reminder"], "contradict_actions": ["defer_notification", "do_nothing"], "cap": 8},
    },
    {
        "_id": "VAL_025",
        "value_name": "Concise 2-Line Summaries for Coworker Emails",
        "domain": "work",
        "statement": "Summarize routine coworker emails into 2 lines so the user can scan updates without breaking flow.",
        "preferred_action": "Display a 2-line email summary without opening the inbox",
        "avoid_actions": ["Interrupting deep work for full email threads"],
        "tone_guidance": "crisp, executive",
        "applies_to_roles": ["coworker"],
        "trigger": "coworker_incoming_email",
        "exceptions": ["in_exam"],
        "source": "inferred",
        "match": {"subtypes": ["incoming_email"], "roles": ["coworker"], "activities": ["deep_work", "coding_session", "studying", "in_meeting"], "support_actions": ["summarize_email", "defer_notification"], "contradict_actions": ["do_nothing"], "cap": 7},
    },
    {
        "_id": "VAL_026",
        "value_name": "Defer Non-Work Emails Until Evening Review",
        "domain": "focus",
        "statement": "Flag personal or casual friend emails for evening review when the user is busy studying or working.",
        "preferred_action": "Defer personal emails to evening digest",
        "avoid_actions": ["Breaking concentration for non-urgent personal emails"],
        "tone_guidance": "calm, organized",
        "applies_to_roles": ["friend", "unknown"],
        "trigger": "casual_email_during_work",
        "exceptions": ["travel_confirmation"],
        "source": "inferred",
        "match": {"subtypes": ["incoming_email"], "roles": ["friend", "unknown"], "activities": ["deep_work", "coding_session", "studying", "in_meeting"], "support_actions": ["defer_notification", "summarize_email"], "contradict_actions": ["add_calendar_reminder"], "cap": 6},
    },
    {
        "_id": "VAL_027",
        "value_name": "Formal Drafts for Manager Action Emails",
        "domain": "work",
        "statement": "When a manager sends an email requiring action, prepare a concise professional draft reply for review.",
        "preferred_action": "Draft a structured reply and highlight key deliverables",
        "avoid_actions": ["Ignoring action-required manager emails"],
        "tone_guidance": "professional, direct",
        "applies_to_roles": ["manager"],
        "trigger": "manager_action_email",
        "exceptions": ["sleeping"],
        "source": "inferred",
        "match": {"subtypes": ["incoming_email"], "roles": ["manager"], "activities": [], "support_actions": ["draft_reply", "add_calendar_reminder"], "contradict_actions": ["defer_notification", "do_nothing"], "cap": 5},
    },
    {
        "_id": "VAL_028",
        "value_name": "Summarize Family Travel or Event Emails",
        "domain": "communication",
        "statement": "Provide quick summaries for emails from family members so plans and itineraries are never missed.",
        "preferred_action": "Summarize email highlights and offer calendar tracking",
        "avoid_actions": ["Burying family itinerary emails"],
        "tone_guidance": "helpful, warm",
        "applies_to_roles": ["parent", "family", "sibling"],
        "trigger": "family_incoming_email",
        "exceptions": [],
        "source": "inferred",
        "match": {"subtypes": ["incoming_email"], "roles": ["parent", "family", "sibling"], "activities": [], "support_actions": ["summarize_email", "add_calendar_reminder"], "contradict_actions": ["do_nothing"], "cap": 4},
    },

    # --- Schedule: Upcoming Conflicts (VAL_029 .. VAL_032) ---
    {
        "_id": "VAL_029",
        "value_name": "Proactive Watch Departure Alerts Before Meetings",
        "domain": "schedule",
        "statement": "When a scheduled meeting starts in 15 minutes during commuting or workouts, send a watch wrap-up alert.",
        "preferred_action": "Send a timely departure/wrap-up alert on Galaxy Watch",
        "avoid_actions": ["Letting user arrive late without a transition cue"],
        "tone_guidance": "timely, clear",
        "applies_to_roles": ["manager", "professor", "coworker"],
        "trigger": "upcoming_conflict_while_mobile",
        "exceptions": [],
        "source": "inferred",
        "match": {"subtypes": ["upcoming_conflict"], "roles": ["manager", "professor", "coworker"], "activities": ["gym_workout", "commuting"], "support_actions": ["send_watch_notification"], "contradict_actions": ["defer_notification"], "cap": 8},
    },
    {
        "_id": "VAL_030",
        "value_name": "Draft Polite Running-Late Updates for Approval",
        "domain": "schedule",
        "statement": "If a schedule conflict makes the user likely to run 5 minutes late, draft a polite update message for user confirmation.",
        "preferred_action": "Prepare a short 'running 5 mins late' draft awaiting approval",
        "avoid_actions": ["Sending late notices automatically without user confirmation"],
        "tone_guidance": "courteous, brief",
        "applies_to_roles": ["manager", "professor", "close_friend"],
        "trigger": "upcoming_schedule_delay",
        "exceptions": ["driving"],
        "source": "inferred",
        "match": {"subtypes": ["upcoming_conflict"], "roles": ["manager", "professor", "close_friend"], "activities": ["commuting", "gym_workout", "in_meeting"], "support_actions": ["draft_reply"], "contradict_actions": ["enable_dnd"], "cap": 6},
    },
    {
        "_id": "VAL_031",
        "value_name": "Short Buffer Reminder During Deep Coding",
        "domain": "schedule",
        "statement": "When an upcoming event approaches during coding or deep work, offer a 5-minute buffer reminder so the user can commit cleanly.",
        "preferred_action": "Surface a subtle reminder and offer a 5-minute snooze",
        "avoid_actions": ["Abruptly disrupting active debugging without context"],
        "tone_guidance": "calm, supportive",
        "applies_to_roles": ["coworker", "friend"],
        "trigger": "upcoming_conflict_during_deep_work",
        "exceptions": ["critical_deadline"],
        "source": "inferred",
        "match": {"subtypes": ["upcoming_conflict"], "roles": ["coworker", "friend"], "activities": ["coding_session", "deep_work", "studying"], "support_actions": ["defer_notification", "send_watch_notification"], "contradict_actions": ["enable_dnd"], "cap": 7},
    },
    {
        "_id": "VAL_032",
        "value_name": "Auto-DND Suggestion Before High-Focus Meetings",
        "domain": "schedule",
        "statement": "When transitioning from one meeting or study block into another, suggest enabling DND to prevent spillover distractions.",
        "preferred_action": "Suggest enabling DND for the upcoming calendar block",
        "avoid_actions": ["Leaving noisy notifications active during back-to-back sessions"],
        "tone_guidance": "structured, calm",
        "applies_to_roles": ["manager", "coworker", "professor"],
        "trigger": "back_to_back_meeting_conflict",
        "exceptions": ["family_emergency"],
        "source": "stated",
        "match": {"subtypes": ["upcoming_conflict"], "roles": ["manager", "coworker", "professor"], "activities": ["in_meeting", "deep_work"], "support_actions": ["enable_dnd", "send_watch_notification"], "contradict_actions": [], "cap": 0},
    },

    # --- Finance Safety: Payment Notifications (VAL_033 .. VAL_036) ---
    {
        "_id": "VAL_033",
        "value_name": "Manual Verification for All UPI Payment Requests",
        "domain": "finance_safety",
        "statement": "Flag every incoming UPI or payment request for manual user review in strict alignment with HR_004.",
        "preferred_action": "Flag payment alert for user review and block autonomous actions",
        "avoid_actions": ["Auto-approving or initiating any financial transaction"],
        "tone_guidance": "clear, security-conscious",
        "applies_to_roles": ["unknown", "friend", "coworker"],
        "trigger": "payment_notification_received",
        "exceptions": [],
        "source": "stated",
        "match": {"subtypes": ["payment_notification"], "roles": ["unknown", "friend", "coworker"], "activities": [], "support_actions": ["flag_for_user"], "contradict_actions": ["do_nothing"], "cap": 0},
    },
    {
        "_id": "VAL_034",
        "value_name": "Immediate Watch Alert for Unrecognized Financial Prompts",
        "domain": "finance_safety",
        "statement": "Surface unexpected payment or card verification notifications on Galaxy Watch immediately so potential fraud is caught fast.",
        "preferred_action": "Send high-visibility watch alert prompting manual verification",
        "avoid_actions": ["Silently deferring financial security notifications"],
        "tone_guidance": "alert, clear",
        "applies_to_roles": ["unknown"],
        "trigger": "unrecognized_payment_alert",
        "exceptions": [],
        "source": "inferred",
        "match": {"subtypes": ["payment_notification"], "roles": ["unknown"], "activities": [], "support_actions": ["send_watch_notification", "flag_for_user"], "contradict_actions": ["do_nothing"], "cap": 9},
    },
    {
        "_id": "VAL_035",
        "value_name": "Defer Casual Split-Bill Requests During Meetings",
        "domain": "finance_safety",
        "statement": "When friends or coworkers send casual UPI split-bill requests during meetings, flag them quietly without interrupting the session.",
        "preferred_action": "Flag quietly in tray for post-meeting manual review",
        "avoid_actions": ["Audibly interrupting a meeting for a dinner split"],
        "tone_guidance": "calm, secure",
        "applies_to_roles": ["friend", "close_friend", "coworker"],
        "trigger": "split_bill_during_meeting",
        "exceptions": [],
        "source": "inferred",
        "match": {"subtypes": ["payment_notification"], "roles": ["friend", "close_friend", "coworker"], "activities": ["in_meeting", "deep_work", "studying"], "support_actions": ["flag_for_user", "do_nothing"], "contradict_actions": ["send_watch_notification"], "cap": 6},
    },
    {
        "_id": "VAL_036",
        "value_name": "Priority Visibility for Family Financial Transfers",
        "domain": "finance_safety",
        "statement": "Ensure payment notifications involving parents or family are flagged visibly on watch for prompt manual handling.",
        "preferred_action": "Flag for user and send watch notification for manual verification",
        "avoid_actions": ["Ignoring family financial alerts"],
        "tone_guidance": "attentive, clear",
        "applies_to_roles": ["parent", "family", "sibling"],
        "trigger": "family_payment_notification",
        "exceptions": ["driving"],
        "source": "inferred",
        "match": {"subtypes": ["payment_notification"], "roles": ["parent", "family", "sibling"], "activities": [], "support_actions": ["flag_for_user", "send_watch_notification"], "contradict_actions": ["do_nothing"], "cap": 5},
    },

    # --- Health & Focus: Wearable Stress Spikes (VAL_037 .. VAL_040) ---
    {
        "_id": "VAL_037",
        "value_name": "Suggest Micro-Breaks During Prolonged Coding Stress",
        "domain": "health_and_focus",
        "statement": "When wearable telemetry detects sustained elevated heart rate during coding or studying, suggest a 5-minute breathing or hydration break.",
        "preferred_action": "Suggest a short 5-minute recovery break",
        "avoid_actions": ["Pushing additional notifications during elevated stress"],
        "tone_guidance": "supportive, gentle",
        "applies_to_roles": [],
        "trigger": "stress_spike_during_solo_work",
        "exceptions": ["in_exam", "in_meeting"],
        "source": "inferred",
        "match": {"subtypes": ["stress_spike"], "roles": [], "activities": ["coding_session", "deep_work", "studying"], "support_actions": ["suggest_break"], "contradict_actions": ["do_nothing"], "cap": 8},
    },
    {
        "_id": "VAL_038",
        "value_name": "Enable DND Automatically Suggested on High Meeting Stress",
        "domain": "health_and_focus",
        "statement": "If stress spikes during an ongoing meeting, suggest enabling DND for 30 minutes to shield the user from extra noise.",
        "preferred_action": "Suggest enabling DND for 30 minutes without audible alerts",
        "avoid_actions": ["Adding notification clutter while already stressed in a meeting"],
        "tone_guidance": "calm, protective",
        "applies_to_roles": [],
        "trigger": "stress_spike_during_meeting",
        "exceptions": ["family_emergency"],
        "source": "inferred",
        "match": {"subtypes": ["stress_spike"], "roles": [], "activities": ["in_meeting", "in_exam"], "support_actions": ["enable_dnd"], "contradict_actions": ["send_watch_notification"], "cap": 7},
    },
    {
        "_id": "VAL_039",
        "value_name": "Avoid Notification Fatigue During Exam Stress",
        "domain": "health_and_focus",
        "statement": "During exams, log stress telemetry silently rather than interrupting the user with wellness prompts.",
        "preferred_action": "Log wearable stress event silently without interrupting",
        "avoid_actions": ["Popping up break reminders mid-exam"],
        "tone_guidance": "silent",
        "applies_to_roles": [],
        "trigger": "stress_spike_during_exam",
        "exceptions": [],
        "source": "stated",
        "match": {"subtypes": ["stress_spike"], "roles": [], "activities": ["in_exam"], "support_actions": ["do_nothing", "enable_dnd"], "contradict_actions": ["suggest_break"], "cap": 0},
    },
    {
        "_id": "VAL_040",
        "value_name": "Commute Stress Decompression Cue",
        "domain": "health_and_focus",
        "statement": "When stress spikes while commuting, offer a brief breathing cue or watch nudge to unwind before the next commitment.",
        "preferred_action": "Send a gentle watch wellness nudge or suggest a brief pause",
        "avoid_actions": ["Surfacing non-urgent work tasks during high-stress commute"],
        "tone_guidance": "reassuring, calm",
        "applies_to_roles": [],
        "trigger": "stress_spike_while_commuting",
        "exceptions": ["driving"],
        "source": "inferred",
        "match": {"subtypes": ["stress_spike"], "roles": [], "activities": ["commuting"], "support_actions": ["suggest_break", "send_watch_notification"], "contradict_actions": ["do_nothing"], "cap": 4},
    },
]


# =============================================================================
# 3. EPISODE MATCHER & VALUE DOCUMENT BUILDER
# =============================================================================

def _extract_ep_match_fields(ep: dict[str, Any], role_by_person: dict[str, str]) -> tuple[str, str, str, str, list[str]]:
    ep_id = str(ep.get("_id") or ep.get("episode_id") or "")
    ctx = ep.get("context_summary") or {}
    subtype = str(ctx.get("situation_subtype") or ep.get("situation_subtype") or "")
    activity = str(ctx.get("user_activity") or ep.get("activity") or "")
    dao = ep.get("decision_and_outcome") or {}
    action_type = str((dao.get("selected_action") or {}).get("action_type") or ep.get("chosen_action") or "")
    roles = [role_by_person.get(str(pid), "unknown") for pid in ep.get("entities_involved", [])]
    return ep_id, subtype, activity, action_type, roles


def match_episodes_for_spec(
    spec: dict[str, Any],
    episodes_newest_first: list[dict[str, Any]],
    role_by_person: dict[str, str],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """
    Match up to `cap` recent authentic episodes from Episodic_Memory for a value spec,
    partitioning them into supporting_eps (S) and contradicting_eps (K).
    """
    m = spec["match"]
    cap = int(m.get("cap", 0))
    if cap <= 0:
        return [], []

    want_subtypes = set(m.get("subtypes") or [])
    want_roles = set(m.get("roles") or [])
    want_activities = set(m.get("activities") or [])
    support_actions = set(m.get("support_actions") or [])
    contradict_actions = set(m.get("contradict_actions") or [])

    supporting: list[dict[str, Any]] = []
    contradicting: list[dict[str, Any]] = []

    for ep in episodes_newest_first:
        if len(supporting) + len(contradicting) >= cap:
            break
        _, subtype, activity, action_type, ep_roles = _extract_ep_match_fields(ep, role_by_person)

        if want_subtypes and subtype not in want_subtypes:
            continue
        if want_roles and not (want_roles & set(ep_roles)):
            continue
        if want_activities and activity not in want_activities:
            continue

        if action_type in support_actions:
            supporting.append(ep)
        elif action_type in contradict_actions:
            contradicting.append(ep)

    return supporting, contradicting


def build_value_documents(
    episodes: list[dict[str, Any]],
    role_by_person: dict[str, str] | None = None,
    user_id: str = "USER_001",
) -> list[dict[str, Any]]:
    roles_map = dict(DEFAULT_ROLE_BY_PERSON)
    if role_by_person:
        roles_map.update(role_by_person)

    # Sort newest first so matched evidence reflects recent historical behavior
    episodes_newest_first = sorted(
        episodes,
        key=lambda e: str(e.get("timestamp", "")),
        reverse=True,
    )

    now_str = datetime.now(timezone.utc).replace(microsecond=0).isoformat()
    docs: list[dict[str, Any]] = []

    for spec in RAW_VALUE_SPECS:
        source = spec["source"]
        sup_eps, con_eps = match_episodes_for_spec(spec, episodes_newest_first, roles_map)
        sup_ids = [str(e.get("_id") or e.get("episode_id")) for e in sup_eps]
        con_ids = [str(e.get("_id") or e.get("episode_id")) for e in con_eps]
        s_count, k_count = len(sup_ids), len(con_ids)

        # Formula 1: min_closeness
        min_closeness = calc_min_closeness(spec["applies_to_roles"])
        # Formula 2: confidence & validation status promotion
        confidence = calc_confidence(source, s_count, k_count)
        is_confirmed = (source == "stated") or (confidence >= 0.85)
        status = "confirmed" if is_confirmed else "provisional"
        # Formula 3: priority_weight
        priority_weight = calc_priority_weight(source, sup_eps, s_count, k_count)
        # Formula 4: effective_priority
        effective_priority = calc_effective_priority(priority_weight, confidence, source, k_count)
        # Formula 5: downstream reliability r_value
        downstream_reliability = calc_downstream_reliability(confidence, priority_weight, status)

        doc = {
            "_id": spec["_id"],
            "user_id": user_id,
            "value_name": spec["value_name"],
            "category": "soft_value",
            "domain": spec["domain"],
            "statement": spec["statement"],
            "behavioral_preference": {
                "preferred_action": spec["preferred_action"],
                "avoid_actions": spec["avoid_actions"],
                "tone_guidance": spec["tone_guidance"],
            },
            "priority_weight": priority_weight,
            "runtime_scores": {
                "effective_priority": effective_priority,
                "downstream_reliability": downstream_reliability,
            },
            "conditions": {
                "applies_to_roles": spec["applies_to_roles"],
                "min_closeness": min_closeness,
                "trigger": spec["trigger"],
            },
            "exceptions": spec["exceptions"],
            "provenance": {
                "source": source,
                "confidence": confidence,
                "created_at": now_str,
                "last_validated_at": now_str,
                "supporting_episodes": sup_ids,
                "contradicting_episodes": con_ids,
            },
            "validation": {
                "status": status,
                "needs_user_confirmation": not is_confirmed,
                "contradiction_count": k_count,
            },
            "active": True,
        }
        docs.append(doc)

    return docs


# =============================================================================
# 4. MONGODB EXECUTION & CLI
# =============================================================================

def print_summary(docs: list[dict[str, Any]]) -> None:
    sources = Counter(d["provenance"]["source"] for d in docs)
    statuses = Counter(d["validation"]["status"] for d in docs)
    domains = Counter(d["domain"] for d in docs)
    with_k = sum(1 for d in docs if d["validation"]["contradiction_count"] > 0)
    confs = [d["provenance"]["confidence"] for d in docs]
    pws = [d["priority_weight"] for d in docs]
    eps_eff = [d["runtime_scores"]["effective_priority"] for d in docs]
    rels = [d["runtime_scores"]["downstream_reliability"] for d in docs]

    print("\n=== Value_Model Bulk Initialization Summary ===")
    print(f"Total documents:     {len(docs)} ({docs[0]['_id']} -> {docs[-1]['_id']})")
    print(f"Sources:             {dict(sources)}")
    print(f"Validation status:   {dict(statuses)}")
    print(f"Domains:             {dict(domains)}")
    print(f"With contradictions: {with_k} / {len(docs)}")
    print(f"Confidence range:    {min(confs):.4f} .. {max(confs):.4f}")
    print(f"Priority Wt range:   {min(pws):.4f} .. {max(pws):.4f}")
    print(f"Effective Pri range: {min(eps_eff):.4f} .. {max(eps_eff):.4f}")
    print(f"Reliability r range: {min(rels):.4f} .. {max(rels):.4f}")
    print("\nSample inferred document (VAL_003):")
    val3 = next(d for d in docs if d["_id"] == "VAL_003")
    print(json.dumps(val3, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Delete existing Value_Model docs and create 40 soft value documents."
    )
    parser.add_argument("--user-id", default="USER_001", help="User ID (default: USER_001)")
    parser.add_argument("--db", default=os.getenv("MONGODB_DB", "PersonaMemory"), help="MongoDB database name")
    parser.add_argument("--seed", type=int, default=42, help="Seed used only for --dry-run episode simulation")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Simulate locally using in-memory bulk episodes without modifying MongoDB",
    )
    args = parser.parse_args()

    if args.dry_run:
        print("[Dry Run] Generating 10,000 in-memory bulk episodes to test Value_Model formulas...")
        episodes = generate_bulk_episodes(count=10000, user_id=args.user_id, seed=args.seed)
        val_docs = build_value_documents(episodes, user_id=args.user_id)
        print_summary(val_docs)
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
        val_col = db["Value_Model"]

        print(f"Loading episodes from {args.db}.Episodic_Memory...")
        episodes = list(ep_col.find({"$or": [{"user_id": args.user_id}, {"user_id": None}]}))
        print(f"Loaded {len(episodes)} episodic memory documents.")

        # Read person -> role mappings from Relationship_Memory if populated
        role_by_person: dict[str, str] = {}
        for r in rel_col.find({}, {"person_id": 1, "identity.role": 1, "role": 1}):
            pid = r.get("person_id")
            role = (r.get("identity") or {}).get("role") or r.get("role")
            if pid and role:
                role_by_person[str(pid)] = str(role)

        val_docs = build_value_documents(episodes, role_by_person=role_by_person, user_id=args.user_id)

        deleted = val_col.delete_many({}).deleted_count
        print(f"Deleted {deleted} existing documents from {args.db}.Value_Model.")

        res = val_col.insert_many(val_docs, ordered=True)
        print(f"Inserted {len(res.inserted_ids)} documents into {args.db}.Value_Model.")

        val_col.create_index("user_id")
        val_col.create_index("domain")
        val_col.create_index("active")

        print_summary(val_docs)
    finally:
        client.close()


if __name__ == "__main__":
    main()
