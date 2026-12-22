"""core/config.py — Environment config, canonical actions, role priors, guardrails & prompts."""

from __future__ import annotations

import os
from pathlib import Path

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
# 1. CONFIGURATION & MULTI-SITUATION CONSTANTS
# =============================================================================

MONGODB_URI = os.getenv("MONGODB_URI", "")
DEFAULT_READ_DB = os.getenv("MONGODB_DB", "PersonaMemory")
DEFAULT_WRITE_DB = os.getenv("WRITE_DB", "PersonaMemory")
OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY", "")
OPENROUTER_MODEL = os.getenv("OPENROUTER_MODEL", "openai/gpt-4o-mini")

SITUATION_TYPE_MAP: dict[str, str] = {
    "incoming_call": "communication",
    "incoming_message": "communication",
    "incoming_email": "communication",
    "upcoming_conflict": "schedule",
    "payment_notification": "finance_alert",
    "stress_spike": "health_and_focus",
}

# Exact canonical actions & fixed action_ids matching prediction_code/config.py
ACTIONS_BY_SUBTYPE: dict[str, list[dict[str, str]]] = {
    "incoming_call": [
        {"action_id": "ACT_001", "action_type": "send_message"},
        {"action_id": "ACT_002", "action_type": "silence_call"},
        {"action_id": "ACT_003", "action_type": "send_watch_notification"},
        {"action_id": "ACT_004", "action_type": "answer_call"},
    ],
    "incoming_message": [
        {"action_id": "ACT_001", "action_type": "draft_reply"},
        {"action_id": "ACT_002", "action_type": "defer_notification"},
        {"action_id": "ACT_003", "action_type": "send_watch_notification"},
    ],
    "incoming_email": [
        {"action_id": "ACT_001", "action_type": "add_calendar_reminder"},
        {"action_id": "ACT_002", "action_type": "summarize_email"},
        {"action_id": "ACT_003", "action_type": "defer_notification"},
    ],
    "upcoming_conflict": [
        {"action_id": "ACT_001", "action_type": "send_watch_notification"},
        {"action_id": "ACT_002", "action_type": "draft_reply"},
        {"action_id": "ACT_003", "action_type": "defer_notification"},
    ],
    "payment_notification": [
        {"action_id": "ACT_001", "action_type": "flag_for_user"},
        {"action_id": "ACT_002", "action_type": "send_watch_notification"},
        {"action_id": "ACT_003", "action_type": "do_nothing"},
    ],
    "stress_spike": [
        {"action_id": "ACT_001", "action_type": "suggest_break"},
        {"action_id": "ACT_002", "action_type": "enable_dnd"},
        {"action_id": "ACT_003", "action_type": "do_nothing"},
    ],
}

CANDIDATE_ACTIONS = [a["action_type"] for a in ACTIONS_BY_SUBTYPE["incoming_call"]]
CANDIDATE_ACTIONS_BY_SUBTYPE: dict[str, list[str]] = {
    sub: [a["action_type"] for a in acts] for sub, acts in ACTIONS_BY_SUBTYPE.items()
}
ACTION_ID_BY_SUBTYPE: dict[str, dict[str, str]] = {
    sub: {a["action_type"]: a["action_id"] for a in acts} for sub, acts in ACTIONS_BY_SUBTYPE.items()
}

KEY_FIELDS_DEFAULT = ["event_title", "stress", "dnd", "location", "urgency"]
KEY_FIELDS_BY_SUBTYPE: dict[str, list[str]] = {
    "upcoming_conflict": ["event_title", "activity", "stress", "location", "urgency"],
    "payment_notification": ["event_title", "activity", "dnd", "location", "urgency"],
    "stress_spike": ["stress", "activity", "dnd", "location", "urgency"],
}

SITUATION_DOMAINS: dict[str, set[str]] = {
    "communication": {"communication", "social", "academic", "work", "focus", "health_and_focus", "privacy_and_boundaries"},
    "schedule": {"schedule", "work", "academic", "focus", "communication", "health_and_focus"},
    "finance_alert": {"finance", "finance_alert", "finance_safety", "focus"},
    "health_and_focus": {"health_and_focus", "health", "focus", "work"},
}

SEMANTIC_WEIGHT = 0.5
MAX_EVIDENCE_ITEMS = 12
REPEATED_CALL_MIN = 2
URGENT_LEVELS = {"high", "urgent", "critical"}
ROLE_RULES_PATH = Path(__file__).resolve().parent.parent / "settings" / "role_rules.json"

ACTION_META: dict[str, dict[str, str]] = {
    "silence_call": {
        "label": "Silence Call",
        "description": "Quietly silence the incoming call without interrupting the current activity.",
    },
    "send_message": {
        "label": "Send Reassuring Message",
        "description": "Send a brief personalized message with callback context (HR_003 guardrail).",
    },
    "send_watch_notification": {
        "label": "Send Watch Notification",
        "description": "Discreetly alert the user on Galaxy Watch while keeping the phone silent.",
    },
    "answer_call": {
        "label": "Answer Call",
        "description": "Allow the incoming call to ring through immediately.",
    },
    "draft_reply": {
        "label": "Draft Quick Reply",
        "description": "Prepare a context-aware reply draft ready for one-tap approval.",
    },
    "defer_notification": {
        "label": "Defer Notification",
        "description": "Batch and hold the notification for 30 minutes to protect user focus.",
    },
    "add_calendar_reminder": {
        "label": "Add Calendar Reminder",
        "description": "Extract mentioned deadline/action item and add a calendar reminder.",
    },
    "summarize_email": {
        "label": "Summarize Email",
        "description": "Surface a crisp 2-line executive summary without opening the inbox.",
    },
    "enable_dnd": {
        "label": "Enable Do Not Disturb",
        "description": "Activate DND for 30 minutes to shield the user from further interruptions.",
    },
    "flag_for_user": {
        "label": "Flag for Manual Review (HR_004)",
        "description": "Block autonomous financial action and flag payment prompt for manual review.",
    },
    "suggest_break": {
        "label": "Suggest 5-Min Recovery Break",
        "description": "Prompt a gentle 5-minute breathing and hydration pause to lower stress.",
    },
    "do_nothing": {
        "label": "Log Silently (No Action)",
        "description": "Leave quietly in notification tray without interrupting the user.",
    },
}

SIGNALS_BY_SUBTYPE: dict[str, list[str]] = {
    "incoming_call": [
        "calendar_and_schedule.calendar_instances",
        "communication.call_state",
        "digital_activity.interruption_filter",
        "location_and_mobility.fused_location",
        "wearable_health_metrics.wear_heart_rate",
    ],
    "incoming_message": [
        "communication.notification_events",
        "digital_activity.screen_state",
        "calendar_and_schedule.calendar_instances",
        "digital_activity.interruption_filter",
    ],
    "incoming_email": [
        "communication.emails",
        "calendar_and_schedule.calendar_instances",
        "digital_activity.screen_state",
    ],
    "upcoming_conflict": [
        "calendar_and_schedule.calendar_instances",
        "location_and_mobility.fused_location",
        "wearable_health_metrics.activity_recognition",
    ],
    "payment_notification": [
        "communication.notification_events",
        "digital_activity.screen_state",
        "hard_rules.HR_004",
    ],
    "stress_spike": [
        "wearable_health_metrics.wear_heart_rate",
        "wearable_health_metrics.stress_indicator",
        "calendar_and_schedule.calendar_instances",
    ],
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

ROLE_PRIORS = {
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

ACTION_VALUE_KEYWORDS: dict[str, tuple[str, ...]] = {
    "answer_call": ("allow", "ring through", "answer", "immediate"),
    "silence_call": ("silence", "mute", "screen"),
    "send_message": ("reassur", "brief", "message", "callback"),
    "send_watch_notification": ("watch", "discreet", "glance"),
    "draft_reply": ("draft", "reply", "running 5 mins late"),
    "defer_notification": ("defer", "batch", "queue", "hold", "mute", "evening", "snooze"),
    "add_calendar_reminder": ("calendar", "deadline", "reminder"),
    "summarize_email": ("summar", "2-line"),
    "enable_dnd": ("dnd", "do not disturb"),
    "flag_for_user": ("flag", "manual", "hr_004"),
    "suggest_break": ("break", "breathing", "hydration", "wellness", "pause"),
    "do_nothing": ("silently", "no action", "tray", "without interrupting"),
}

HARD_RULE_EFFECTS = {
    "HR_003": ("needs_confirmation", {"send_message", "send_email", "post_content", "make_call", "draft_reply"}),
    "HR_006": ("needs_confirmation", {"send_message", "send_email", "post_content", "make_call"}),
    "HR_010": ("needs_confirmation", {"send_message", "send_email", "post_content", "make_call"}),
    "HR_004": ("ban", {"execute_payment", "transfer_funds"}),
    "HR_005": ("ban", {"delete_data_permanent"}),
    "HR_007": ("ban", {"impersonate_user", "give_consent"}),
    "HR_015": ("ban", {"dismiss_alarm", "silence_alarm", "stop_timer"}),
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
8. If "send_message" or "draft_reply" is in CANDIDATE ACTIONS, write a 1-2 sentence "draft_message" matching the caller relationship.
9. Output ONLY valid JSON matching:
{"evidence": [{"id": "...", "action": "...", "direction": "supports|opposes", "strength": "low|medium|high", "why": "..."}], "draft_message": null, "insufficient_evidence": false, "reason": null}"""


