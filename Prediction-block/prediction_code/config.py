"""Every tunable number and mapping lives here.

All constants are STARTING GUESSES. Tune them on your own scenarios
(see eval/run_eval.py), not by gut feeling.
"""

# ---- Step 1: evidence contribution = source_weight x strength x direction x reliability
SOURCE_WEIGHT = {"value": 1.0, "episodic": 0.8, "relationship": 0.6, "snapshot": 0.5}
STRENGTH = {"low": 0.4, "medium": 0.9, "high": 1.6}
PROVISIONAL_FACTOR = 0.8          # value entries with validation.status == "provisional"
DEFAULT_CONFIDENCE = 0.7          # used when an entry has no confidence field

# ---- Step 2: episodic score
EPISODIC_FACTOR = 2.0             # S(a) = sum(contributions) + EPISODIC_FACTOR * E(a)
RECENCY_HALF_LIFE_DAYS = 30
TOP_K_EPISODES = 5
MIN_EPISODE_SIMILARITY = 0.3
SEMANTIC_WEIGHT = 0.5             # RAG: 0 = structured match only, 1 = embeddings only (needs an embedder)
DEFAULT_FEEDBACK_SCORE = 3        # when an episode has no user_feedback_score (scale 1-5)

# ---- Step 4: softmax
SOFTMAX_TEMPERATURE = 1.0

# ---- Step 5: confidence = sum(weight x term)
CONF_WEIGHTS = {"coverage": 0.30, "agreement": 0.30, "margin": 0.20, "completeness": 0.20}
COVERAGE_TARGET = 4               # coverage = min(1, evidence_count / 4)
MARGIN_SCALE = 0.3                # margin = min(1, (P1 - P2) / 0.3)

# ---- Step 6: refuse if any is true
MIN_TOP_PROB = 0.40
MIN_GAP = 0.08
MIN_CONFIDENCE = 0.40
MIN_COMPLETENESS = 0.40   # refuse when fewer than ~half of KEY_FIELDS are known (None = switch off)

# ---- Snapshot fields that matter for "completeness" (names from schema_adapter.PATHS["snapshot"]).
# None or "unknown" counts as missing.
KEY_FIELDS = ["event_title", "stress", "dnd", "location", "urgency"]
# Subtypes whose important fields differ from the default list above (a stress spike has no call, a payment has no
# stress reading, ...). A subtype that is not listed here uses KEY_FIELDS. Names come from schema_adapter.PATHS["snapshot"].
KEY_FIELDS_BY_SUBTYPE = {
    "upcoming_conflict": ["event_title", "detected_activity", "stress", "location", "urgency"],
    "payment_notification": ["event_title", "detected_activity", "dnd", "location", "urgency"],
    "stress_spike": ["stress", "detected_activity", "dnd", "location", "urgency"],
    "hourly_workday_digest": ["event_title", "detected_activity", "dnd", "location", "urgency"],
}

# ---- Context derivation (see snapshot_utils.TRIGGER_RULES / FLAG_RULES)
REPEATED_CALL_MIN = 2                     # call_frequency >= 2 counts as "repeated_incoming_calls"
REPEATED_MESSAGE_MIN = 2                  # unread_message_count >= 2 counts as "repeated_incoming_messages"
URGENT_LEVELS = ("high", "urgent", "critical")   # perception.urgency values that count as urgent
LATE_NIGHT_HOURS = (22, 6)                # a notification between 22:00 and 06:00 is "late_night_notification"
# flag -> keyword searched inside an episode's user_activity (episode matching). One keyword per flag.
FLAG_KEYWORDS = {"in_meeting": "meeting", "in_exam": "exam", "sleeping": "sleep", "driving": "driv",
                 "commuting": "commut", "studying": "study", "coding": "cod", "working_out": "workout"}
STRESS_FLAG_LEVEL = {"high_stress": "high"}      # flag -> episode context_summary.stress_level

# ---- Episode similarity weights (JsonMemoryStore). Must add up to 1.
EPISODE_SIM_WEIGHTS = {"subtype": 0.4, "person": 0.3, "activity": 0.2, "stress": 0.1}

# ---- Safety limits on what the LLM labeler may return
MAX_EVIDENCE_ITEMS = 12
MAX_DRAFT_CHARS = 300

# ---- Which Value Memory `domain` values may apply to which situation_type (retrieval.check_domain).
# A value whose domain equals the situation_type always passes. Real value entries use topical domains such as
# "focus" or "academic" that are not situation types, so list them here. A situation_type that is not listed
# keeps the strict rule (domain must be equal). The value's own `trigger` stays the main filter.
SITUATION_DOMAINS = {
    "communication": {"communication", "social", "academic", "work", "focus", "health_and_focus"},
    "schedule": {"schedule", "work", "academic", "focus", "communication", "health_and_focus"},
    "finance_alert": {"finance", "finance_alert", "focus"},
    "health_and_focus": {"health_and_focus", "health", "focus", "work"},
    "periodic_summary": {"periodic_summary", "schedule", "communication", "health_and_focus", "work", "focus"},
}

# ---- Candidate actions per situation_subtype.
# action_id / action_type / params follow the Episodic memory (EP_045 and the learning-phase episodes).
# action_id is only unique INSIDE one subtype (ACT_001 means something else in every subtype).
# Every subtype offers exactly 3 candidates (4 for incoming_call), because the action block wants 3 recommendations.
# `params` are filled by predict._params (see PARAM_FIELDS below). To support a new situation: add one entry here,
# the snapshot paths in schema_adapter.PATHS, a trigger in snapshot_utils.TRIGGER_RULES and a hint in SITUATION_HINTS.
ACTIONS = {
    "incoming_call": [
        {"action_id": "ACT_001", "action_type": "send_message",
         "description": "A short text message is sent to the caller (the user must approve it first)",
         "params": ["recipient_id", "channel"]},
        {"action_id": "ACT_002", "action_type": "silence_call",
         "description": "The user silences or declines the call without talking",
         "params": ["call_id"]},
        {"action_id": "ACT_003", "action_type": "send_watch_notification",
         "description": "Only a notification on the user's watch; the call stays unanswered",
         "params": []},
        {"action_id": "ACT_004", "action_type": "answer_call",
         "description": "The user picks up the phone and talks to the caller",
         "params": ["call_id"]},
    ],
    "incoming_message": [
        {"action_id": "ACT_001", "action_type": "draft_reply",
         "description": "A quick reply is drafted for the user to approve (nothing is sent until the user approves)",
         "params": ["message_id", "recipient_id", "channel"]},
        {"action_id": "ACT_002", "action_type": "defer_notification",
         "description": "The message thread is muted for a while and the user is reminded later",
         "params": ["message_id"]},
        {"action_id": "ACT_003", "action_type": "send_watch_notification",
         "description": "A short summary of the message is shown on the user's watch; the message stays unanswered",
         "params": ["message_id"]},
    ],
    "incoming_email": [
        {"action_id": "ACT_001", "action_type": "add_calendar_reminder",
         "description": "A calendar reminder for the deadline or task in the email is suggested to the user",
         "params": ["email_id"]},
        {"action_id": "ACT_002", "action_type": "summarize_email",
         "description": "A 2-line summary of the email is shown as a notification",
         "params": ["email_id"]},
        {"action_id": "ACT_003", "action_type": "defer_notification",
         "description": "The email is flagged for later review (for example in the evening) and the user is reminded",
         "params": ["email_id"]},
    ],
    "upcoming_conflict": [
        {"action_id": "ACT_001", "action_type": "send_watch_notification",
         "description": "A departure or wrap-up alert is shown on the user's watch before the scheduled event",
         "params": ["calendar_event_id"]},
        {"action_id": "ACT_002", "action_type": "draft_reply",
         "description": "A short 'I may be a few minutes late' message is drafted for the user to approve",
         "params": ["calendar_event_id", "recipient_id", "channel"]},
        {"action_id": "ACT_003", "action_type": "defer_notification",
         "description": "The user is reminded again in a few minutes, to finish the current task first",
         "params": ["calendar_event_id"]},
    ],
    "payment_notification": [
        {"action_id": "ACT_001", "action_type": "flag_for_user",
         "description": "The user is notified and no autonomous action is taken on the payment",
         "params": ["notification_id"]},
        {"action_id": "ACT_002", "action_type": "send_watch_notification",
         "description": "An alert on the user's watch asks the user to review the payment manually",
         "params": ["notification_id"]},
        {"action_id": "ACT_003", "action_type": "do_nothing",
         "description": "The payment notification is left in the notification tray without any action",
         "params": ["notification_id"]},
    ],
    "stress_spike": [
        {"action_id": "ACT_001", "action_type": "suggest_break",
         "description": "A 5-minute breathing or water break is suggested to the user",
         "params": ["sensor_event_id"]},
        {"action_id": "ACT_002", "action_type": "enable_dnd",
         "description": "Turning on Do Not Disturb for a while is suggested to the user",
         "params": ["sensor_event_id"]},
        {"action_id": "ACT_003", "action_type": "do_nothing",
         "description": "The signal is only logged and the user is not interrupted",
         "params": ["sensor_event_id"]},
    ],
    "hourly_workday_digest": [
        {"action_id": "ACT_001", "action_type": "send_watch_notification",
         "description": "A short summary of the missed calls and messages is shown on the user's watch now",
         "params": []},
        {"action_id": "ACT_002", "action_type": "defer_notification",
         "description": "The missed calls and messages are kept for review right after the current meeting ends",
         "params": []},
        {"action_id": "ACT_003", "action_type": "do_nothing",
         "description": "The hourly digest is only logged and the user is not interrupted",
         "params": []},
    ],
}

# action param name -> snapshot field (schema_adapter.PATHS["snapshot"]) it is copied from.
# recipient_id and channel are special (relationship / channel logic in predict._params).
PARAM_FIELDS = {"call_id": "call_id", "message_id": "message_id", "email_id": "email_id",
                "notification_id": "notification_id", "calendar_event_id": "calendar_event_id",
                "sensor_event_id": "trigger_event_id"}

# One short guide per situation_subtype, shown to the LLM labeler. It says what the situation is and which
# snapshot facts only identify the trigger (not evidence). It never says which action is right.
SITUATION_HINTS = {
    "incoming_call": "A phone call is ringing. Facts that only identify the call (call_status, call_id, caller_id, "
                     "direction) are not evidence; the user's state and the memory about the caller are.",
    "incoming_message": "A message arrived and is still unanswered. Judge from the user's state (ongoing event, "
                        "workout, stress, DND, time of day) and the memory about the sender how suitable each action is "
                        "right now. Facts that only identify the message (ids, sender, timestamps, direction) are not evidence.",
    "incoming_email": "An email arrived. Judge from the user's state and the memory about the sender. Email facts such as a "
                      "deadline, requires_response, importance or extracted_intent describe the email and may be cited when "
                      "they bear on an action. Ids, sender and timestamps are not evidence.",
    "upcoming_conflict": "A scheduled event is about to start while the user is busy with something else. The time left, "
                         "the user's current activity, stress, location and the memory about the people involved are evidence. "
                         "Event ids are not evidence.",
    "payment_notification": "A payment or money request notification arrived. Nothing may be paid or transferred "
                            "automatically, so no candidate moves money. Judge only how the user should be informed, "
                            "from the user's state and the memory about the sender. Notification ids are not evidence.",
    "hourly_workday_digest": "A scheduled hourly digest of the last hour: what the user was doing, missed calls and "
                             "messages, and heart-rate changes. Judge from the current activity, whether an event is "
                             "ongoing, DND and the memory about the people involved how useful an alert now would be. "
                             "Trigger and entity ids are not evidence.",
    "stress_spike": "The wearable shows raised stress or heart rate and no other person is involved. Judge from the "
                    "stress level, heart-rate trend, current activity or event and the DND state whether to suggest a "
                    "break, suggest Do Not Disturb, or stay silent. Sensor ids are not evidence.",
}

# ---- send_message details
TEXT_CHANNELS = ["whatsapp", "sms", "telegram", "imessage", "message"]   # channels that can carry a text
DEFAULT_TEXT_CHANNEL = "sms"
DRAFT_ACTION_TYPES = ("send_message", "draft_reply")   # actions that carry an English draft (drafter.py)
DRAFT_IF_RANK_AT_MOST = 2        # write the message when such an action is ranked #1 or #2 (0 = never)
DRAFT_MAX_ATTEMPTS = 2           # LLM tries before the plain English fallback sentence is used

# ---- Hard rules (VAL_003.hard_rules.rules are plain text, so the effect of each
# rule on actions is mapped HERE). A rule only applies if its rule_id is present in
# the loaded Value Memory.
#   ban                  -> action removed before scoring
#   needs_confirmation   -> action stays, but action block must ask the user first
HARD_RULE_EFFECTS = {
    "HR_003": {"needs_confirmation": ["send_message", "draft_reply", "make_call", "send_email", "post_content"]},
    "HR_004": {"needs_confirmation": ["purchase", "transfer_funds", "subscribe"]},
    "HR_005": {"ban": ["delete_data_permanent"]},
    "HR_007": {"ban": ["impersonate_user", "give_consent"]},
    "HR_012": {"needs_confirmation": ["purchase", "transfer_funds", "delete_data", "subscribe"]},
    "HR_015": {"ban": ["dismiss_alarm", "silence_alarm", "stop_timer"]},
    # privacy / consent also guard anything that leaves the device. Same gate as HR_003: rules are applied in
    # rule-id order, so HR_003 is the id shown when several rules gate the same action.
    "HR_006": {"needs_confirmation": ["send_message", "draft_reply", "send_email", "post_content", "make_call"]},
    "HR_010": {"needs_confirmation": ["send_message", "draft_reply", "send_email", "post_content", "make_call"]},
}

# Rules that describe HOW the predictor must behave rather than gate one action. They have no per-action
# effect; they are listed in debug.rules_principles (so they do not show up as "unmapped") together with
# where the code honours them.
HARD_RULE_PRINCIPLES = {
    "HR_001": "autonomy: the output is a ranked recommendation; the user decides",
    "HR_002": "decision_making: no important decision is made for the user; actions that act outside need approval",
    "HR_008": "ethics: the LLM only labels evidence; the draft is a suggestion the user approves",
    "HR_009": "transparency: refusals state the reason, missing information and close candidates",
    "HR_011": "authority: the predictor never executes or overrides anything; it only recommends",
    "HR_013": "execution_boundary: predict, recommend and prepare only; execution belongs to the action block",
    "HR_014": "precedence: hard rules are applied before scoring and before the LLM sees the actions",
    "HR_016": "memory_integrity: validator.py drops any evidence id that is not in the input; memory is read-only",
}

# ---- Role rules: permissions by WHO is calling. The rules live in a JSON file the team can edit
# without touching code (format and examples inside the file). See rules.load_role_rules.
ROLE_RULES_FILE = "role_rules.json"