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

# ---- Context derivation (see snapshot_utils.TRIGGER_RULES / FLAG_RULES)
REPEATED_CALL_MIN = 2                     # call_frequency >= 2 counts as "repeated_incoming_calls"
FLAG_KEYWORDS = {"in_meeting": "meeting", "in_exam": "exam", "sleeping": "sleep", "driving": "driv"}
STRESS_FLAG_LEVEL = {"high_stress": "high"}      # flag -> episode context_summary.stress_level

# ---- Episode similarity weights (JsonMemoryStore). Must add up to 1.
EPISODE_SIM_WEIGHTS = {"subtype": 0.4, "person": 0.3, "activity": 0.2, "stress": 0.1}

# ---- Safety limits on what the LLM labeler may return
MAX_EVIDENCE_ITEMS = 12
MAX_DRAFT_CHARS = 300

# ---- Candidate actions per situation_subtype.
# action_id / action_type follow the Episodic memory sample (EP_045).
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
}

# ---- send_message details
TEXT_CHANNELS = ["whatsapp", "sms", "telegram", "imessage", "message"]   # channels that can carry a text
DEFAULT_TEXT_CHANNEL = "sms"
DRAFT_IF_RANK_AT_MOST = 2        # write the message when send_message is ranked #1 or #2 (0 = never)
DRAFT_MAX_ATTEMPTS = 2           # LLM tries before the plain English fallback sentence is used

# ---- Hard rules (VAL_003.hard_rules.rules are plain text, so the effect of each
# rule on actions is mapped HERE). A rule only applies if its rule_id is present in
# the loaded Value Memory.
#   ban                  -> action removed before scoring
#   needs_confirmation   -> action stays, but action block must ask the user first
HARD_RULE_EFFECTS = {
    "HR_003": {"needs_confirmation": ["send_message", "make_call", "send_email", "post_content"]},
    "HR_004": {"needs_confirmation": ["purchase", "transfer_funds", "subscribe"]},
    "HR_005": {"ban": ["delete_data_permanent"]},
    "HR_007": {"ban": ["impersonate_user", "give_consent"]},
    "HR_012": {"needs_confirmation": ["purchase", "transfer_funds", "delete_data", "subscribe"]},
    "HR_015": {"ban": ["dismiss_alarm", "silence_alarm", "stop_timer"]},
    # privacy / consent also guard anything that leaves the device. Same gate as HR_003: rules are applied in
    # rule-id order, so HR_003 is the id shown when several rules gate the same action.
    "HR_006": {"needs_confirmation": ["send_message", "send_email", "post_content", "make_call"]},
    "HR_010": {"needs_confirmation": ["send_message", "send_email", "post_content", "make_call"]},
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