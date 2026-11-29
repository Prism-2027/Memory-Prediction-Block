"""Re-creates data/persona_B (the SYNTHETIC test persona) from data/persona_A.
Run once from the project folder:   python scripts/make_persona_b.py
persona_B is invented test data (a colleague who calls often; the user protects focus time and
silences calls). It is only used by the tests and the persona comparison in eval/."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))   # run from anywhere: finds the prediction_block package

import copy
import json
from pathlib import Path

A_DIR, B_DIR = Path("data/persona_A"), Path("data/persona_B")


def load(name):
    return json.loads((A_DIR / name).read_text(encoding="utf-8-sig"))


def save(name, doc):
    (B_DIR / name).write_text(json.dumps(doc, indent=2, ensure_ascii=False), encoding="utf-8")
    print("wrote", B_DIR / name)


B_DIR.mkdir(parents=True, exist_ok=True)

# 1) relationship: same person_id, but now a colleague with weaker ties
rel = load("REL_USER001_PERSON001.json")
rel["identity"]["role"] = "colleague"
rel["scores"]["closeness"]["value"] = 0.4
rel["scores"]["trust"]["value"] = 0.5
rel["scores"]["importance"]["value"] = 0.3
rel["behavioral_patterns"]["user_behavior"] = [
    {"pattern": "usually_replies_by_message_later", "frequency": "frequent", "confidence": 0.85,
     "source": "inferred", "evidence_ids": ["EP_B01"]}]
rel["behavioral_patterns"]["other_person_behavior"] = [
    {"pattern": "calls_frequently", "frequency": "frequent", "confidence": 0.8,
     "source": "inferred", "evidence_ids": ["EP_B01"]}]
rel["_note"] = "Synthetic persona B fixture."
save("REL_USER001_PERSON001.json", rel)

# 2) value: protect focus time, silence calls and reply later (hard rules copied from VAL_003)
val_a = load("VAL_003.json")
save("VAL_B01.json", {
    "_id": "VAL_B01", "user_id": "USER_001",
    "value_name": "Protect focus time", "category": "preference", "domain": "communication",
    "statement": "The user prefers to silence calls while busy and reply later by message.",
    "behavioral_preference": {"preferred_action": "Silence the call and reply later",
                              "avoid_actions": [], "tone_guidance": "short, neutral"},
    "priority_weight": 0.9,
    "conditions": {"applies_to_roles": ["colleague", "acquaintance"], "trigger": "incoming_call"},
    "exceptions": ["driving", "sleeping"],
    "hard_rules": copy.deepcopy(val_a["hard_rules"]),
    "provenance": {"source": "stated", "confidence": 0.9, "supporting_episodes": ["EP_B01"],
                   "contradicting_episodes": []},
    "validation": {"status": "confirmed", "needs_user_confirmation": False, "contradiction_count": 0},
    "active": True, "_note": "Synthetic persona B fixture."})

# 3) episode: colleague called in a meeting, user silenced the call and rated it 5/5
save("EP_B01.json", {
    "_id": "EP_B01", "user_id": "USER_001", "situation_id": "SIT_B01",
    "timestamp": "2026-11-18T11:00:00+00:00", "entities_involved": ["PERSON_001"],
    "context_summary": {"situation_type": "communication", "situation_subtype": "incoming_call",
                        "user_activity": "meeting", "stress_level": "medium",
                        "trigger_summary": "Colleague called during a meeting"},
    "decision_and_outcome": {
        "selected_action": {"rank": 1, "action_id": "ACT_002", "action_type": "silence_call",
                            "selection_source": "user"},
        "evaluation": {"top_1_matched": True, "user_feedback_score": 5}},
    "tags": ["incoming_call", "colleague", "meeting_conflict"], "_note": "Synthetic persona B fixture."})