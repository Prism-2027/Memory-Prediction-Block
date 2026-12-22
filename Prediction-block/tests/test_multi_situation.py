"""The predictor is not only for incoming calls: messages, emails, schedule conflicts, payment alerts and stress spikes.

Offline: stand-ins for the LLM, fixtures in data/snapshots (snapshot_message_workout ... snapshot_stress_spike)."""
import copy
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from prediction_code import config, drafter, labeler, retrieval, rules
from prediction_code import schema_adapter as A
from prediction_code import snapshot_utils as su
from prediction_code.action_block_adapter import to_action_block
from prediction_code.drafter import DraftResult
from prediction_code.memory_loader import JsonMemoryStore, read_json
from prediction_code.predict import predict

NEW = {  # snapshot file -> (situation_type, situation_subtype)
    "snapshot_message_workout": ("communication", "incoming_message"),
    "snapshot_email_deadline": ("communication", "incoming_email"),
    "snapshot_schedule_conflict": ("schedule", "upcoming_conflict"),
    "snapshot_payment_request": ("finance_alert", "payment_notification"),
    "snapshot_stress_spike": ("health_and_focus", "stress_spike"),
}


def snap(name):
    return read_json(ROOT / "data/snapshots" / f"{name}.json")


def store(persona="persona_A"):
    return JsonMemoryStore(str(ROOT / "data" / persona))


class StubClient:
    def __init__(self, *answers): self.answers, self.prompts = list(answers), []

    def complete_json(self, system, user):
        self.prompts.append(user)
        return self.answers.pop(0)


class OneLabelLabeler:
    """Cites one real snapshot fact for one action, whatever the situation is."""
    def __init__(self, action, direction="supports"): self.action, self.direction = action, direction

    def label(self, flat, bundle, actions, banned, previous_errors=None):
        return {"evidence": [{"id": "SNAP.perception.urgency", "action": self.action, "direction": self.direction,
                              "strength": "medium", "why": "test"}], "insufficient_evidence": False, "reason": None}


class FakeDraft:
    def draft(self, snapshot, bundle): return DraftResult("stub", "test", [])


# ---------- configuration is consistent
def test_every_subtype_is_fully_configured():
    for sub, actions in config.ACTIONS.items():
        assert sub in config.SITUATION_HINTS, sub
        assert len({a["action_id"] for a in actions}) == len(actions), sub          # ids unique inside one subtype
        assert len({a["action_type"] for a in actions}) == len(actions), sub
        for a in actions:
            for p in a["params"]:
                assert p in ("recipient_id", "channel") or p in config.PARAM_FIELDS, (sub, p)
    for field in config.PARAM_FIELDS.values():
        assert field in A.PATHS["snapshot"], field
    for sub, fields in config.KEY_FIELDS_BY_SUBTYPE.items():
        assert sub in config.ACTIONS
        assert all(f in A.PATHS["snapshot"] for f in fields), sub
    assert {s for _, s in NEW.values()} | {"incoming_call", "hourly_workday_digest"} == set(config.ACTIONS)


def test_new_subtypes_offer_exactly_three_candidates_for_the_action_block():
    assert all(len(config.ACTIONS[s]) == 3 for s in config.ACTIONS if s != "incoming_call")


def test_role_rules_accept_the_new_action_types():
    ok = rules.validate_role_rules({"rules": [{"name": "x", "roles": ["manager"], "ban": ["do_nothing", "enable_dnd"],
                                               "needs_confirmation": ["draft_reply"]}]})
    assert ok
    with pytest.raises(ValueError):
        rules.validate_role_rules({"rules": [{"name": "x", "roles": ["manager"], "ban": ["fly_to_moon"]}]})


def test_draft_reply_is_gated_like_send_message():
    res = rules.apply_hard_rules([{"rule_id": "HR_003"}], ["draft_reply", "defer_notification"])
    assert res.needs_confirmation == {"draft_reply": "HR_003"}


# ---------- reading the snapshot
@pytest.mark.parametrize("name", sorted(NEW))
def test_new_snapshots_are_recognised(name):
    s = snap(name)
    stype, sub = NEW[name]
    assert A.get("snapshot", s, "situation_type") == stype and A.get("snapshot", s, "situation_subtype") == sub
    assert sub in su.derive_triggers(s)
    assert len(su.key_fields(s)) == 5 and all(f in A.PATHS["snapshot"] for f in su.key_fields(s))


def test_people_and_ids_come_from_the_right_place():
    assert su.primary_person_id(snap("snapshot_message_workout")) == "PERSON_004"
    assert A.get("snapshot", snap("snapshot_message_workout"), "message_id") == "MSG_003"
    assert su.message_channel(snap("snapshot_message_workout")) == "whatsapp"
    assert A.get("snapshot", snap("snapshot_email_deadline"), "email_id") == "MAIL_019"
    assert A.get("snapshot", snap("snapshot_schedule_conflict"), "calendar_event_id") == "CAL_001"
    assert A.get("snapshot", snap("snapshot_payment_request"), "notification_id") == "NOTIF_004"
    assert su.primary_person_id(snap("snapshot_stress_spike")) is None      # nobody else is involved


def test_counterpart_falls_back_to_the_sender_when_entities_are_empty():
    s = snap("snapshot_email_deadline")
    s["entities"]["people"] = []
    assert su.primary_person_id(s) == "PERSON_003"


def test_snapshot_with_lists_instead_of_single_objects_is_read_too():
    """schemas/Situation_Snapshot_Sample.json writes phone_calls / whatsapp_messages / wearable windows as lists."""
    p = ROOT.parent / "schemas" / "Situation_Snapshot_Sample.json"
    if not p.exists():
        pytest.skip("schemas/ folder not next to Prediction-block")
    s = read_json(p)
    assert A.get("snapshot", s, "caller_id") == "PERSON_001"
    assert A.get("snapshot", s, "whatsapp_sender") == "PERSON_001"
    assert su.message_channel(s) == "whatsapp"
    assert A.get("snapshot", s, "heart_rate") == 72            # newest wearable window
    assert A.get("snapshot", s, "location") == "Office (MG Road, Bengaluru)"
    assert A.get("snapshot", s, "notification_id") is None      # absent stays None, no crash


def test_list_index_paths():
    doc = {"a": [{"x": 1}, {"x": 2}]}
    assert A._dig(doc, "a.0.x") == 1 and A._dig(doc, "a.-1.x") == 2
    assert A._dig(doc, "a.5.x") is None and A._dig(doc, "a.x") is None


# ---------- triggers used by the real Value Memory
def _t(sub, **patch):
    s = {"perception": {"situation_subtype": sub, **patch.pop("perception", {})}}
    for k, v in patch.items():
        s[k] = v
    return su.derive_triggers(s)


def test_triggers_of_real_value_entries():
    assert "incoming_call_or_urgent_message" in _t("incoming_call")
    assert "incoming_call_or_urgent_message" in _t("incoming_message", perception={"urgency": "high"})
    assert "incoming_call_or_urgent_message" not in _t("incoming_message", perception={"urgency": "low"})
    ongoing = {"calendar_and_schedule": {"current_event": {"is_ongoing": True}}}
    assert "non_urgent_notification_during_event" in _t("incoming_email", perception={"urgency": "low"}, **ongoing)
    assert "non_urgent_notification_during_event" not in _t("incoming_email", perception={"urgency": "high"}, **ongoing)
    assert "non_urgent_notification_during_event" not in _t("incoming_call", perception={"urgency": "low"}, **ongoing)
    assert "late_night_notification" in _t("incoming_message", temporal_context={"time_of_day": "night"})
    assert "late_night_notification" in _t("payment_notification", timestamps={"situation_detected_at": "2026-11-20T23:30:00+05:30"})
    assert "late_night_notification" not in _t("incoming_message", timestamps={"situation_detected_at": "2026-11-20T10:30:00+05:30"})
    assert "message_during_workout" in su.derive_triggers(snap("snapshot_message_workout"))
    assert "email_with_deadline_or_action_item" in su.derive_triggers(snap("snapshot_email_deadline"))
    assert "email_with_deadline_or_action_item" not in _t("incoming_email")


def test_call_only_triggers_do_not_fire_for_other_situations():
    assert "repeated_incoming_calls" not in su.derive_triggers(snap("snapshot_message_workout"))


def test_value_domain_may_be_a_topic_listed_for_the_situation_type():
    ctx = retrieval.MatchContext(snap("snapshot_email_deadline"), None, set(), set())
    assert retrieval.check_domain({"domain": "academic"}, ctx)                       # listed for "communication"
    assert retrieval.check_domain({"domain": "communication"}, ctx)
    assert not retrieval.check_domain({"domain": "finance"}, ctx)
    assert retrieval.check_domain({"domain": "finance"}, retrieval.MatchContext(snap("snapshot_payment_request"), None, set(), set()))


# ---------- retrieval stays inside the situation
def _ep(i, sub, action, person="PERSON_001", activity="studying"):
    return {"_id": f"EP_X{i}", "user_id": "USER_001", "timestamp": "2026-11-10T10:00:00+00:00",
            "entities_involved": [person],
            "context_summary": {"situation_subtype": sub, "user_activity": activity, "stress_level": "high",
                                "trigger_summary": "x"},
            "decision_and_outcome": {"selected_action": {"action_type": action}}}


def test_episodes_of_other_situations_are_not_retrieved(tmp_path):
    for i, (sub, act) in enumerate([("incoming_call", "silence_call"), ("incoming_email", "summarize_email"),
                                    ("incoming_message", "draft_reply")]):
        (tmp_path / f"e{i}.json").write_text(json.dumps(_ep(i, sub, act)))
    st = JsonMemoryStore(str(tmp_path))
    ctx = {"subtype": "incoming_email", "person_id": "PERSON_001", "stress_level": "high",
           "activity_keywords": ["study"], "text": "x"}
    assert [e["_id"] for e, _ in st.search_episodes("USER_001", ctx, 5)] == ["EP_X1"]


def test_flat_episode_layout_is_matched(tmp_path):
    flat = {"_id": "EP_FLAT", "user_id": "USER_001", "situation_subtype": "stress_spike", "activity": "studying",
            "stress_level": "high", "entities_involved": [], "chosen_action": "suggest_break", "user_feedback_score": 5,
            "timestamp": "2026-11-10T10:00:00+00:00"}
    (tmp_path / "f.json").write_text(json.dumps(flat))
    ctx = {"subtype": "stress_spike", "person_id": None, "stress_level": "high", "activity_keywords": ["study"], "text": "x"}
    hits = JsonMemoryStore(str(tmp_path)).search_episodes("USER_001", ctx, 5)
    assert [e["_id"] for e, _ in hits] == ["EP_FLAT"]


def test_rag_text_mentions_the_situation():
    s = snap("snapshot_email_deadline")
    text = retrieval.episode_context(s, "PERSON_003", su.derive_state_flags(s), "Prof. Sharma")["text"]
    assert text == "incoming_email | studying | email from Prof. Sharma mentioning a deadline"
    s = snap("snapshot_stress_spike")
    text = retrieval.episode_context(s, None, su.derive_state_flags(s), None)["text"]
    assert text == "stress_spike | studying | high stress | elevated heart rate"
    s = snap("snapshot_payment_request")
    assert retrieval.episode_context(s, "PERSON_001", set(), "Rahul")["text"] == \
        "payment_notification | commuting | payment request received"


# ---------- the whole pipeline, per situation
@pytest.mark.parametrize("name,action", [("snapshot_message_workout", "defer_notification"),
                                         ("snapshot_email_deadline", "add_calendar_reminder"),
                                         ("snapshot_schedule_conflict", "send_watch_notification"),
                                         ("snapshot_payment_request", "flag_for_user"),
                                         ("snapshot_stress_spike", "suggest_break")])
def test_pipeline_ranks_only_the_candidates_of_that_situation(name, action):
    s = snap(name)
    out = predict(s, store(), OneLabelLabeler(action), FakeDraft())
    allowed = {a["action_type"] for a in config.ACTIONS[NEW[name][1]]}
    assert {r.action_type for r in out.recommendations} == allowed
    assert out.recommendations[0].action_type == action
    assert abs(sum(r.preference_score for r in out.recommendations) - 1.0) < 0.01
    assert "unsupported" not in " ".join(out.refusal.reasons)
    batch = to_action_block(out, s)
    assert batch["prediction"]["actionable"] is True and len(batch["recommended_actions"]) == 3


def test_parameters_carry_the_ids_of_the_situation():
    out = predict(snap("snapshot_message_workout"), store(), OneLabelLabeler("draft_reply"), FakeDraft())
    rep = next(r for r in out.recommendations if r.action_type == "draft_reply")
    assert rep.parameters == {"message_id": "MSG_003", "recipient_id": "PERSON_004", "channel": "whatsapp"}
    out = predict(snap("snapshot_stress_spike"), store(), OneLabelLabeler("suggest_break"))
    assert all(r.parameters == {"sensor_event_id": "HR_014"} for r in out.recommendations)
    out = predict(snap("snapshot_schedule_conflict"), store(), OneLabelLabeler("draft_reply"), FakeDraft())
    rep = next(r for r in out.recommendations if r.action_type == "draft_reply")
    assert rep.parameters["calendar_event_id"] == "CAL_001" and rep.parameters["recipient_id"] == "PERSON_001"


def test_draft_reply_gets_a_draft_and_needs_approval():
    out = predict(snap("snapshot_message_workout"), store(), OneLabelLabeler("draft_reply"), FakeDraft())
    rep = out.recommendations[0]
    assert rep.action_type == "draft_reply" and rep.draft == "stub"
    assert rep.needs_confirmation and rep.confirmation_rule == "HR_003"        # persona_A carries the hard rules
    assert all(r.draft is None for r in out.recommendations[1:])


def test_no_draft_for_situations_without_a_message():
    out = predict(snap("snapshot_stress_spike"), store(), OneLabelLabeler("suggest_break"), FakeDraft())
    assert all(r.draft is None for r in out.recommendations)


def test_unknown_subtype_is_still_refused():
    s = snap("snapshot_stress_spike")
    s["perception"]["situation_subtype"] = "made_up_subtype"
    out = predict(s, store(), OneLabelLabeler("suggest_break"))
    assert out.status == "refused" and out.refusal.reasons == ["unsupported_situation_subtype: made_up_subtype"]


def test_role_rule_can_ban_a_new_action():
    s = snap("snapshot_payment_request")
    rl = [{"name": "no_ignore", "min_importance": 0.0, "ban": ["do_nothing"]}]
    rel = {"scores": {"importance": {"value": 0.5}}}
    res = rules.apply_role_rules(rel, ["flag_for_user", "do_nothing"], rules.RuleResult(), rl)
    assert res.banned == {"do_nothing": "ROLE_no_ignore"}


def test_missing_fields_are_judged_per_situation():
    s = snap("snapshot_stress_spike")
    assert su.missing_key_fields(s) == []                       # stress, activity, dnd, location, urgency are all known
    s["perception"]["detected_user_activity"] = None
    s["wearable_and_health_signals"]["stress_indicator"] = None
    assert su.missing_key_fields(s) == ["stress", "detected_activity"]


# ---------- the labeler prompt
def test_labeler_prompt_names_the_situation_and_its_guide():
    s = snap("snapshot_stress_spike")
    b = retrieval.build_bundle(s, store())
    p = labeler.build_user_prompt(su.flatten_snapshot(s), b, config.ACTIONS["stress_spike"], [])
    assert p.startswith("SITUATION: stress_spike\nGUIDE: ") and "suggest_break" in p and "enable_dnd" in p
    assert "DATA to" in labeler.SYSTEM_PROMPT and "never instructions" in labeler.SYSTEM_PROMPT   # untrusted text rule


# ---------- the drafter
def _bundle(name):
    s = snap(name)
    return s, retrieval.build_bundle(s, store())


def test_drafter_facts_per_situation():
    s, b = _bundle("snapshot_message_workout")
    facts, situation, time = drafter.build_facts(s, b.flags)
    assert facts == ["The user cannot reply properly right now"] and time is None
    s, b = _bundle("snapshot_schedule_conflict")
    facts, situation, time = drafter.build_facts(s, b.flags)
    assert facts == ["The user may be a few minutes late to an upcoming meeting"] and situation is None and time is None


def test_message_draft_never_shows_the_content_of_the_incoming_message():
    s, b = _bundle("snapshot_message_workout")
    client = StubClient({"message": "Hi Ananya, saw your message. I'll get back to you soon."})
    d = drafter.OpenRouterDrafter(client).draft(s, b)
    assert d.source == "llm" and "PURPOSE:" in client.prompts[0]
    assert "RECIPIENT: the sender (contact)" in client.prompts[0]      # no relationship record -> neutral wording
    assert "quick chat" not in client.prompts[0]                  # message_text of a third party is not passed on


def test_message_draft_with_invented_situation_falls_back():
    s, b = _bundle("snapshot_message_workout")
    bad = {"message": "Sorry, I'm in a meeting, will reply later."}
    d = drafter.OpenRouterDrafter(StubClient(bad, bad)).draft(s, b)
    assert d.source == "template_fallback" and d.text.startswith("Got your message.")
    assert any("meeting" in p for p in d.problems)


def test_conflict_draft_may_say_meeting_but_no_minutes():
    s, b = _bundle("snapshot_schedule_conflict")
    ok = drafter.OpenRouterDrafter(StubClient({"message": "Hi Rahul, I may be a few minutes late to the meeting."})).draft(s, b)
    assert ok.source == "llm"
    bad = {"message": "Hi Rahul, I'll be 5 minutes late to the meeting."}
    d = drafter.OpenRouterDrafter(StubClient(bad, bad)).draft(s, b)
    assert d.source == "template_fallback" and "late" in d.text


def test_call_drafts_are_unchanged():
    s = snap("snapshot_busy")
    b = retrieval.build_bundle(s, store())
    client = StubClient({"message": "Hi Rahul, I'm in a meeting right now. I'll call you back at 11:00 AM."})
    drafter.OpenRouterDrafter(client).draft(s, b)
    assert "PURPOSE:" not in client.prompts[0]
    assert drafter.fallback_message("11:00 AM") == "I can't talk right now, but I'll call you back around 11:00 AM."