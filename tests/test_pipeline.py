"""End-to-end tests with test doubles (tests/fakes.py) standing in for the LLM, and the fixtures in data/."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from prediction_block import rules
from fakes import FakeDrafter, FakeLabeler
from prediction_block.memory_loader import JsonMemoryStore
from prediction_block.predict import predict
from prediction_block.retrieval import build_bundle
from prediction_block import validator
def load(name):
    return json.loads((ROOT / "data" / "snapshots" / f"{name}.json").read_text(encoding="utf-8"))


def test_sparse_snapshot_refuses_and_names_missing_fields():
    out = run("snapshot_sparse", "persona_A")
    assert out.status == "refused" and out.top_predicted_action is None
    assert any(r.startswith("too_many_missing_snapshot_fields") for r in out.refusal.reasons)
    assert set(out.refusal.needed_info) == {"event_title", "stress", "dnd", "location", "urgency"}


def run(snap, persona, labeler=None):
    return predict(load(snap), JsonMemoryStore(str(ROOT / "data" / persona)), labeler or FakeLabeler())


def run_with_drafter(persona):
    return predict(load("snapshot_busy"), JsonMemoryStore(str(ROOT / "data" / persona)), FakeLabeler(), FakeDrafter())


def test_probabilities_sum_to_one_and_ranked():
    out = run("snapshot_busy", "persona_A")
    scores = [r.preference_score for r in out.recommendations]
    assert abs(sum(scores) - 1.0) < 0.01
    assert scores == sorted(scores, reverse=True)
    assert [r.rank for r in out.recommendations] == [1, 2, 3, 4]


def test_hr003_requires_confirmation_for_messages():
    out = run("snapshot_busy", "persona_A")
    msg = next(r for r in out.recommendations if r.action_type == "send_message")
    assert msg.needs_confirmation and msg.confirmation_rule == "HR_003"
    assert msg.parameters == {"recipient_id": "PERSON_001", "channel": "whatsapp"}
    assert not next(r for r in out.recommendations if r.action_type == "silence_call").needs_confirmation


def test_persona_changes_the_prediction():
    a = run("snapshot_busy", "persona_A")
    b = run("snapshot_busy", "persona_B")
    assert b.status == "predicted" and b.top_predicted_action.action_type == "silence_call"
    assert a.recommendations[0].action_type != b.recommendations[0].action_type


def test_ambiguous_case_refuses_and_names_close_candidates():
    out = run("snapshot_busy", "persona_A")
    assert out.status == "refused" and out.top_predicted_action is None
    assert set(out.refusal.close_candidates) == {"send_message", "silence_call"}


def test_every_cited_id_exists():
    out = run("snapshot_busy", "persona_B")
    store = JsonMemoryStore(str(ROOT / "data" / "persona_B"))
    known = {v["_id"] for v in store.values} | {r["_id"] for r in store.relationships} \
            | {e["_id"] for e in store.episodes}
    for r in out.recommendations:
        for i in r.evidence:
            assert i.startswith("SNAP.") or i in known


def test_alarm_hard_rule_bans_actions():
    res = rules.apply_hard_rules([{"rule_id": "HR_015"}, {"rule_id": "HR_003"}],
                                 ["dismiss_alarm", "send_message", "snooze_alarm"])
    assert res.banned == {"dismiss_alarm": "HR_015"}
    assert res.needs_confirmation == {"send_message": "HR_003"}


def test_value_suppressed_by_exception():
    snap = load("snapshot_busy")
    snap["location_and_mobility"]["travel_mode"] = "driving"
    bundle = build_bundle(snap, JsonMemoryStore(str(ROOT / "data" / "persona_A")))
    assert bundle.values == [] and bundle.suppressed_values == [("VAL_003", "driving")]


def test_hallucinated_ids_are_dropped():
    class Liar:
        def label(self, flat, bundle, actions, banned, previous_errors=None):
            return {"evidence": [
                {"id": "VAL_999", "action": "silence_call", "direction": "supports", "strength": "high", "why": "x"},
                {"id": "EP_045", "action": "silence_call", "direction": "supports", "strength": "high", "why": "x"},
                {"id": "SNAP.not.a.field", "action": "silence_call", "direction": "supports", "strength": "high", "why": "x"}]}
    out = run("snapshot_busy", "persona_A", Liar())
    assert out.debug["contributions"] == [] and out.debug["label_errors"]


def test_broken_labeler_does_not_crash():
    class Broken:
        def label(self, *a, **k):
            raise RuntimeError("network down")
    out = run("snapshot_busy", "persona_A", Broken())
    assert out.recommendations            # episodic evidence still produces a ranking
    assert "labeler failed" in out.debug["label_errors"][0]


def test_unsupported_situation_refuses():
    snap = load("snapshot_busy")
    snap["perception"]["situation_subtype"] = "alarm_ringing"
    out = predict(snap, JsonMemoryStore(str(ROOT / "data" / "persona_A")), FakeLabeler())
    assert out.status == "refused" and out.refusal.reasons[0].startswith("unsupported")


def test_validator_rejects_banned_action():
    valid, errs = validator.validate_labels(
        {"evidence": [{"id": "VAL_003", "action": "send_message", "direction": "supports", "strength": "high"}]},
        {"VAL_003"}, {"send_message", "silence_call"}, {"send_message"})
    assert valid == [] and errs


def test_draft_is_attached_to_send_message_only(monkeypatch):
    out = run_with_drafter("persona_A")
    msg = next(r for r in out.recommendations if r.action_type == "send_message")
    assert msg.rank == 1 and msg.draft and msg.draft_source == "test" and msg.needs_confirmation
    assert all(r.draft is None for r in out.recommendations if r.action_type != "send_message")


def test_draft_only_when_send_message_ranks_high_enough(monkeypatch):
    from prediction_block import config
    monkeypatch.setattr(config, "DRAFT_IF_RANK_AT_MOST", 1)
    b = run_with_drafter("persona_B")                  # persona B: send_message is only #2
    assert next(r for r in b.recommendations if r.action_type == "send_message").draft is None
    monkeypatch.setattr(config, "DRAFT_IF_RANK_AT_MOST", 2)
    b = run_with_drafter("persona_B")
    assert next(r for r in b.recommendations if r.action_type == "send_message").draft


def test_crashing_drafter_never_breaks_the_prediction():
    class Boom:
        def draft(self, snapshot, bundle):
            raise RuntimeError("drafter bug")
    out = predict(load("snapshot_busy"), JsonMemoryStore(str(ROOT / "data" / "persona_A")), FakeLabeler(), Boom())
    assert out.recommendations and "drafter crashed" in out.debug["draft_problems"][0]