"""Our output must fit the action block's schema (tests/action_block_schema_copy.py is a copy of it)."""
import sys
from pathlib import Path

import pytest
from pydantic import ValidationError

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import action_block_schema_copy as S
from prediction_block import config
from prediction_block.action_block_adapter import NO_REASON, to_action_block
from fakes import FakeDrafter, FakeLabeler
from prediction_block.memory_loader import JsonMemoryStore, read_json
from prediction_block.predict import predict


def run(snap="snapshot_busy", persona="persona_A"):
    s = read_json(ROOT / "data/snapshots" / f"{snap}.json")
    out = predict(s, JsonMemoryStore(str(ROOT / "data" / persona)), FakeLabeler(), FakeDrafter())
    return s, out, to_action_block(out, s)


def test_raw_predictor_output_would_be_rejected_which_is_why_the_adapter_exists():
    _, out, _ = run()
    assert len(out.recommendations) == 4
    with pytest.raises(ValidationError):
        S.RecommendedActionBatch.model_validate(
            {"situation_id": out.situation_id,
             "recommended_actions": [r.model_dump() for r in out.recommendations]})


@pytest.mark.parametrize("snap,persona", [("snapshot_busy", "persona_A"), ("snapshot_busy", "persona_B"),
                                           ("snapshot_sparse", "persona_A")])
def test_adapter_output_fits_the_action_block_batch(snap, persona):
    s, out, payload = run(snap, persona)
    batch = S.RecommendedActionBatch.model_validate(payload)          # exactly 3, ranks 1-3
    assert [a.rank for a in batch.recommended_actions] == [1, 2, 3]
    assert batch.situation_id == out.situation_id
    assert all(0.0 <= a.preference_score <= 1.0 and a.reason for a in batch.recommended_actions)
    S.SituationSnapshot.model_validate(s)


def test_extras_survive_and_refusal_is_visible():
    _, out, payload = run("snapshot_busy", "persona_A")
    batch = S.RecommendedActionBatch.model_validate(payload)
    msg = next(a for a in batch.recommended_actions if a.action_type == "send_message")
    assert msg.model_extra["needs_confirmation"] is True and msg.model_extra["confirmation_rule"] == "HR_003"
    assert msg.model_extra["draft"] and msg.parameters["channel"] == "whatsapp"
    assert payload["prediction"]["status"] == "refused" and payload["prediction"]["actionable"] is True
    assert payload["prediction"]["top_predicted_action"] is None
    assert payload["prediction"]["refusal"]["close_candidates"]
    assert payload["prediction"]["dropped_below_top_3"] == [out.recommendations[3].action_type]


def test_decision_context_fits_the_feedback_schema():
    s, out, payload = run("snapshot_busy", "persona_A")
    ctx = S.DecisionContext.model_validate(payload["decision_context"])
    paths = {x.signal_path: x for x in ctx.signals_used}
    assert "calendar_and_schedule.current_event.is_ongoing" in paths                # "SNAP." prefix removed
    sig = paths["calendar_and_schedule.current_event.is_ongoing"]
    assert sig.source == "situation_snapshot" and sig.value is True and "silence_call" in sig.purpose
    assert [m.memory_id for m in ctx.episodic_memories_used] == ["EP_045"]
    assert "chose silence_call" in ctx.episodic_memories_used[0].relevance and "rated 4/5" in ctx.episodic_memories_used[0].relevance
    assert "VAL_003" in payload["decision_context"]["memory_entries_used"]


def test_fewer_than_three_candidates_is_flagged_not_hidden(monkeypatch):
    monkeypatch.setitem(config.HARD_RULE_EFFECTS, "HR_015", {"ban": ["silence_call", "send_watch_notification"]})
    _, out, payload = run()
    assert len(payload["recommended_actions"]) == 2 and payload["prediction"]["actionable"] is False
    with pytest.raises(ValidationError):
        S.RecommendedActionBatch.model_validate(payload)


def test_empty_reason_gets_a_readable_fallback():
    _, out, _ = run()
    out.recommendations[2].reason = ""
    payload = to_action_block(out, read_json(ROOT / "data/snapshots/snapshot_busy.json"))
    assert payload["recommended_actions"][2]["reason"] == NO_REASON
    S.RecommendedActionBatch.model_validate(payload)


def test_persona_memory_episode_does_not_fit_the_action_block_episode_model():
    """KNOWN MISMATCH between teams (not a predictor bug): the Persona-Memory sample EP_045 has
    `decision_and_outcome`, the action block's EpisodicMemory requires `outcome`."""
    ep = read_json(ROOT / "data/persona_A/EP_045.json")
    assert "outcome" not in ep and "decision_and_outcome" in ep
    with pytest.raises(ValidationError):
        S.EpisodicMemory.model_validate(ep)