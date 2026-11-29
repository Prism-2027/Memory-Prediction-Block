"""Checks the formula against the worked example in the PDF."""
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from prediction_block import config
from prediction_block import scoring
def test_softmax_worked_example():
    P = scoring.softmax({"a": 1.2, "b": 0.9, "c": 0.3})
    assert math.isclose(sum(P.values()), 1.0)
    assert [round(P[k], 2) for k in "abc"] == [0.47, 0.34, 0.19]


def test_confidence_worked_example():
    c, _ = scoring.confidence(evidence_count=3, agreement=0.70, gap=0.12, n_missing=2, n_key=5)
    assert math.isclose(c, 0.635, abs_tol=1e-9)


def test_decide_predicts_on_worked_example():
    P = scoring.softmax({"a": 1.2, "b": 0.9, "c": 0.3})
    refused, reasons, _ = scoring.decide(P, 0.635, 3)
    assert not refused and reasons == []


def test_decide_refuses_close_or_empty():
    refused, reasons, _ = scoring.decide({"a": 0.39, "b": 0.35, "c": 0.26}, 0.8, 3)
    assert refused and any(r.startswith("top_two_too_close") for r in reasons)
    refused, reasons, _ = scoring.decide({"a": 1.0}, 0.9, 0)
    assert refused and "no_evidence" in reasons


def test_contribution_sign_and_size():
    assert scoring.contribution("value", "high", "supports", 1.0) == config.SOURCE_WEIGHT["value"] * 1.6
    assert scoring.contribution("snapshot", "low", "opposes", 1.0) < 0


def test_episodic_single_episode_never_reaches_one():
    from datetime import datetime, timezone
    ep = {"_id": "EP_X", "timestamp": "2026-11-01T00:00:00+00:00",
          "decision_and_outcome": {"selected_action": {"action_type": "silence_call"},
                                   "evaluation": {"user_feedback_score": 5}}}
    E, used = scoring.episodic_scores([(ep, 1.0)], ["silence_call", "answer_call"],
                                      datetime(2026, 11, 1, tzinfo=timezone.utc))
    assert 0 < E["silence_call"] < 1 and E["answer_call"] == 0 and used == ["EP_X"]


def test_future_episode_does_not_blow_up_recency():
    from datetime import datetime, timezone
    r = scoring.recency("2026-12-01T00:00:00+00:00", datetime(2026, 11, 1, tzinfo=timezone.utc))
    assert r == 1.0
