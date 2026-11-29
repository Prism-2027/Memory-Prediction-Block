"""RAG episode retrieval: embedder is optional and must not break the default path."""
import json

from prediction_block.embedder import HashEmbedder
from prediction_block.memory_loader import JsonMemoryStore


def _ep(i, activity, trigger, action="silence_call"):
    return {"_id": f"EP_{i}", "user_id": "U1", "timestamp": "2026-11-01T10:00:00+00:00",
            "entities_involved": ["P1"],
            "context_summary": {"situation_subtype": "incoming_call", "user_activity": activity,
                                "stress_level": "low", "trigger_summary": trigger},
            "decision_and_outcome": {"selected_action": {"action_type": action}}}


def _store(tmp_path, embedder):
    for ep in (_ep(1, "gym_workout", "mom called while lifting weights"),
               _ep(2, "critical_meeting", "boss called twice during board meeting")):
        (tmp_path / f"EP_{ep['_id']}.json").write_text(json.dumps(ep))
    return JsonMemoryStore(str(tmp_path), embedder=embedder)


def test_semantic_text_changes_ranking(tmp_path):
    ctx = {"subtype": "incoming_call", "person_id": "X", "stress_level": None,
           "activity_keywords": [], "text": "board meeting boss called"}
    hits = _store(tmp_path, HashEmbedder()).search_episodes("U1", ctx, 5)
    assert [e["_id"] for e, _ in hits][0] == "EP_2"


def test_without_embedder_behaviour_is_unchanged(tmp_path):
    ctx = {"subtype": "incoming_call", "person_id": "P1", "stress_level": None,
           "activity_keywords": [], "text": "anything"}
    hits = _store(tmp_path, None).search_episodes("U1", ctx, 5)
    assert len(hits) == 2 and all(abs(s - 0.7) < 1e-9 for _, s in hits)
