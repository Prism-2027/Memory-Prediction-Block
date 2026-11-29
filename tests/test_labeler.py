"""The real labeler needs an API key, so its HTTP layer is mocked here. These tests check prompt
building, answer parsing and failure handling, NOT the quality of a real model."""
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from prediction_block import config
from prediction_block import labeler
from prediction_block import llm_client
from prediction_block import retrieval
from prediction_block import snapshot_utils as su
from prediction_block.memory_loader import JsonMemoryStore, read_json
from prediction_block.predict import predict


class FakeResponse:
    def __init__(self, content, status=200):
        self.status_code, self.text, self._c = status, content, content
    def json(self):
        return {"choices": [{"message": {"content": self._c}}]}


def busy_bundle():
    snap = read_json(ROOT / "data/snapshots/snapshot_busy.json")
    return snap, retrieval.build_bundle(snap, JsonMemoryStore(str(ROOT / "data/persona_A")))


def test_parse_json_handles_markdown_fences_and_chatter():
    assert llm_client.parse_json('```json\n{"a": 1}\n```') == {"a": 1}
    assert llm_client.parse_json('Sure! Here it is: {"a": 1} hope that helps') == {"a": 1}


def test_prompt_has_ids_rag_episodes_and_no_hard_rules():
    snap, bundle = busy_bundle()
    prompt = labeler.build_user_prompt(su.flatten_snapshot(snap), bundle, config.ACTIONS["incoming_call"],
                                       ["dismiss_alarm"], ["item 0: bad id"])
    assert "VAL_003 [value]" in prompt and "REL_USER001_PERSON001 [relationship]" in prompt
    assert "SNAP.communication.phone_call.call_frequency: 3" in prompt
    assert "SIMILAR PAST EPISODES (context only, do not cite)" in prompt and "EP_045" in prompt   # RAG context
    assert "BANNED ACTIONS (do not use): dismiss_alarm" in prompt and "item 0: bad id" in prompt
    assert "HR_003" not in prompt                         # hard rules are handled by code, not the LLM
    assert "whatsapp" in prompt                           # preferred channel is visible to the LLM
    assert "draft_message" not in prompt and "draft_message" not in labeler.SYSTEM_PROMPT   # writing is drafter.py's job


def test_candidate_descriptions_are_unambiguous():
    desc = {a["action_type"]: a["description"] for a in config.ACTIONS["incoming_call"]}
    assert "picks up" in desc["answer_call"] and "message" in desc["send_message"]


def test_labeler_end_to_end_with_mocked_http(monkeypatch):
    answer = {"evidence": [
        {"id": "VAL_003", "action": "send_message", "direction": "supports", "strength": "high", "why": "x"},
        {"id": "SNAP.calendar_and_schedule.current_event.is_ongoing", "action": "silence_call",
         "direction": "supports", "strength": "medium", "why": "y"}],
        "insufficient_evidence": False, "reason": None}
    seen = {}

    def fake_post(url, headers=None, json=None, timeout=None):
        seen.update(url=url, auth=headers["Authorization"], body=json)
        return FakeResponse("```json\n" + __import__("json").dumps(answer) + "\n```")

    monkeypatch.setattr(llm_client.requests, "post", fake_post)
    lab = labeler.OpenRouterLabeler(llm_client.OpenRouterClient(api_key="test-key", model="some/model"))
    snap = read_json(ROOT / "data/snapshots/snapshot_busy.json")
    out = predict(snap, JsonMemoryStore(str(ROOT / "data/persona_A")), lab)
    assert seen["url"].startswith("https://openrouter.ai/") and seen["auth"] == "Bearer test-key"
    assert seen["body"]["temperature"] == 0 and seen["body"]["model"] == "some/model"
    assert len(out.debug["contributions"]) == 2 and out.debug["label_errors"] == []


def test_client_needs_a_key(monkeypatch):
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    with pytest.raises(RuntimeError, match="OPENROUTER_API_KEY"):
        llm_client.OpenRouterClient()


def test_network_failure_degrades_gracefully(monkeypatch):
    def boom(*a, **k): raise llm_client.requests.ConnectionError("offline")
    monkeypatch.setattr(llm_client.requests, "post", boom)
    snap = read_json(ROOT / "data/snapshots/snapshot_busy.json")
    lab = labeler.OpenRouterLabeler(llm_client.OpenRouterClient(api_key="k"))
    out = predict(snap, JsonMemoryStore(str(ROOT / "data/persona_A")), lab)
    assert out.recommendations and "labeler failed" in out.debug["label_errors"][0]


def test_http_errors_say_what_went_wrong(monkeypatch):
    monkeypatch.setattr(llm_client.requests, "post", lambda *a, **k: FakeResponse("No auth credentials found", 401))
    with pytest.raises(RuntimeError, match="HTTP 401"):
        llm_client.OpenRouterClient(api_key="bad").complete_json("s", "u")