"""English message drafting: facts built by code, LLM text checked by code, mocked HTTP only."""
import json
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from prediction_block import config
from prediction_block import drafter
from prediction_block import labeler
from prediction_block import llm_client
from prediction_block import retrieval
from prediction_block.memory_loader import JsonMemoryStore, read_json
from prediction_block.predict import predict


def snap(name="snapshot_busy"):
    return read_json(ROOT / "data/snapshots" / f"{name}.json")


def bundle_for(s, persona="persona_A"):
    return retrieval.build_bundle(s, JsonMemoryStore(str(ROOT / "data" / persona)))


class StubClient:
    """Returns queued answers (or raises queued exceptions); records every prompt it was given."""
    def __init__(self, *answers): self.answers, self.prompts = list(answers), []
    def complete_json(self, system, user):
        self.prompts.append(user)
        a = self.answers.pop(0)
        if isinstance(a, Exception):
            raise a
        return a


# ---------- facts and time (built by code, never by the LLM)
def test_facts_for_busy_snapshot_include_meeting_and_free_time():
    s = snap()
    facts, situation, time = drafter.build_facts(s, bundle_for(s).flags)
    assert situation == "in_meeting" and time == "11:00 AM"
    assert facts == ["The user is in a meeting and cannot talk right now",
                     "The user expects to be free around 11:00 AM"]


def test_no_time_when_event_already_over_or_unknown():
    s = snap()
    s["timestamps"]["situation_detected_at"] = "2026-11-20T12:00:00+05:30"      # after the event ended
    assert drafter.free_time(s) is None
    facts, situation, time = drafter.build_facts(snap("snapshot_sparse"), set())
    assert facts == ["The user cannot talk right now"] and situation is None and time is None


# ---------- validation of the LLM's text
def test_good_message_passes_and_is_cleaned():
    ok, probs = drafter.validate_draft('  "Hi Rahul, I\'m in a meeting right now.\n  I\'ll call you around 11:00 AM."  ',
                                       "11:00 AM", "in_meeting")
    assert probs == [] and ok == "Hi Rahul, I'm in a meeting right now. I'll call you around 11:00 AM."


def test_bad_messages_are_rejected():
    bad = {
        "": "empty",
        "Call you at [time]": "placeholder",
        "I will call you at 11:30": "number",            # 11:30 is not the allowed time
        "Call you at 5": "number",
        "मैं बाद में कॉल करता हूँ": "not English",
        "Sorry, will call back soon 😊": "emoji",
        "I'm at the gym, will call later": "'gym'",
        "I'm driving, will call later": "'driving'",     # not driving in these facts
        "x" * 400: "too long",
    }
    for text, expect in bad.items():
        clean, probs = drafter.validate_draft(text, "11:00 AM", "in_meeting")
        assert clean is None and probs, text
    assert drafter.validate_draft("I'm in a meeting", None, "in_meeting")[0]
    assert drafter.validate_draft("I'm in a meeting", None, None)[0] is None       # 'meeting' not in the facts
    assert drafter.validate_draft("Call you at 11:00", None, "in_meeting")[0] is None   # no time was given


# ---------- the drafter flow
def test_prompt_contains_recipient_tone_facts_and_time():
    s = snap()
    p = drafter.build_user_prompt(s, bundle_for(s), *drafter.build_facts(s, bundle_for(s).flags)[::2])
    assert "RECIPIENT: Rahul (close_friend)" in p
    assert "warm, brief, reassuring, never robotic" in p
    assert "- The user is in a meeting and cannot talk right now" in p and "CALLBACK TIME: around 11:00 AM" in p
    s2 = snap("snapshot_sparse")
    p2 = drafter.build_user_prompt(s2, bundle_for(s2), ["The user cannot talk right now"], None)
    assert "CALLBACK TIME: none (do not mention any time)" in p2


def test_llm_message_used_when_valid():
    s = snap()
    c = StubClient({"message": "Hi Rahul, I'm in a meeting right now. I'll call you around 11:00 AM."})
    r = drafter.OpenRouterDrafter(c).draft(s, bundle_for(s))
    assert r.source == "llm" and r.problems == [] and "11:00 AM" in r.text


def test_invalid_first_answer_is_retried_with_the_problems():
    s = snap()
    c = StubClient({"message": "I'm at the gym, call you at 11:30"},
                   {"message": "Hi Rahul, I'm in a meeting. I'll call you around 11:00 AM."})
    r = drafter.OpenRouterDrafter(c).draft(s, bundle_for(s))
    assert r.source == "llm" and r.problems
    assert "previous message had these problems" in c.prompts[1] and "gym" in c.prompts[1]


def test_two_bad_answers_fall_back_to_plain_english():
    s = snap()
    c = StubClient({"message": "मैं बाद में कॉल करूँगा"}, {"message": "[time]"})
    r = drafter.OpenRouterDrafter(c).draft(s, bundle_for(s))
    assert r.source == "template_fallback" and r.text == "I can't talk right now, but I'll call you back around 11:00 AM."


def test_llm_failure_falls_back_and_says_why():
    s = snap("snapshot_sparse")
    r = drafter.OpenRouterDrafter(StubClient(RuntimeError("HTTP 401"))).draft(s, bundle_for(s))
    assert r.source == "template_fallback" and "drafter failed: HTTP 401" in r.problems[0]
    assert r.text == "I can't talk right now, but I'll call you back as soon as I'm free."


def test_non_json_answer_is_handled():
    s = snap()
    r = drafter.OpenRouterDrafter(StubClient(["not", "a dict"], {"oops": 1})).draft(s, bundle_for(s))
    assert r.source == "template_fallback"


# ---------- whole pipeline: real labeler + real drafter, only HTTP mocked
def test_full_pipeline_with_mocked_http(monkeypatch):
    labels = {"evidence": [
        {"id": "VAL_003", "action": "send_message", "direction": "supports", "strength": "high", "why": "reassure"},
        {"id": "REL_USER001_PERSON001", "action": "send_message", "direction": "supports", "strength": "medium",
         "why": "close friend"}], "insufficient_evidence": False, "reason": None}
    message = {"message": "Hi Rahul, I'm in a meeting right now. I'll call you around 11:00 AM."}
    calls = []

    class R:
        status_code = 200
        def __init__(self, body): self.text = body; self._b = body
        def json(self): return {"choices": [{"message": {"content": self._b}}]}

    def fake_post(url, headers=None, json=None, timeout=None):
        system = json["messages"][0]["content"]
        calls.append("labeler" if "Evidence Labeler" in system else "drafter")
        return R(__import__("json").dumps(labels if "Evidence Labeler" in system else message))

    monkeypatch.setattr(llm_client.requests, "post", fake_post)
    client = llm_client.OpenRouterClient(api_key="k", model="m")
    out = predict(snap(), JsonMemoryStore(str(ROOT / "data/persona_A")),
                  labeler.OpenRouterLabeler(client), drafter.OpenRouterDrafter(client))
    msg = out.recommendations[0]
    assert calls == ["labeler", "drafter"]
    assert msg.action_type == "send_message" and msg.needs_confirmation and msg.confirmation_rule == "HR_003"
    assert msg.draft == message["message"] and msg.draft_source == "llm"
    assert msg.parameters == {"recipient_id": "PERSON_001", "channel": "whatsapp"}


# ---------- RAG query text and engine
def test_rag_query_text_has_no_literal_none():
    sparse = retrieval.episode_context(snap("snapshot_sparse"), "PERSON_001", set(), "Rahul")
    assert sparse["text"] == "incoming_call | Rahul called 3 times"
    s = snap()
    busy = retrieval.episode_context(s, "PERSON_001", bundle_for(s).flags, "Rahul")
    assert busy["text"] == "incoming_call | meeting | high stress | Rahul called 3 times | during Project review"


def test_build_engine(monkeypatch):
    from prediction_block import engine
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    try:
        engine.build_engine(str(ROOT / "data/persona_A"), "none")
        assert False, "should need a key"
    except RuntimeError as exc:
        assert "OPENROUTER_API_KEY" in str(exc)
    monkeypatch.setenv("OPENROUTER_API_KEY", "k")
    store, lab, dr = engine.build_engine(str(ROOT / "data/persona_A"), "none")
    assert store.embedder is None and isinstance(lab, labeler.OpenRouterLabeler) and isinstance(dr, drafter.OpenRouterDrafter)