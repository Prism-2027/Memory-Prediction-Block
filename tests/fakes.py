"""Test doubles. Production code never imports this file: the real engine always uses the LLM."""
from typing import Any, Dict, List

from prediction_block import schema_adapter as A
from prediction_block.drafter import DraftResult


class FakeLabeler:
    """Keyword rules standing in for the LLM so tests run offline. NOT the real labeler."""

    def label(self, flat, bundle, actions, banned, previous_errors=None) -> Dict[str, Any]:
        types = {a["action_type"] for a in actions} - set(banned)
        ev: List[Dict[str, str]] = []

        def add(i, action, direction, strength, why):
            if action in types:
                ev.append({"id": i, "action": action, "direction": direction,
                           "strength": strength, "why": why})

        for v in bundle.values:
            vid, name = A.doc_id(v), A.get("value", v, "name")
            pref = str(A.get("value", v, "preferred_action", "")).lower()
            if "message" in pref:
                add(vid, "send_message", "supports", "high", f"{name} prefers a message")
            if "silence" in pref:
                add(vid, "silence_call", "supports", "high", f"{name} prefers silencing")
            if any("ignoring" in str(x).lower() for x in A.get("value", v, "avoid_actions", [])):
                add(vid, "silence_call", "opposes", "low", "value says avoid ignoring repeated calls")

        rel = bundle.relationship
        repeated = (flat.get(A.snap_id("call_frequency")) or 0) >= 2
        if rel:
            rid = A.doc_id(rel)
            pats = A.pattern_names(A.get("relationship", rel, "user_patterns")) \
                + A.pattern_names(A.get("relationship", rel, "other_patterns"))
            if "usually_answers_calls" in pats:
                add(rid, "answer_call", "supports", "medium", "user usually answers this person")
            if any(p.startswith("rarely_calls_unless_urgent") for p in pats) and repeated:
                add(rid, "answer_call", "supports", "medium", "rarely calls, so a repeat call is notable")
                add(rid, "send_watch_notification", "supports", "medium", "repeat call from a rare caller")

        key = A.snap_id("event_ongoing")
        if flat.get(key):
            add(key, "silence_call", "supports", "medium", "user is in an ongoing calendar event")
            add(key, "answer_call", "opposes", "medium", "user is in an ongoing calendar event")
        key = A.snap_id("stress")
        if str(flat.get(key, "")).lower() in ("high", "very_high"):
            add(key, "answer_call", "opposes", "low", "stress is high")
        return {"evidence": ev, "insufficient_evidence": not ev, "reason": None if ev else "no matching entries"}


class FakeDrafter:
    def draft(self, snapshot, bundle) -> DraftResult:
        return DraftResult("I can't talk right now, but I'll call you back as soon as I'm free.", "test", [])