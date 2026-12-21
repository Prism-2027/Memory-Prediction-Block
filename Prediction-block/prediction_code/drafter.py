"""Writes the ENGLISH message for a send_message / draft_reply recommendation (a second, separate LLM call).

The LLM only gets facts that code collected from the snapshot (is the user in a meeting? when
are they free?). Code then rejects drafts that invent times, places or situations, and falls back
to a plain English sentence if the LLM keeps failing (marked draft_source = "template_fallback").
Nothing is ever sent from here: HR_003 makes the action block ask the user first.
"""
import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Set, Tuple

from prediction_code import config
from prediction_code import schema_adapter as A
from prediction_code import snapshot_utils as su
from prediction_code.llm_client import OpenRouterClient
from prediction_code.retrieval import MemoryBundle


@dataclass
class DraftResult:
    text: str
    source: str                                   # "llm" or "template_fallback"
    problems: List[str] = field(default_factory=list)


SYSTEM_PROMPT = """You write ONE short text message that a person's digital twin proposes to send on
the person's behalf. The person reads and approves it before anything is sent.

RULES:
1. English only. 1 or 2 short sentences, under 200 characters.
2. Use ONLY the facts listed under FACTS. Do not invent reasons, places, activities, names, times,
   promises or details. If no callback time is given, do not mention any time or number.
3. Follow the TONE. It must sound like a real person wrote it, never like an automatic reply.
   No emojis, no placeholders such as [time], no signature.
4. Address the person named in RECIPIENT naturally (the first name is fine).
5. Output ONLY JSON: {"message": "<the message>"}"""

# situation flag (from snapshot_utils.FLAG_RULES) -> the one fact the message may state
SITUATION_FACTS = [
    ("driving", "The user is driving and cannot talk"),
    ("in_exam", "The user is in an exam and cannot talk"),
    ("sleeping", "The user is asleep"),
    ("in_meeting", "The user is in a meeting and cannot talk right now"),
]
# words that state a situation; each is allowed only if its fact is present (None = never allowed)
SITUATION_WORDS = {
    "meeting": "in_meeting", "driving": "driving", "drive": "driving", "exam": "in_exam",
    "asleep": "sleeping", "sleeping": "sleeping",
    "office": None, "gym": None, "class": None, "lecture": None, "hospital": None, "flight": None,
    "airport": None, "dinner": None, "lunch": None, "traffic": None, "shopping": None,
}


# ---- Per situation_subtype: who the draft goes to, what it is for, which facts the code may state.
# incoming_call keeps the original behaviour (no PURPOSE line). A subtype that is not listed here is treated like a call.
RECIPIENT_DEFAULT = {"incoming_call": "the caller", "incoming_message": "the sender",
                     "upcoming_conflict": "the person waiting for the user"}
PURPOSE = {
    "incoming_message": "Reply to a message the person sent. Say you saw it and that you will reply properly later. "
                        "You do NOT know what the message says: do not answer it, do not guess its topic, do not promise anything.",
    "upcoming_conflict": "Tell the person that you may be a few minutes late to the meeting. "
                         "Do not give a number of minutes and do not give a reason.",
}
# words that are normally forbidden (SITUATION_WORDS) but belong to this subtype
ALLOWED_WORDS = {"upcoming_conflict": {"meeting"}}


def free_time(snapshot: Dict[str, Any]) -> Optional[str]:
    """When the current calendar event ends, e.g. '11:00 AM'. Only if it is ongoing and still in the future."""
    end = su.parse_time(A.get("snapshot", snapshot, "event_end"))
    if end is None or not A.get("snapshot", snapshot, "event_ongoing") or end <= su.snapshot_time(snapshot):
        return None
    return end.strftime("%I:%M %p").lstrip("0")


def _subtype(snapshot: Dict[str, Any]) -> Optional[str]:
    return A.get("snapshot", snapshot, "situation_subtype")


def build_facts(snapshot: Dict[str, Any], flags: Set[str]) -> Tuple[List[str], Optional[str], Optional[str]]:
    """(facts the message may state, active situation flag, callback time). Facts depend on the situation_subtype."""
    subtype = _subtype(snapshot)
    if subtype == "upcoming_conflict":              # the only fact: the user may be late
        return ["The user may be a few minutes late to an upcoming meeting"], None, None
    situation = next((f for f, _ in SITUATION_FACTS if f in flags), None)
    if subtype == "incoming_message":
        facts = [dict(SITUATION_FACTS)[situation] if situation else "The user cannot reply properly right now"]
    else:
        facts = [dict(SITUATION_FACTS)[situation]] if situation else ["The user cannot talk right now"]
    time = free_time(snapshot)
    if time:
        facts.append(f"The user expects to be free around {time}")
    return facts, situation, time


def fallback_message(time: Optional[str], subtype: Optional[str] = None) -> str:
    when = f"around {time}" if time else "as soon as I'm free"
    if subtype == "incoming_message":
        return f"Got your message. I can't reply properly right now, but I'll get back to you {when}."
    if subtype == "upcoming_conflict":
        return "Sorry, I may be a few minutes late to the meeting. I'll join as soon as I can."
    return f"I can't talk right now, but I'll call you back {when}."


def validate_draft(text: Any, time: Optional[str], situation: Optional[str],
                   allowed_words: Set[str] = frozenset()) -> Tuple[Optional[str], List[str]]:
    """Return (clean text, []) if the draft is acceptable, else (None, [problems])."""
    if not isinstance(text, str) or not text.strip():
        return None, ["the message is empty"]
    t = re.sub(r"\s+", " ", text).strip().strip('"').strip()
    problems: List[str] = []
    if len(t) > config.MAX_DRAFT_CHARS:
        problems.append(f"too long ({len(t)} characters, max {config.MAX_DRAFT_CHARS})")
    if re.search(r"[\[\]{}<>]", t):
        problems.append("contains a placeholder or brackets")
    allowed_numbers = set(re.findall(r"\d+", time)) if time else set()
    if any(n not in allowed_numbers for n in re.findall(r"\d+", t)):
        problems.append("mentions a time or number that is not in the facts")
    if any(c.isalpha() and ord(c) > 0x024F for c in t):
        problems.append("is not English (contains non-Latin letters)")
    if any(ord(c) >= 0x2600 for c in t):
        problems.append("contains an emoji or symbol")
    for word in re.findall(r"[a-z]+", t.lower()):
        if word in SITUATION_WORDS and SITUATION_WORDS[word] != situation and word not in allowed_words:
            problems.append(f"mentions '{word}' but the facts do not say that")
    return (None, problems) if problems else (t, [])


def build_user_prompt(snapshot: Dict[str, Any], bundle: MemoryBundle, facts: List[str],
                      time: Optional[str], previous_problems: Optional[List[str]] = None) -> str:
    rel = bundle.relationship
    subtype = _subtype(snapshot)
    name = (A.get("relationship", rel, "name") if rel else None) or RECIPIENT_DEFAULT.get(subtype, "the caller")
    role = (A.get("relationship", rel, "role") if rel else None) or "contact"
    tones = [t for t in (A.get("value", v, "tone") for v in bundle.values) if t]
    guides = [g for g in (A.get("value", v, "preferred_action") for v in bundle.values) if g]
    lines = [f"RECIPIENT: {name} ({role})"]
    if subtype in PURPOSE:
        lines.append(f"PURPOSE: {PURPOSE[subtype]}")
    lines.append(f"TONE: {'; '.join(tones) or 'warm and brief'}")
    if guides:
        lines.append(f"STYLE GUIDE FROM THE USER'S VALUES: {'; '.join(guides)}")
    lines.append("FACTS (the only things you may state):\n" + "\n".join(f"- {f}" for f in facts))
    lines.append(f"CALLBACK TIME: around {time}" if time else "CALLBACK TIME: none (do not mention any time)")
    if previous_problems:
        lines.append("Your previous message had these problems, fix them:\n- " + "\n- ".join(previous_problems))
    return "\n".join(lines)


class OpenRouterDrafter:
    def __init__(self, client: Optional[OpenRouterClient] = None):
        self.client = client or OpenRouterClient()

    def draft(self, snapshot: Dict[str, Any], bundle: MemoryBundle) -> DraftResult:
        subtype = _subtype(snapshot)
        facts, situation, time = build_facts(snapshot, bundle.flags)
        allowed = ALLOWED_WORDS.get(subtype, set())
        problems: List[str] = []
        previous: Optional[List[str]] = None
        for _ in range(config.DRAFT_MAX_ATTEMPTS):
            try:
                raw = self.client.complete_json(SYSTEM_PROMPT,
                                                build_user_prompt(snapshot, bundle, facts, time, previous))
                text = raw.get("message") if isinstance(raw, dict) else None
            except Exception as exc:                  # network, HTTP error, bad JSON
                problems.append(f"drafter failed: {exc}")
                break
            clean, probs = validate_draft(text, time, situation, allowed)
            if clean:
                return DraftResult(clean, "llm", problems)
            problems += probs
            previous = probs
        return DraftResult(fallback_message(time, subtype), "template_fallback", problems)