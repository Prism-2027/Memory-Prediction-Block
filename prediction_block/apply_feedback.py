"""
apply_feedback.py
Action Block ka feedback Prediction Block ke log mein update karta hai.

Log format: JSONL (ek line = ek prediction record).
Match key: prediction_id
"""

import json
import os
import tempfile
from datetime import datetime, timezone

MAX_COMMENT_LEN = 500
VALID_RESPONSE_TYPES = {"accepted", "modified", "rejected", "chose_other", "ignored"}


def _now():
    return datetime.now(timezone.utc).isoformat()


def _load(path):
    if not os.path.exists(path):
        return []
    records = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def _save_atomic(path, records):
    """Poori file temp mein likh ke replace karo, taaki beech mein crash ho to log na toote."""
    folder = os.path.dirname(os.path.abspath(path))
    fd, tmp = tempfile.mkstemp(dir=folder, suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            for r in records:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        os.replace(tmp, path)
    except Exception:
        if os.path.exists(tmp):
            os.remove(tmp)
        raise


def _clean_comment(raw):
    """None / khali string -> None. Lamba ho to cut."""
    if raw is None:
        return None
    text = str(raw).strip()
    if not text:
        return None
    return text[:MAX_COMMENT_LEN]


def compute_outcome(record, feedback):
    """recommendations list aur feedback ko compare karke outcome banata hai."""
    actual_id = (feedback.get("executed_action") or {}).get("action_id")

    # Asli log mein recommendations record["prediction"] ke andar hain.
    recs = (
        (record.get("prediction") or {}).get("recommendations")
        or record.get("recommendations")  # flat format ke liye fallback
        or []
    )

    rank = None
    for rec in recs:
        if rec.get("action_id") == actual_id:
            rank = rec.get("rank")
            break

    response_type = (feedback.get("user_response") or {}).get("type")

    return {
        "top1_correct": rank == 1,
        "rank_of_actual_action": rank,  # None agar action recommendations mein tha hi nahi
        "in_top3": rank is not None and rank <= 3,
        "draft_edited": response_type == "modified",
        "rating": feedback.get("rating"),
        "has_comment": feedback.get("comment") is not None,
    }


def apply_feedback(log_path, feedback, orphan_path="orphan_feedback.jsonl"):
    """
    Returns: "updated" | "orphan" | "invalid"
    """
    # 1. Validation
    pred_id = feedback.get("prediction_id")
    actual_id = (feedback.get("executed_action") or {}).get("action_id")
    if not pred_id or not actual_id:
        return "invalid"

    rtype = (feedback.get("user_response") or {}).get("type")
    if rtype is not None and rtype not in VALID_RESPONSE_TYPES:
        return "invalid"

    # 2. Comment normalize (field na ho tab bhi chalega)
    feedback = dict(feedback)
    feedback["comment"] = _clean_comment(feedback.get("comment"))

    # 3. Record dhundo
    records = _load(log_path)
    target = next((r for r in records if r.get("prediction_id") == pred_id), None)

    if target is None:
        # Chup-chaap drop nahi karna, alag file mein rakho
        with open(orphan_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(feedback, ensure_ascii=False) + "\n")
        return "orphan"

    # 4. Purana feedback (agar tha) history mein
    if "feedback" in target:
        target.setdefault("feedback_history", []).append(target["feedback"])

    # 5. Sirf yeh fields badlenge. recommendations / confidence / debug ko touch nahi karna.
    target["status"] = "feedback_received"
    target["updated_at"] = _now()
    target["feedback"] = feedback
    target["outcome"] = compute_outcome(target, feedback)

    _save_atomic(log_path, records)
    return "updated"


if __name__ == "__main__":
    # Quick demo
    sample_fb = {
        "schema_version": "1.0",
        "feedback_id": "FB_001",
        "prediction_id": "PRED_e8cc7bd6",
        "situation_id": "SIT_002",
        "user_id": "USER_001",
        "received_at": _now(),
        "executed_action": {
            "action_id": "ACT_001",
            "action_type": "send_message",
            "parameters": {"recipient_id": "PERSON_001", "channel": "whatsapp"},
            "executed_automatically": False,
        },
        "user_response": {"type": "modified", "final_draft": "Hey Rahul, in a meeting, call you at 11!"},
        "rating": 4,
        "comment": "Meeting mein tha, message bhejna sahi tha",
        "execution_status": "success",
        "failure_reason": None,
    }
    print(apply_feedback("prediction_log.jsonl", sample_fb))