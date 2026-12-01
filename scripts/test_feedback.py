from prediction_block.apply_feedback import apply_feedback

feedback = {
    "schema_version": "1.0",
    "feedback_id": "FB_TEST_001",
    "prediction_id": "PRED_e8cc7bd6",
    "situation_id": "SIT_002",
    "user_id": "USER_001",
    "received_at": "2026-12-01T10:00:00+00:00",
    "executed_action": {
        "action_id": "ACT_001",
        "action_type": "send_message",
        "parameters": {"recipient_id": "PERSON_001", "channel": "whatsapp"},
        "executed_automatically": False,
    },
    "user_response": {
        "type": "modified",
        "final_draft": "Hey Rahul, in a meeting, will call you at 11!",
    },
    "rating": 4,
    "comment": "test comment",
    "execution_status": "success",
    "failure_reason": None,
}

result = apply_feedback(
    "output/predictions.jsonl",
    feedback,
    orphan_path="output/orphan_feedback.jsonl",
)
print(result)