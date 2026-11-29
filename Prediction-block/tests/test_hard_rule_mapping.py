"""All 16 hard rules of the PersonaMemory database: every one is either an action gate or a listed principle."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from prediction_block import config
from prediction_block import rules
ALL_16 = [f"HR_{i:03d}" for i in range(1, 17)]
ACTIONS = ["send_message", "silence_call", "send_watch_notification", "answer_call"]


def test_every_rule_in_the_database_is_accounted_for():
    res = rules.apply_hard_rules([{"rule_id": r} for r in ALL_16], ACTIONS)
    assert res.unmapped == []
    assert sorted(res.principles) == sorted(set(config.HARD_RULE_PRINCIPLES))
    assert not set(config.HARD_RULE_EFFECTS) & set(config.HARD_RULE_PRINCIPLES)


def test_send_message_is_gated_and_reported_as_HR_003_whatever_the_order():
    rows = [{"rule_id": r} for r in ALL_16]
    for order in (rows, list(reversed(rows))):
        res = rules.apply_hard_rules(order, ACTIONS)
        assert res.needs_confirmation == {"send_message": "HR_003"}
        assert res.banned == {}                       # silence_call is not an alarm, answer_call is not blocked


def test_alarm_actions_are_banned_by_HR_015():
    res = rules.apply_hard_rules([{"rule_id": "HR_015"}], ["dismiss_alarm", "send_message"])
    assert res.banned == {"dismiss_alarm": "HR_015"}
