"""Role rules: permissions by who is calling (config.ROLE_RULES)."""
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from prediction_block import config
import pytest
from prediction_block import rules
from fakes import FakeDrafter, FakeLabeler
from prediction_block.memory_loader import JsonMemoryStore, read_json
from prediction_block.predict import predict

ACTIONS = ["send_message", "silence_call", "send_watch_notification", "answer_call"]
MANAGER = {"identity": {"role": "manager"}, "scores": {"closeness": {"value": 0.5}, "trust": {"value": 0.6}, "importance": {"value": 0.7}}}
FRIEND = {"identity": {"role": "close_friend"}, "scores": {"closeness": {"value": 0.9}, "trust": {"value": 0.9}, "importance": {"value": 0.4}}}
RULES = [{"name": "work_superiors", "roles": ["manager", "boss"], "ban": ["silence_call"]}]


def apply(rel, rule_list=RULES):
    return rules.apply_role_rules(rel, ACTIONS, rules.RuleResult(), rule_list)


def test_a_listed_role_is_banned_and_others_are_not():
    res = apply(MANAGER)
    assert res.banned == {"silence_call": "ROLE_work_superiors"} and res.applied == ["ROLE_work_superiors"]
    assert apply(FRIEND).banned == {} and apply(None).banned == {}


def test_role_names_are_compared_loosely():
    for role in ("Manager", "BOSS", " boss "):
        assert apply({"identity": {"role": role}}).banned == {"silence_call": "ROLE_work_superiors"}


def test_any_role_name_works_not_only_manager():
    rl = [{"name": "family_elder", "roles": ["Grand Parent", "uncle"], "needs_confirmation": ["send_message"]}]
    res = apply({"identity": {"role": "grand-parent"}}, rl)
    assert res.needs_confirmation == {"send_message": "ROLE_family_elder"}


def test_score_based_rule_needs_no_role_name():
    rl = [{"name": "very_important", "min_importance": 0.65, "ban": ["silence_call"]}]
    assert apply(MANAGER, rl).banned == {"silence_call": "ROLE_very_important"}      # importance 0.7
    assert apply(FRIEND, rl).banned == {}                                           # importance 0.4


def test_role_and_score_must_both_hold():
    rl = [{"name": "close_work", "roles": ["manager"], "min_closeness": 0.8, "ban": ["silence_call"]}]
    assert apply(MANAGER, rl).banned == {}                                          # manager, closeness only 0.5


def test_existing_hard_rule_entry_is_kept_and_ban_beats_confirmation():
    base = rules.RuleResult(banned={"silence_call": "HR_015"}, needs_confirmation={"send_message": "HR_003"})
    rl = [{"name": "x", "roles": ["manager"], "ban": ["silence_call", "send_message"]}]
    res = rules.apply_role_rules(MANAGER, ACTIONS, base, rl)
    assert res.banned == {"silence_call": "HR_015", "send_message": "ROLE_x"} and res.needs_confirmation == {}


@pytest.mark.parametrize("bad", [
    {"rules": [{"name": "a", "roles": ["m"], "ban": ["silence_cal"]}]},                 # typo in the action
    {"rules": [{"name": "a", "ban": ["silence_call"]}]},                               # would hit every caller
    {"rules": [{"name": "a", "roles": ["m"]}]},                                         # does nothing
    {"rules": [{"name": "a", "roles": ["m"], "ban": ["silence_call"]}] * 2},            # duplicate name
    {"rules": [{"name": "a", "roles": ["m"], "min_trust": 7, "ban": ["silence_call"]}]},
    {"rules": [{"name": "a", "roles": ["m"], "bann": ["silence_call"]}]},               # unknown key
    {"rule": []},
])
def test_a_wrong_file_is_rejected_loudly(bad):
    with pytest.raises(ValueError):
        rules.validate_role_rules(bad)


def test_missing_file_means_no_rules_and_broken_json_is_an_error(tmp_path):
    assert rules.load_role_rules(str(tmp_path / "none.json")) == []
    f = tmp_path / "r.json"
    f.write_text("{not json", encoding="utf-8")
    with pytest.raises(ValueError):
        rules.load_role_rules(str(f))


def test_the_shipped_role_rules_file_is_valid():
    assert rules.load_role_rules()


def _persona_with_role(tmp_path, role):
    dst = tmp_path / "p"
    shutil.copytree(ROOT / "data" / "persona_A", dst)
    f = dst / "REL_USER001_PERSON001.json"
    d = json.loads(f.read_text(encoding="utf-8"))
    d["identity"]["role"] = role
    f.write_text(json.dumps(d), encoding="utf-8")
    return str(dst)


def test_prediction_for_a_listed_role_never_recommends_silence_call(tmp_path):
    snap = read_json(ROOT / "data/snapshots/snapshot_busy.json")
    out = predict(snap, JsonMemoryStore(_persona_with_role(tmp_path, "manager")), FakeLabeler(), FakeDrafter())
    assert "silence_call" not in [r.action_type for r in out.recommendations]
    assert [(b.action_type, b.rule_id) for b in out.blocked_actions] == [("silence_call", "ROLE_work_superiors")]


def test_same_situation_for_a_friend_can_still_silence(tmp_path):
    snap = read_json(ROOT / "data/snapshots/snapshot_busy.json")
    out = predict(snap, JsonMemoryStore(_persona_with_role(tmp_path, "close_friend")), FakeLabeler(), FakeDrafter())
    assert "silence_call" in [r.action_type for r in out.recommendations] and out.blocked_actions == []