"""MongoMemoryStore against an in-memory fake Mongo (mongomock) shaped like the PersonaMemory database."""
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
mongomock = pytest.importorskip("mongomock")
from fakes import FakeDrafter, FakeLabeler
from prediction_block.memory_loader import JsonMemoryStore, MongoMemoryStore, read_json
from prediction_block.predict import predict

SNAP = read_json(ROOT / "data/snapshots/snapshot_busy.json")
PA = ROOT / "data/persona_A"


def seed(client, with_rules=True):
    db = client["PersonaMemory"]
    val = read_json(PA / "VAL_003.json")
    rules = val.pop("hard_rules")["rules"]                     # new layout: rules are NOT inside the value
    val["category"] = "soft_rule"
    ep = read_json(PA / "EP_045.json")
    ep["timestamp"] = datetime(2026, 11, 26, 9, 0, tzinfo=timezone.utc)   # Mongo gives a datetime, not a string
    db["Value_Model"].insert_one(val)
    db["Episodic_Memory"].insert_one(ep)
    db["Relationship_Memory"].insert_one(read_json(PA / "REL_USER001_PERSON001.json"))
    if with_rules:
        db["Hard_Rules"].insert_one({"_id": "HR_SET_1", "category": "hard_rule", "formula": "x",
                                     "override_priority": 1, "rules": [
            {**r, "precedence_score": 0.9, "scoring_breakdown": {"severity": 3}} for r in rules]})
    return client


def test_mongo_store_gives_the_same_answer_as_the_json_folder():
    mongo = MongoMemoryStore(client=seed(mongomock.MongoClient()))
    assert (len(mongo.values), len(mongo.episodes), len(mongo.relationships)) == (1, 1, 1)
    a = predict(SNAP, mongo, FakeLabeler(), FakeDrafter())
    b = predict(SNAP, JsonMemoryStore(str(PA)), FakeLabeler(), FakeDrafter())
    assert [(r.action_type, r.preference_score, r.needs_confirmation) for r in a.recommendations] == \
           [(r.action_type, r.preference_score, r.needs_confirmation) for r in b.recommendations]
    assert a.status == b.status and a.confidence == b.confidence


def test_hard_rules_come_from_the_Hard_Rules_collection():
    out = predict(SNAP, MongoMemoryStore(client=seed(mongomock.MongoClient())), FakeLabeler(), FakeDrafter())
    send = next(r for r in out.recommendations if r.action_type == "send_message")
    assert send.needs_confirmation and send.confirmation_rule == "HR_003"


def test_missing_hard_rules_are_reported_not_silent():
    with pytest.warns(UserWarning, match="hard rules"):
        store = MongoMemoryStore(client=seed(mongomock.MongoClient(), with_rules=False))
    assert store.load_errors and "Hard_Rules" in store.load_errors[0]
    assert store.get_hard_rules("USER_001") == []


def test_datetime_from_mongo_becomes_a_string():
    ep = MongoMemoryStore(client=seed(mongomock.MongoClient())).episodes[0]
    assert ep["timestamp"] == "2026-11-26T09:00:00+00:00"
    json.dumps(ep)                                             # prompt building needs plain JSON


def test_rule_document_for_another_user_is_ignored():
    c = seed(mongomock.MongoClient())
    c["PersonaMemory"]["Hard_Rules"].insert_one({"_id": "X", "user_id": "USER_999",
                                                 "rules": [{"rule_id": "HR_005", "rule": "x"}]})
    ids = [r["rule_id"] for r in MongoMemoryStore(client=c).get_hard_rules("USER_001")]
    assert "HR_005" in ids                                     # from the global document
    c["PersonaMemory"]["Hard_Rules"].delete_one({"_id": "HR_SET_1"})
    assert MongoMemoryStore(client=c).get_hard_rules("USER_001") == []


def test_no_uri_gives_a_clear_error(monkeypatch):
    monkeypatch.delenv("MONGODB_URI", raising=False)
    with pytest.raises(RuntimeError, match="MONGODB_URI"):
        MongoMemoryStore()
