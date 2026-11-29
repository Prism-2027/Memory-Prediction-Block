import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
mongomock = pytest.importorskip("mongomock")
from scripts import inspect_mongo
from prediction_block.memory_loader import JsonMemoryStore


def test_report_lists_collections_fields_and_adapter_check():
    store = JsonMemoryStore(str(ROOT / "data" / "persona_A"))
    client = mongomock.MongoClient()
    client["persona"]["episodes"].insert_one(store.episodes[0])
    client["persona"]["values"].insert_one(store.values[0])
    client["persona"]["odd"].insert_one({"hello": "world"})
    client["persona"]["values"].update_one({}, {"$unset": {"priority_weight": ""}})
    text = "\n".join(inspect_mongo.describe(client))
    assert "DATABASE persona" in text and "collection episodes: 1 documents" in text
    assert "recognised as: episode" in text and "recognised as: value" in text
    assert "adapter names NOT found in this sample: priority" in text      # renamed/missing field is reported
    assert "hello" in text and "world" not in text                          # names only, never values
