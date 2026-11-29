import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


def test_predict_endpoint(monkeypatch):
    monkeypatch.chdir(ROOT)
    from fastapi.testclient import TestClient
    from prediction_block import api
    from fakes import FakeDrafter, FakeLabeler
    from prediction_block.memory_loader import JsonMemoryStore
    api._engine = (JsonMemoryStore(str(ROOT / "data/persona_A")), FakeLabeler(), FakeDrafter())
    snap = json.loads((ROOT / "data/snapshots/snapshot_busy.json").read_text(encoding="utf-8"))
    r = TestClient(api.app).post("/predict", json={"snapshot": snap})
    assert r.status_code == 200
    body = r.json()
    assert body["situation_id"] == "SIT_002" and len(body["recommendations"]) == 4