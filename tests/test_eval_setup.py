"""The eval scenarios point at real files, and the labeler prompt carries the two rules added after the first Mongo run."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from prediction_block import labeler
from prediction_block import snapshot_utils as su
def test_scenarios_point_at_existing_snapshots_and_valid_actions():
    sc = json.loads((ROOT / "eval/scenarios.json").read_text(encoding="utf-8"))["scenarios"]
    assert len(sc) >= 6
    actions = {"send_message", "silence_call", "send_watch_notification", "answer_call", "refuse", None}
    for s in sc:
        assert (ROOT / s["snapshot"]).is_file(), s["snapshot"]
        assert s["expected_top_action"] in actions
        assert s.get("store") == "mongo" or (ROOT / s["memory"]).is_dir()


def test_new_snapshots_differ_where_intended():
    load = lambda n: json.loads((ROOT / f"data/snapshots/{n}.json").read_text(encoding="utf-8"))
    d, m, f = load("snapshot_driving"), load("snapshot_mom_meeting"), load("snapshot_first_call")
    assert su.flatten_snapshot(d)["SNAP.location_and_mobility.travel_mode"] == "driving"
    assert m["communication"]["phone_call"]["caller_id"] == "PERSON_002"
    assert f["communication"]["phone_call"]["call_frequency"] == 1
    assert len({d["situation_id"], m["situation_id"], f["situation_id"]}) == 3


def test_prompt_asks_for_snapshot_labels_and_blocks_stretched_evidence():
    p = labeler.SYSTEM_PROMPT
    assert "describe the USER'S STATE" in p and "SNAP.* ids" in p
    assert "it never opposes silence_call" in p and "Do NOT cite" in p
    assert "usually answers calls" in p and "does NOT support send_message" in p
    assert "Never cite EP_* ids" in p                       # old safety rule is still there
