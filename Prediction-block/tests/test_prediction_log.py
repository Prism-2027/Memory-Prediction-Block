import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from prediction_code.action_block_adapter import to_action_block
from fakes import FakeDrafter, FakeLabeler
from prediction_code.memory_loader import JsonMemoryStore, read_json
from prediction_code.predict import predict
from prediction_code.prediction_log import (DuplicateFeedbackError, DuplicateSituationError, JsonlPredictionLog,
                                            make_record)
import pytest


def test_one_situation_gets_one_prediction(tmp_path):
    log = JsonlPredictionLog(str(tmp_path / 'p.jsonl'))
    first = log_one(log, 'snapshot_busy', 'persona_B')
    s, out, payload = run('snapshot_busy', 'persona_B')                      # same situation_id again
    with pytest.raises(DuplicateSituationError):
        log.append(make_record(out, s, payload, 'json', 'none', 'm'))
    assert [p['prediction_id'] for p in log.predictions()] == [first.prediction_id]


def run(snap, persona="persona_A"):
    s = read_json(ROOT / "data/snapshots" / f"{snap}.json")
    out = predict(s, JsonMemoryStore(str(ROOT / "data" / persona)), FakeLabeler(), FakeDrafter())
    return s, out, to_action_block(out, s)


def log_one(log, snap, persona="persona_A"):
    s, out, payload = run(snap, persona)
    log.append(make_record(out, s, payload, "json", "none", "some/model"))
    return out


def test_prediction_is_stored_with_its_refusal_and_inputs(tmp_path):
    log = JsonlPredictionLog(str(tmp_path / "deep" / "predictions.jsonl"))      # folder is created
    out = log_one(log, "snapshot_sparse")                                       # refused: not enough fields
    rec = log.get(out.prediction_id)
    assert rec["prediction"]["status"] == "refused" and rec["prediction"]["refusal"]["reasons"]
    assert rec["run"] == {"memory_source": "json", "embedder": "none", "model": "some/model", "schema_version": out.schema_version}
    assert rec["snapshot"]["situation_id"] == out.situation_id and rec["action_block_input"]["prediction"]["status"] == "refused"
    assert rec["outcome"] is None                                              # the user has not acted yet


def test_outcome_is_matched_to_the_prediction(tmp_path):
    log = JsonlPredictionLog(str(tmp_path / "p.jsonl"))
    out = log_one(log, "snapshot_busy", "persona_B")                           # predicted: silence_call
    assert out.top_predicted_action.action_type == "silence_call"
    log.record_outcome(out.prediction_id, "silence_call", 4, "ok")
    oc = log.get(out.prediction_id)["outcome"]
    assert oc["top1_matched"] is True and oc["user_feedback_score"] == 4
    with pytest.raises(DuplicateFeedbackError):                                # one prediction = one feedback
        log.record_outcome(out.prediction_id, "answer_call", 2)
    oc = log.get(out.prediction_id)["outcome"]
    assert oc["top1_matched"] is True and oc["selected_action_type"] == "silence_call"


def test_refused_prediction_has_no_top1_to_match(tmp_path):
    log = JsonlPredictionLog(str(tmp_path / "p.jsonl"))
    out = log_one(log, "snapshot_sparse")
    log.record_outcome(out.prediction_id, "silence_call")
    assert log.get(out.prediction_id)["outcome"]["top1_matched"] is None


def test_log_is_append_only_and_survives_a_damaged_line(tmp_path):
    path = tmp_path / "p.jsonl"
    log = JsonlPredictionLog(str(path))
    a = log_one(log, "snapshot_sparse")
    with path.open("a", encoding="utf-8") as f:
        f.write('{"type": "prediction", "predic\n')                           # half-written line
    b = log_one(log, "snapshot_busy", "persona_B")
    ids = [p["prediction_id"] for p in log.predictions()]
    assert ids == [a.prediction_id, b.prediction_id]
    assert path.read_text(encoding="utf-8").count("\n") == 3                   # nothing was rewritten


def test_missing_log_file_reads_as_empty(tmp_path):
    log = JsonlPredictionLog(str(tmp_path / "nothing.jsonl"))
    assert log.predictions() == [] and log.get("PRED_x") is None