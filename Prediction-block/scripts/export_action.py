"""Run one prediction (real LLM + RAG), write what the action block receives, and log it.

  python scripts/export_action.py --snapshot data/snapshots/snapshot_busy.json --store mongo
  python scripts/export_action.py --snapshot-id SIT_023 --store mongo   (snapshot from PersonaMemory.Situation_Snapshot)
  python scripts/export_action.py --snapshot data/snapshots/snapshot_busy.json --memory data/persona_A
  python scripts/export_action.py ... --schema-module action_schema   (validate against the action block's schema file)

Writes (UTF-8) into --out-dir (default: output):
  prediction_output.json    everything the predictor produced, incl. refusal and debug (the source of truth)
  action_block_input.json   the same prediction shaped for the action block (top 3 actions + extras)
  predictions.jsonl         append-only log of every run (see prediction_log.py); --no-log to skip
--schema-module is the NAME of the action block's schema file without .py (put that file in this folder).
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))   # run from anywhere: finds the prediction_code package

import argparse
import importlib
import json
import os
import sys
from pathlib import Path

from dotenv import load_dotenv
from pydantic import ValidationError

from prediction_code.action_block_adapter import to_action_block
from prediction_code.engine import build_engine
from prediction_code.memory_loader import read_json
from prediction_code.snapshot_source import load_snapshot_from_mongo
from prediction_code.predict import predict
from prediction_code.prediction_log import DuplicateSituationError, JsonlPredictionLog, make_record


def validate_with(module_name, snapshot, payload) -> bool:
    try:
        mod = importlib.import_module(module_name)
    except ImportError:
        print(f"\nschema check skipped: cannot import '{module_name}' (copy the action block's schema "
              f"file into this folder and pass its name without .py)")
        return True
    ok = True
    checks = [("SituationSnapshot", snapshot), ("RecommendedActionBatch", payload),
              ("DecisionContext", payload["decision_context"])]
    print()
    for cls_name, data in checks:
        cls = getattr(mod, cls_name, None)
        if cls is None:
            print(f"schema check {cls_name}: class not found in {module_name}, skipped")
            continue
        try:
            cls.model_validate(data)
            print(f"schema check {cls_name}: OK")
        except ValidationError as exc:
            ok = False
            print(f"schema check {cls_name}: FAILS")
            for err in exc.errors():
                print("   -", ".".join(str(x) for x in err["loc"]), "|", err["msg"])
    return ok


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--snapshot", default="", help="snapshot JSON file")
    ap.add_argument("--snapshot-id", default="",
                    help="read the snapshot with this situation_id from MongoDB Situation_Snapshot (needs --store mongo)")
    ap.add_argument("--memory", default="", help="folder with EP_/VAL_/REL_ json files (not needed with --store mongo)")
    ap.add_argument("--store", choices=["json", "mongo"], default="json")
    ap.add_argument("--embedder", choices=["local", "none"], default="local")
    ap.add_argument("--out-dir", default="output")
    ap.add_argument("--no-log", action="store_true", help="do not append to predictions.jsonl")
    ap.add_argument("--mongo-log", action="store_true",
                    help="also append to MongoDB PredictionLog (automatic with --store mongo)")
    ap.add_argument("--schema-module", default=None)
    a = ap.parse_args()
    load_dotenv()
    if bool(a.snapshot) == bool(a.snapshot_id):
        sys.exit("error: give exactly one of --snapshot <file> or --snapshot-id <situation_id>")
    if a.snapshot_id and a.store != "mongo":
        sys.exit("error: --snapshot-id needs --store mongo")
    if a.store == "json" and not a.memory:
        sys.exit("error: --memory <folder> is required with --store json")
    try:
        snapshot = read_json(a.snapshot) if a.snapshot else load_snapshot_from_mongo(a.snapshot_id)
        store, labeler, drafter = (build_engine(a.memory, a.embedder, a.store) if a.store != "json"
                                   else build_engine(a.memory, a.embedder))
    except (OSError, ValueError, RuntimeError, KeyError) as exc:
        sys.exit(f"error: {exc}")

    out = predict(snapshot, store, labeler, drafter)
    payload = to_action_block(out, snapshot)

    d = Path(a.out_dir)
    d.mkdir(parents=True, exist_ok=True)
    (d / "prediction_output.json").write_text(out.model_dump_json(indent=2), encoding="utf-8")
    (d / "action_block_input.json").write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    logged = False
    if not a.no_log:
        model = getattr(getattr(labeler, "client", None), "model", None) or os.environ.get("PREDICTOR_MODEL")
        try:
            JsonlPredictionLog(str(d / "predictions.jsonl")).append(
                make_record(out, snapshot, payload, a.store, a.embedder, model))
            logged = True
        except DuplicateSituationError as exc:      # one situation = one prediction: nothing is written twice
            print(f"NOT logged: {exc}")
    # MongoDB prediction log: always on when the memory comes from MongoDB (--store mongo), or when --mongo-log
    if (a.mongo_log or a.store == "mongo") and not a.no_log:
        from prediction_code.prediction_log import MongoPredictionLog
        try:
            MongoPredictionLog().append(make_record(out, snapshot, payload, a.store, a.embedder,
                getattr(getattr(labeler, "client", None), "model", None) or os.environ.get("PREDICTOR_MODEL")))
            print(f"logged to MongoDB PredictionLog (prediction_id {out.prediction_id})")
        except DuplicateSituationError as exc:
            print(f"NOT logged to MongoDB: {exc}")
        except Exception as exc:
            print(f"WARNING: MongoDB log failed: {exc}")

    pred = payload["prediction"]
    print(f"{out.situation_id}: status={pred['status']}  confidence={pred['confidence']:.2f}  actionable={pred['actionable']}")
    for r in payload["recommended_actions"]:
        flag = f"  [needs approval: {r['confirmation_rule']}]" if r["needs_confirmation"] else ""
        print(f"  #{r['rank']} {r['action_type']:<24} {r['preference_score']:.2f}{flag}")
        if r["draft"]:
            print(f"      draft [{r['draft_source']}]: \"{r['draft']}\"")
    if pred["status"] == "refused":
        print("  refused because:", "; ".join(pred["refusal"]["reasons"]))
    if pred["dropped_below_top_3"]:
        print("  not sent to the action block (below top 3):", ", ".join(pred["dropped_below_top_3"]))
    if not pred["actionable"]:
        print("  WARNING: fewer than 3 recommendations, the action block's schema will reject this")
    problems = out.debug.get("label_errors", []) + out.debug.get("draft_problems", [])
    if problems:
        print("  LLM problems:", "; ".join(problems))
    print(f"\nwrote {d / 'prediction_output.json'}\nwrote {d / 'action_block_input.json'}")
    if logged:
        print(f"logged to {d / 'predictions.jsonl'} (prediction_id {out.prediction_id})")
    if a.schema_module:
        sys.exit(0 if validate_with(a.schema_module, snapshot, payload) else 1)



if __name__ == "__main__":
    main()