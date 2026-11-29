"""Run one prediction with the real LLM (labels + English message) and RAG episode retrieval.

  python scripts/run_demo.py --snapshot data/snapshots/snapshot_busy.json --memory data/persona_A
  python scripts/run_demo.py ... --embedder none     (skip the embedding model)
  python scripts/run_demo.py ... --json              (full output incl. debug)

Needs .env with OPENROUTER_API_KEY (and PREDICTOR_MODEL).
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))   # run from anywhere: finds the prediction_block package

import argparse
import sys

from dotenv import load_dotenv

from prediction_block.engine import build_engine
from prediction_block.memory_loader import read_json
from prediction_block.predict import predict


def main():
    if hasattr(sys.stdout, "reconfigure"):          # Windows consoles default to cp1252
        sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--snapshot", required=True)
    ap.add_argument("--memory", default="", help="folder with EP_/VAL_/REL_ json files (not needed with --store mongo)")
    ap.add_argument("--store", choices=["json", "mongo"], default="json", help="mongo = read memory from MongoDB (.env MONGODB_URI)")
    ap.add_argument("--embedder", choices=["local", "none"], default="local",
                    help="local = RAG with sentence-transformers (default), none = structured match only")
    ap.add_argument("--json", action="store_true", help="print full JSON incl. debug")
    a = ap.parse_args()
    load_dotenv()
    try:
        if a.store == "json" and not a.memory:
            sys.exit("error: --memory <folder> is required with --store json")
        snapshot = read_json(a.snapshot)
        store, labeler, drafter = build_engine(a.memory, a.embedder, a.store)
    except (OSError, ValueError, RuntimeError) as exc:
        sys.exit(f"error: {exc}")
    out = predict(snapshot, store, labeler, drafter)
    if a.json:
        print(out.model_dump_json(indent=2))
        return
    top = out.recommendations[0] if out.recommendations else None
    top_txt = f"  top-ranked={top.action_type}  action score={top.preference_score:.2f}" if top else ""
    print(f"{out.situation_id}: status={out.status}{top_txt}  confidence={out.confidence:.2f}")
    for r in out.recommendations:
        flag = f"  [needs approval: {r.confirmation_rule}]" if r.needs_confirmation else ""
        print(f"  #{r.rank} {r.action_type:<24} {r.preference_score:.2f}{flag}")
    if out.refusal.refused:
        print("  refused because:", "; ".join(out.refusal.reasons))
        if out.refusal.needed_info:
            print("  missing info   :", ", ".join(out.refusal.needed_info))
        if out.refusal.close_candidates:
            print("  could not separate:", " vs ".join(out.refusal.close_candidates))
    for r in out.recommendations:
        if r.draft:
            via = r.parameters.get("channel", "message")
            print(f'\n  message draft via {via} [{r.draft_source}]:\n    "{r.draft}"')
    problems = out.debug.get("label_errors", []) + out.debug.get("draft_problems", [])
    if problems:
        print("\n  LLM problems:", "; ".join(problems))


if __name__ == "__main__":
    main()