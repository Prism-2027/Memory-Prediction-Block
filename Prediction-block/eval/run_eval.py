"""Mini evaluation with the real LLM:  python eval/run_eval.py [--embedder local|none]
Prints each prediction (and the message draft), top-1 accuracy on labelled scenarios, and checks that
different personas on the SAME snapshot give different answers (if not, persona memory is not doing work)."""
import argparse
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from dotenv import load_dotenv

from prediction_block.engine import build_engine
from prediction_block.memory_loader import read_json
from prediction_block.predict import predict


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenarios", default=str(ROOT / "eval" / "scenarios.json"))
    ap.add_argument("--evidence", action="store_true", help="also print every label the LLM gave")
    ap.add_argument("--embedder", choices=["local", "none"], default="local")
    a = ap.parse_args()
    load_dotenv(ROOT / ".env")
    scenarios = read_json(a.scenarios)["scenarios"]

    hits = total = 0
    engines = {}                                    # one store per (store, memory): Mongo is read once
    by_snapshot = defaultdict(set)
    for sc in scenarios:
        snap = read_json(ROOT / sc["snapshot"])
        key = (sc.get("store", "json"), sc.get("memory", ""))
        if key not in engines:
            engines[key] = build_engine(str(ROOT / sc["memory"]) if sc.get("memory") else "", a.embedder, key[0])
        store, labeler, drafter = engines[key]
        out = predict(snap, store, labeler, drafter)
        got = "refuse" if out.status == "refused" else out.top_predicted_action.action_type
        by_snapshot[sc["snapshot"]].add(got)
        exp = sc.get("expected_top_action")
        mark = "unlabelled"
        if exp is not None:
            total += 1
            ok = (exp == got)
            hits += ok
            mark = "OK" if ok else f"MISS (expected {exp})"
        top = out.recommendations[0]
        print(f"- {sc['name']}\n    got={got}  top-ranked={top.action_type} {top.preference_score:.2f}"
              f"  confidence={out.confidence:.2f}  -> {mark}")
        if a.evidence:
            for c in out.debug.get("contributions", []):
                print(f"      label: {c['id'].split('.')[-1] if c['id'].startswith('SNAP') else c['id']:<28} "
                      f"{c['action']:<24} {c['direction']:<8} {c['strength']:<6} {c['contribution']:+.2f}")
            print(f"      snapshot facts cited: {len(out.signals_used)}   label errors: {len(out.debug.get('label_errors', []))}"
                  f"   suppressed values: {out.debug.get('suppressed_values', [])}")
        for r in out.recommendations:
            if r.draft:
                print(f'    message draft [{r.draft_source}]: "{r.draft}"')
    print(f"\ntop-1 accuracy on labelled scenarios: {hits}/{total}" if total else
          "\nno labelled scenarios yet: fill expected_top_action in eval/scenarios.json")
    for snap, answers in by_snapshot.items():
        n = sum(1 for s in scenarios if s["snapshot"] == snap)
        if n > 1:
            print(f"persona check for {Path(snap).name}: {len(answers)} distinct answers across {n} personas"
                  + ("" if len(answers) > 1 else "  <-- persona is NOT changing the prediction"))


if __name__ == "__main__":
    main()