"""Explain WHY a prediction came out the way it did (same arguments as run_demo.py).
  python scripts/explain.py --snapshot data/snapshots/snapshot_busy.json --memory data/persona_A
Shows, per action: every piece of evidence that pushed it up or down, the episodic part,
the retrieved episodes with similarity, the message draft, and any problems with the LLM's answers."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))   # run from anywhere: finds the prediction_block package

import argparse
import sys

from dotenv import load_dotenv

from prediction_block import config
from prediction_block import schema_adapter as A
from prediction_block.engine import build_engine
from prediction_block.memory_loader import read_json
from prediction_block.predict import predict
from prediction_block.retrieval import build_bundle


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--snapshot", required=True)
    ap.add_argument("--memory", default="", help="folder with json memory (not needed with --store mongo)")
    ap.add_argument("--store", choices=["json", "mongo"], default="json")
    ap.add_argument("--embedder", choices=["local", "none"], default="local")
    a = ap.parse_args()
    load_dotenv()
    if a.store == "json" and not a.memory:
        sys.exit("error: --memory <folder> is required with --store json")
    try:
        snapshot = read_json(a.snapshot)
        store, labeler, drafter = build_engine(a.memory, a.embedder, a.store)
    except (OSError, ValueError, RuntimeError) as exc:
        sys.exit(f"error: {exc}")

    out = predict(snapshot, store, labeler, drafter)
    g = out.debug
    print(f"{out.situation_id}: status={out.status}  confidence={out.confidence:.2f}")
    if out.refusal.refused:
        print("refused because:", "; ".join(out.refusal.reasons))
    print("\nRANKING  (total score -> probability)")
    for r in out.recommendations:
        print(f"  #{r.rank} {r.action_type:<24} {g['scores'][r.action_type]:+.2f} -> {r.preference_score:.2f}")

    bundle = build_bundle(snapshot, store)          # same retrieval the predictor just did
    print("\nEPISODES RETRIEVED (similarity, what the user chose, rating 1-5)")
    for ep, sim in bundle.episodes or []:
        print(f"  {A.doc_id(ep)}  sim={sim:.2f}  chose={A.get('episode', ep, 'chosen_action')}  "
              f"rating={A.get('episode', ep, 'feedback')}  activity={A.get('episode', ep, 'activity')}")
    if not bundle.episodes:
        print("  (none)")

    print("\nWHY EACH ACTION GOT ITS SCORE")
    for r in out.recommendations:
        t = r.action_type
        print(f"  {t}: total {g['scores'][t]:+.2f}")
        ep_part = config.EPISODIC_FACTOR * g["episodic_E"].get(t, 0.0)
        if ep_part:
            who = [A.doc_id(ep) for ep, _ in bundle.episodes if A.get("episode", ep, "chosen_action") == t]
            print(f"      {ep_part:+.2f}  episodic: user chose this before ({', '.join(who)})")
        mine = sorted([c for c in g["contributions"] if c["action"] == t], key=lambda c: -abs(c["contribution"]))
        for c in mine:
            print(f"      {c['contribution']:+.2f}  {c['id']}  {c['direction']} {c['strength']}"
                  f"  (reliability {c['reliability']:.2f})  {c.get('why', '')}")
        if not mine and not ep_part:
            print("      no evidence either way")

    for r in out.recommendations:
        if r.draft:
            print(f'\nMESSAGE DRAFT ({r.parameters.get("channel", "message")}, source: {r.draft_source}):\n  "{r.draft}"')
    print("\nHARD RULES:", f"applied {g['rules_applied'] or 'none'}",
          "| banned", [b.action_type for b in out.blocked_actions] or "none")
    print("PROBLEMS WITH THE LLM'S LABELS:", g["label_errors"] or "none")
    print("PROBLEMS WITH THE DRAFT:", g["draft_problems"] or "none")
    print("MISSING SNAPSHOT FIELDS:", out.missing_information or "none")


if __name__ == "__main__":
    main()