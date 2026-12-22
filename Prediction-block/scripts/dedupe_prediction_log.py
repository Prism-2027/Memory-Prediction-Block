"""Moves duplicate predictions out of the MongoDB prediction log. Nothing is deleted without a copy.

Rule: one situation_id = one prediction. For each situation_id the EARLIEST record (by logged_at) stays in
the main collection. Every other record is copied to <collection>_duplicates first, and only then removed.

  python scripts/dedupe_prediction_log.py            dry run: shows what would move, changes nothing
  python scripts/dedupe_prediction_log.py --apply    really moves the duplicates

Uses MONGODB_URI and PREDICTION_LOG_DB from .env (same as the prediction log).
"""
import os
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))   # run from anywhere

import argparse

from dotenv import load_dotenv


def plan(docs):
    """Returns (keep, move): keep = one doc per situation_id, move = all the others."""
    by_situation = defaultdict(list)
    for d in docs:
        by_situation[d.get("situation_id")].append(d)
    keep, move = [], []
    for sid, group in by_situation.items():
        group.sort(key=lambda d: str(d.get("logged_at") or ""))     # ISO timestamps sort correctly as text
        keep.append(group[0])
        move.extend(group[1:])
    return keep, move


def run(col, backup, apply_changes: bool):
    docs = list(col.find({}))
    keep, move = plan(docs)
    print(f"records: {len(docs)}   distinct situations: {len(keep)}   duplicates to move: {len(move)}")
    for d in move:
        print(f"  move  _id={d['_id']}  situation_id={d.get('situation_id')}  logged_at={d.get('logged_at')}")
    if not apply_changes:
        print("\ndry run: nothing changed. Run again with --apply to move the duplicates.")
        return 0
    for d in move:
        backup.replace_one({"_id": d["_id"]}, d, upsert=True)        # 1. copy first
        if backup.find_one({"_id": d["_id"]}) is None:              # 2. delete only if the copy really exists
            raise RuntimeError(f"backup of {d['_id']} failed; stopped before deleting anything")
        col.delete_one({"_id": d["_id"]})                            # 3. then remove from the main log
    print(f"\ndone: {len(move)} duplicate(s) moved to {backup.name}. Main collection now has {len(keep)} record(s).")
    return len(move)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--apply", action="store_true", help="really move the duplicates (default: dry run)")
    ap.add_argument("--collection", default="Prediction_Log")
    a = ap.parse_args()
    load_dotenv()
    uri = os.environ.get("MONGODB_URI")
    if not uri:
        sys.exit("MONGODB_URI is not set (put it in .env)")
    from pymongo import MongoClient
    client = MongoClient(uri, serverSelectionTimeoutMS=8000)
    db = client[os.environ.get("PREDICTION_LOG_DB", "PredictionLog")]
    col = db[a.collection]
    backup = db[a.collection + "_duplicates"]
    run(col, backup, a.apply)


if __name__ == "__main__":
    main()