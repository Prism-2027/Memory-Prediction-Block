"""READ-ONLY look at the Persona Memory MongoDB. Nothing is written, changed or deleted.
It prints databases, collections, document counts and the FIELD NAMES of one sample document
per collection (no values), and checks them against schema_adapter.PATHS.

  1. put the connection string in .env as:  MONGODB_URI=mongodb+srv://user:password@cluster/...
  2. python scripts/inspect_mongo.py
Paste the printed report (it contains no password and no data values) to get the store wired up.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))   # run from anywhere: finds the prediction_block package

import os
import sys
from typing import Any, Dict, Iterator, List

from prediction_block import schema_adapter as A
SYSTEM_DBS = {"admin", "local", "config"}
ENTITY_OF_KIND = {"value": "value", "relationship": "relationship", "episode": "episode"}


def leaf_paths(doc: Any, prefix: str = "") -> Iterator[str]:
    if isinstance(doc, dict):
        for k, v in doc.items():
            yield from leaf_paths(v, f"{prefix}.{k}" if prefix else k)
    elif isinstance(doc, list) and doc and isinstance(doc[0], dict):
        yield from leaf_paths(doc[0], f"{prefix}[]")
    else:
        yield prefix


def check_against_adapter(sample: Dict[str, Any]) -> Dict[str, Any]:
    id_value = sample.get(A.ID_KEY)
    kind = A.kind_of(str(id_value)) if id_value is not None else None
    result: Dict[str, Any] = {"id_type": type(id_value).__name__, "kind": kind, "missing": []}
    entity = ENTITY_OF_KIND.get(kind or "")
    if entity:
        result["missing"] = [n for n in A.PATHS[entity] if A.get(entity, sample, n) is None]
    return result


def describe(client) -> List[str]:
    lines: List[str] = []
    for dbn in sorted(client.list_database_names()):
        if dbn in SYSTEM_DBS:
            continue
        db = client[dbn]
        lines.append(f"DATABASE {dbn}")
        for cn in sorted(db.list_collection_names()):
            coll = db[cn]
            sample = coll.find_one()
            lines.append(f"  collection {cn}: {coll.estimated_document_count()} documents")
            if not sample:
                continue
            chk = check_against_adapter(sample)
            lines.append(f"    _id type: {chk['id_type']}   recognised as: {chk['kind'] or 'unknown'}")
            lines.append("    fields: " + ", ".join(sorted(set(leaf_paths(sample)))))
            if chk["kind"]:
                lines.append("    adapter names NOT found in this sample: "
                             + (", ".join(chk["missing"]) or "none"))
            elif chk["id_type"] != "str":
                lines.append("    note: _id is not a string like 'EP_045'; the predictor recognises "
                             "entries by that prefix, so an id field is needed")
    return lines


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    from dotenv import load_dotenv
    load_dotenv()
    uri = os.environ.get("MONGODB_URI")
    if not uri:
        sys.exit("error: set MONGODB_URI in .env first")
    from pymongo import MongoClient
    try:
        client = MongoClient(uri, serverSelectionTimeoutMS=15000)
        print("\n".join(describe(client)))
    except Exception as exc:                       # never print the URI (it contains the password)
        sys.exit(f"could not read the database: {type(exc).__name__}")


if __name__ == "__main__":
    main()
