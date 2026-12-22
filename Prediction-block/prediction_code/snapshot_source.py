"""Reads one Situation Snapshot from MongoDB by situation_id.

Default place: database SNAPSHOT_DB (default "PersonaMemory"), collection "Situation_Snapshot".
Each document must follow schemas/Situation_Snapshot_Sample.json (same field names and sections).

.env:  MONGODB_URI (required)   SNAPSHOT_DB (optional, default PersonaMemory)
"""
import os
from typing import Any, Dict, Optional

from prediction_code.memory_loader import _plain

SNAPSHOT_COLLECTION = "Situation_Snapshot"


def load_snapshot_from_mongo(situation_id: str, client=None, db_name: Optional[str] = None,
                             collection: str = SNAPSHOT_COLLECTION) -> Dict[str, Any]:
    if client is None:
        uri = os.environ.get("MONGODB_URI")
        if not uri:
            raise RuntimeError("MONGODB_URI is not set (put it in .env)")
        from pymongo import MongoClient
        client = MongoClient(uri, serverSelectionTimeoutMS=8000)
    db = client[db_name or os.environ.get("SNAPSHOT_DB", "PersonaMemory")]
    doc = db[collection].find_one({"situation_id": situation_id})
    if doc is None:
        raise KeyError(f"no snapshot with situation_id {situation_id!r} in {db.name}.{collection}")
    doc = _plain(doc)
    doc.pop("_id", None)            # Mongo's own id is not part of the snapshot schema
    return doc