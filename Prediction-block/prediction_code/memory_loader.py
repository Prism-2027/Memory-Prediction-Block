"""Read access to Persona Memory.

The predictor only talks to the `MemoryStore` interface (3 methods), so you can start with
plain JSON files and switch to MongoDB + ChromaDB later without touching the rest.
"""
import json
import os
import warnings
from datetime import timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Protocol, Tuple

from prediction_code import config
from prediction_code import schema_adapter as A
class MemoryStore(Protocol):
    def get_relationship(self, user_id: str, person_id: str) -> Optional[Dict[str, Any]]: ...
    def get_values(self, user_id: str) -> List[Dict[str, Any]]: ...
    def search_episodes(self, user_id: str, context: Dict[str, Any], k: int) -> List[Tuple[Dict[str, Any], float]]: ...
    # optional: def get_hard_rules(self, user_id: str) -> List[Dict[str, Any]]   (if missing, rules are read from the values)


def read_json(path) -> Any:
    """utf-8-sig: files saved by Windows Notepad often start with a BOM that plain utf-8 rejects."""
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def _mine(kind: str, doc: Dict[str, Any], user_id: str) -> bool:
    return A.get(kind, doc, "user_id") in (None, user_id)


class JsonMemoryStore:
    """Loads every *.json in a folder; the kind is decided by the _id prefix (EP_, VAL_, REL_)."""

    def __init__(self, directory: str, embedder=None):
        self.embedder = embedder          # optional: enables semantic (RAG) episode retrieval
        self._vecs: Dict[str, List[float]] = {}
        d = Path(directory)
        if not d.is_dir():
            raise FileNotFoundError(f"memory folder not found: {d.resolve()}")
        self.values: List[Dict[str, Any]] = []
        self.episodes: List[Dict[str, Any]] = []
        self.relationships: List[Dict[str, Any]] = []
        self.load_errors: List[str] = []
        by_kind = {"value": self.values, "episode": self.episodes, "relationship": self.relationships}
        for p in sorted(d.glob("*.json")):
            try:
                doc = read_json(p)
            except (OSError, ValueError) as exc:
                self.load_errors.append(f"{p.name}: {exc}")
                warnings.warn(f"skipping unreadable memory file {p.name}: {exc}")
                continue
            for item in (doc if isinstance(doc, list) else [doc]):
                if isinstance(item, dict) and A.kind_of(A.doc_id(item)) in by_kind:
                    by_kind[A.kind_of(A.doc_id(item))].append(item)

    def get_relationship(self, user_id, person_id):
        for r in self.relationships:
            if A.get("relationship", r, "person_id") == person_id and _mine("relationship", r, user_id):
                return r
        return None

    def get_values(self, user_id):
        return [v for v in self.values
                if A.get("value", v, "active", True) and _mine("value", v, user_id)]

    def get_hard_rules(self, user_id):
        """Old layout: the rules sit inside a VAL_ file (hard_rules.rules). Newer layout: see MongoMemoryStore."""
        out = []
        for v in self.values:
            if _mine("value", v, user_id):
                out.extend(r for r in (A.get("value", v, "hard_rules", []) or []) if isinstance(r, dict))
        return out

    @staticmethod
    def episode_text(ep) -> str:
        """Text that represents one episode for embedding."""
        parts = [A.get("episode", ep, "subtype"), A.get("episode", ep, "activity"),
                 A.get("episode", ep, "stress"), A.get("episode", ep, "trigger_summary")]
        return " | ".join(str(x) for x in parts if x)

    def _semantic(self, eps, query_text):
        from prediction_code.embedder import cosine
        need = [e for e in eps if A.doc_id(e) not in self._vecs]
        if need:
            for e, v in zip(need, self.embedder.embed([self.episode_text(e) for e in need])):
                self._vecs[A.doc_id(e)] = v
        q = self.embedder.embed([query_text])[0]
        return {A.doc_id(e): max(0.0, cosine(q, self._vecs[A.doc_id(e)])) for e in eps}

    def search_episodes(self, user_id, context, k):
        """Hybrid retrieval. structured match (config.EPISODE_SIM_WEIGHTS) blended with embedding
        similarity (config.SEMANTIC_WEIGHT) when an embedder is given; otherwise structured only."""
        w = config.EPISODE_SIM_WEIGHTS
        mine = [ep for ep in self.episodes if _mine("episode", ep, user_id)]
        sem = None
        if self.embedder is not None and mine and context.get("text"):
            sem = self._semantic(mine, context["text"])
        scored = []
        for ep in mine:
            ep_subtype, want = A.get("episode", ep, "subtype"), context.get("subtype")
            if want and ep_subtype and ep_subtype != want:
                continue          # an episode of another situation (a call vs an email) says nothing about this one
            sim = 0.0
            if ep_subtype == want:
                sim += w["subtype"]
            if context.get("person_id") in (A.get("episode", ep, "entities", []) or []):
                sim += w["person"]
            act = str(A.get("episode", ep, "activity", "")).lower()
            if any(kw in act for kw in context.get("activity_keywords", [])):
                sim += w["activity"]
            if context.get("stress_level") and A.get("episode", ep, "stress") == context["stress_level"]:
                sim += w["stress"]
            if sem is not None:
                sim = (1 - config.SEMANTIC_WEIGHT) * sim + config.SEMANTIC_WEIGHT * sem[A.doc_id(ep)]
            if sim >= config.MIN_EPISODE_SIMILARITY:
                scored.append((ep, sim))
        scored.sort(key=lambda x: -x[1])
        return scored[:k]


def _plain(x):
    """Mongo returns datetime / ObjectId objects; the predictor and the LLM prompt need plain JSON values."""
    if isinstance(x, dict):
        return {k: _plain(v) for k, v in x.items()}
    if isinstance(x, list):
        return [_plain(v) for v in x]
    if hasattr(x, "isoformat"):
        if hasattr(x, "hour") and x.tzinfo is None:     # pymongo returns naive datetimes that are really UTC
            x = x.replace(tzinfo=timezone.utc)
        return x.isoformat()
    if type(x).__name__ == "ObjectId":
        return str(x)
    return x


class MongoMemoryStore(JsonMemoryStore):
    """READ-ONLY. Same matching and RAG as JsonMemoryStore, but the documents come from MongoDB.

    Database / collections (names from inspect_mongo.py):
      PersonaMemory . Value_Model  Episodic_Memory  Relationship_Memory  Hard_Rules
    Hard_Rules is ONE document that holds a  rules[]  array (rule_id, rule, domain, ...); the rules are global.
    Everything is loaded once at start-up (100 episodes + a few values is small). Restart to pick up changes.
    .env:  MONGODB_URI (required)   MONGODB_DB (default PersonaMemory)
    """
    COLLECTIONS = {"value": "Value_Model", "episode": "Episodic_Memory", "relationship": "Relationship_Memory"}
    HARD_RULES_COLLECTION = "Hard_Rules"

    def __init__(self, mongo_uri: Optional[str] = None, db_name: Optional[str] = None, embedder=None, client=None):
        self.embedder = embedder
        self._vecs: Dict[str, List[float]] = {}
        self.load_errors: List[str] = []
        if client is None:
            uri = mongo_uri or os.environ.get("MONGODB_URI")
            if not uri:
                raise RuntimeError("MONGODB_URI is not set (put it in .env)")
            try:
                from pymongo import MongoClient
            except ImportError as exc:
                raise RuntimeError("MongoDB needs:  pip install pymongo") from exc
            client = MongoClient(uri, serverSelectionTimeoutMS=8000)
        db = client[db_name or os.environ.get("MONGODB_DB", "PersonaMemory")]
        try:
            self.values = [_plain(d) for d in db[self.COLLECTIONS["value"]].find({})]
            self.episodes = [_plain(d) for d in db[self.COLLECTIONS["episode"]].find({})]
            self.relationships = [_plain(d) for d in db[self.COLLECTIONS["relationship"]].find({})]
            self._rule_docs = [_plain(d) for d in db[self.HARD_RULES_COLLECTION].find({})]
        except Exception as exc:              # network, auth, IP not allowed in Atlas ...
            raise RuntimeError(f"cannot read MongoDB: {exc}") from exc
        if not self._rule_docs:
            self.load_errors.append(f"{self.HARD_RULES_COLLECTION}: no documents (hard rules NOT loaded)")
            warnings.warn("no hard rules found in MongoDB: approval/ban rules are inactive")

    def get_hard_rules(self, user_id):
        out = []
        for doc in self._rule_docs:
            if doc.get("active", True) is False:
                continue
            if doc.get("user_id") not in (None, user_id):          # a rule document may be global or per user
                continue
            out.extend(r for r in (doc.get("rules") or []) if isinstance(r, dict))
        return out