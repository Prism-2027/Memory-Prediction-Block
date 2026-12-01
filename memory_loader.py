"""Read access to Persona Memory.

The predictor only talks to the `MemoryStore` interface (3 methods), so you can start with
plain JSON files and switch to MongoDB + ChromaDB later without touching the rest.
"""
import json
import warnings
from pathlib import Path
from typing import Any, Dict, List, Optional, Protocol, Tuple

import config
import schema_adapter as A


class MemoryStore(Protocol):
    def get_relationship(self, user_id: str, person_id: str) -> Optional[Dict[str, Any]]: ...
    def get_values(self, user_id: str) -> List[Dict[str, Any]]: ...
    def search_episodes(self, user_id: str, context: Dict[str, Any], k: int) -> List[Tuple[Dict[str, Any], float]]: ...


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

    @staticmethod
    def episode_text(ep) -> str:
        """Text that represents one episode for embedding."""
        parts = [A.get("episode", ep, "subtype"), A.get("episode", ep, "activity"),
                 A.get("episode", ep, "stress"), A.get("episode", ep, "trigger_summary")]
        return " | ".join(str(x) for x in parts if x)

    def _semantic(self, eps, query_text):
        from embedder import cosine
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
            sim = 0.0
            if A.get("episode", ep, "subtype") == context.get("subtype"):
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


class MongoChromaMemoryStore:
    """UNTESTED SKELETON for the real stack from the Persona-Memory README.
    Collection names below are ASSUMPTIONS - change them to match your database."""

    def __init__(self, mongo_uri: str, db_name: str = "persona_memory",
                 chroma_path: str = "./chroma", chroma_collection: str = "episodic"):
        import chromadb ##type:ignore

        from pymongo import MongoClient ##type:ignore
        
        self.db = MongoClient(mongo_uri)[db_name]
        self.chroma = chromadb.PersistentClient(path=chroma_path).get_collection(chroma_collection)

    def get_relationship(self, user_id, person_id):
        return self.db["relationship_memory"].find_one({"user_id": user_id, "person_id": person_id})

    def get_values(self, user_id):
        return list(self.db["value_memory"].find({"user_id": user_id, "active": True}))

    def search_episodes(self, user_id, context, k):
        res = self.chroma.query(query_texts=[context.get("text", "")], n_results=k,
                                where={"user_id": user_id})
        out = []
        for _id, dist in zip(res["ids"][0], res["distances"][0]):
            ep = self.db["episodic_memory"].find_one({"_id": _id})
            if ep:
                out.append((ep, 1.0 / (1.0 + dist)))   # distance -> similarity in (0, 1]
        return out