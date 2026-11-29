"""Builds the real engine used by run_demo.py, explain.py, api.py and eval:
JSON memory + local embeddings (RAG) + LLM evidence labeler + LLM message drafter."""
from functools import lru_cache
from typing import Optional, Tuple

from prediction_block.drafter import OpenRouterDrafter
from prediction_block.labeler import OpenRouterLabeler
from prediction_block.llm_client import OpenRouterClient
from prediction_block.memory_loader import JsonMemoryStore, MongoMemoryStore


@lru_cache(maxsize=1)
def _local_embedder():
    try:
        from prediction_block.embedder import LocalEmbedder
        return LocalEmbedder()
    except ImportError as exc:
        raise RuntimeError("RAG needs the embedding model: run  pip install sentence-transformers  "
                           "(or use --embedder none to skip RAG)") from exc


def build_engine(memory_dir: str, embedder: str = "local", store: str = "json") -> Tuple[JsonMemoryStore, OpenRouterLabeler, OpenRouterDrafter]:
    """embedder: "local" (RAG with sentence-transformers) or "none" (structured matching only).
    store: "json" (memory_dir folder) or "mongo" (MONGODB_URI from .env; memory_dir is ignored)."""
    emb = _local_embedder() if embedder == "local" else None
    client = OpenRouterClient()                       # raises a clear error if the key is missing
    mem = MongoMemoryStore(embedder=emb) if store == "mongo" else JsonMemoryStore(memory_dir, embedder=emb)
    return mem, OpenRouterLabeler(client), OpenRouterDrafter(client)