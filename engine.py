"""Builds the real engine used by run_demo.py, explain.py, api.py and eval:
JSON memory + local embeddings (RAG) + LLM evidence labeler + LLM message drafter."""
from functools import lru_cache
from typing import Optional, Tuple

from drafter import OpenRouterDrafter
from labeler import OpenRouterLabeler
from llm_client import OpenRouterClient
from memory_loader import JsonMemoryStore


@lru_cache(maxsize=1)
def _local_embedder():
    try:
        from embedder import LocalEmbedder
        return LocalEmbedder()
    except ImportError as exc:
        raise RuntimeError("RAG needs the embedding model: run  pip install sentence-transformers  "
                           "(or use --embedder none to skip RAG)") from exc


def build_engine(memory_dir: str, embedder: str = "local") -> Tuple[JsonMemoryStore, OpenRouterLabeler, OpenRouterDrafter]:
    """embedder: "local" (RAG with sentence-transformers) or "none" (structured matching only)."""
    emb = _local_embedder() if embedder == "local" else None
    client = OpenRouterClient()                       # raises a clear error if the key is missing
    return JsonMemoryStore(memory_dir, embedder=emb), OpenRouterLabeler(client), OpenRouterDrafter(client)