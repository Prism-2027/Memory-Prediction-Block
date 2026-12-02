"""Embeddings for episode retrieval (the R in RAG). NOT an LLM: it only turns text into vectors.

LocalEmbedder : real semantic model, free, runs offline after first download.
                pip install sentence-transformers
HashEmbedder  : tiny bag-of-words stand-in (no download), for tests and offline demos.
                It matches shared words only, so it is NOT semantic.
"""
import hashlib
import math
import re
from typing import List


class LocalEmbedder:
    def __init__(self, name: str = "sentence-transformers/all-MiniLM-L6-v2"):
        from sentence_transformers import SentenceTransformer   # lazy: optional dependency
        self.model = SentenceTransformer(name)

    def embed(self, texts: List[str]) -> List[List[float]]:
        return self.model.encode(texts, normalize_embeddings=True).tolist()


class HashEmbedder:
    def __init__(self, dim: int = 256):
        self.dim = dim

    def embed(self, texts: List[str]) -> List[List[float]]:
        out = []
        for t in texts:
            v = [0.0] * self.dim
            for w in re.findall(r"[a-z0-9_]+", t.lower()):
                v[int(hashlib.md5(w.encode()).hexdigest(), 16) % self.dim] += 1.0
            n = math.sqrt(sum(x * x for x in v)) or 1.0
            out.append([x / n for x in v])
        return out


def cosine(a: List[float], b: List[float]) -> float:
    return sum(x * y for x, y in zip(a, b))      # vectors are normalized
