"""Retrieval: find the most relevant chunks for a query via cosine similarity.

MVP approach: load all chunk embeddings into memory and brute-force the cosine
similarity with numpy. Perfectly fine for a small corpus; Phase 2 replaces this
with a real vector index (e.g. sqlite-vec).
"""
from __future__ import annotations

import numpy as np

from . import store
from .config import TOP_K


def _cosine_scores(query_vec: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    """Cosine similarity between one query vector and each row of `matrix`."""
    query_norm = query_vec / (np.linalg.norm(query_vec) + 1e-8)
    rows_norm = matrix / (np.linalg.norm(matrix, axis=1, keepdims=True) + 1e-8)
    return rows_norm @ query_norm


def get_top_chunks(query: str, foundry_client, k: int = TOP_K) -> list[dict]:
    """Return the top-k most similar chunks (each with a `score`)."""
    chunks = store.get_all_chunks()
    if not chunks:
        return []

    query_vec = np.asarray(foundry_client.embed_one(query), dtype=np.float32)
    matrix = np.asarray([c["embedding"] for c in chunks], dtype=np.float32)
    scores = _cosine_scores(query_vec, matrix)

    top_idx = np.argsort(scores)[::-1][:k]
    return [{**chunks[int(i)], "score": float(scores[int(i)])} for i in top_idx]
