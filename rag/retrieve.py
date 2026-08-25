"""Hybrid retrieval: dense embeddings + lexical BM25, fused by reciprocal rank.

Why hybrid
----------
Dense similarity is good at paraphrase ("bursum kesilir mi" ≈ "burs iptali") and
bad at exact tokens. A regulation corpus is full of exact tokens that decide the
answer: *madde 54*, *kınama*, *yarıyıl*, a specific document name. Embedding a
query into 1024 dimensions blurs precisely those. BM25 does the opposite — sharp
on rare exact terms, blind to paraphrase.

So we run both and fuse the two rankings with Reciprocal Rank Fusion (RRF). RRF
combines *ranks*, not scores, which is what makes it safe here: the two scorers
are on incomparable scales and would otherwise need per-corpus calibration.

The cosine score is kept on every result unchanged, because the relevance gate
in `rag.answer` and the score bars in the UI are calibrated against it.

Turkish stemming
----------------
Turkish is agglutinative: *uzaklaştırma / uzaklaştırılan / uzaklaştırılmasına*
are one concept and three tokens. A full stemmer is overkill here, so tokens are
truncated to a fixed prefix — crude, but it collapses exactly the suffix
explosion that would otherwise make BM25 useless on this corpus.
"""
from __future__ import annotations

import math
import re
from collections import Counter

import numpy as np

from . import store
from .config import LEXICAL_STEM_LEN, RRF_K, TOP_K

# Turkish letters must survive tokenization; \w does that under re.UNICODE.
_TOKEN = re.compile(r"\w+", re.UNICODE)

# Very common Turkish words carry no retrieval signal but inflate BM25 lengths.
_STOPWORDS = frozenset("""
ve veya ile ya da de ki bu şu o bir birer için gibi kadar göre ise ancak
ama fakat ayrıca olarak olan olur oldu olmak hangi nedir nelerdir ne kim
nasıl neden niçin her hep tüm bütün daha çok az en mi mı mu mü değil
tarafından hakkında üzere sonra önce içinde dair
""".split())


def tokenize(text: str) -> list[str]:
    """Lowercase, stem-truncate, and drop stopwords.

    Public because the grounding check in `rag.agents.verifier` compares an
    answer against the context using exactly the same vocabulary the retriever
    indexes — two different tokenizers would disagree about what "appears in
    the sources".
    """
    out = []
    for raw in _TOKEN.findall((text or "").lower()):
        if raw in _STOPWORDS or len(raw) < 2:
            continue
        out.append(raw[:LEXICAL_STEM_LEN])
    return out


class _Index:
    """Immutable scoring index over one corpus state (see `corpus_fingerprint`)."""

    def __init__(self, chunks: list[dict]):
        self.chunks = chunks
        # An empty corpus still has to produce a well-formed (0, d) matrix:
        # np.asarray([]) is 1-dimensional and every axis=1 operation below
        # would raise on it.
        self.matrix = (
            np.asarray([c["embedding"] for c in chunks], dtype=np.float32)
            if chunks else np.zeros((0, 1), dtype=np.float32)
        )
        # Pre-normalize once: cosine then reduces to a single matrix-vector product.
        norms = np.linalg.norm(self.matrix, axis=1, keepdims=True)
        self.unit = self.matrix / np.maximum(norms, 1e-8)

        self.docs = [Counter(tokenize(c["text"])) for c in chunks]
        self.lengths = np.asarray([sum(d.values()) for d in self.docs], dtype=np.float32)
        self.avg_len = float(self.lengths.mean()) if len(self.lengths) else 0.0
        self.doc_freq = Counter()
        for doc in self.docs:
            self.doc_freq.update(doc.keys())

    def __len__(self) -> int:
        return len(self.chunks)

    def cosine(self, query_vec: np.ndarray) -> np.ndarray:
        unit_q = query_vec / max(float(np.linalg.norm(query_vec)), 1e-8)
        return self.unit @ unit_q

    def bm25(self, query: str, k1: float = 1.5, b: float = 0.75) -> np.ndarray:
        """Standard Okapi BM25 over the stem-truncated tokens."""
        scores = np.zeros(len(self.chunks), dtype=np.float32)
        n = len(self.chunks)
        if not n:
            return scores
        for term in set(tokenize(query)):
            df = self.doc_freq.get(term, 0)
            if not df:
                continue
            idf = math.log(1 + (n - df + 0.5) / (df + 0.5))
            for i, doc in enumerate(self.docs):
                tf = doc.get(term, 0)
                if not tf:
                    continue
                denom = tf + k1 * (1 - b + b * self.lengths[i] / max(self.avg_len, 1e-8))
                scores[i] += idf * (tf * (k1 + 1)) / denom
        return scores


_cache: tuple[tuple[int, int], _Index] | None = None


def get_index() -> _Index:
    """Build (or reuse) the index for the current corpus state."""
    global _cache
    fingerprint = store.corpus_fingerprint()
    if _cache is not None and _cache[0] == fingerprint:
        return _cache[1]
    index = _Index(store.get_all_chunks())
    _cache = (fingerprint, index)
    return index


def reset_cache() -> None:
    """Drop the cached index. Tests and the ingest path call this."""
    global _cache
    _cache = None


def _cosine_scores(query_vec: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    """Cosine similarity between one query vector and each row of `matrix`."""
    query_norm = query_vec / (np.linalg.norm(query_vec) + 1e-8)
    rows_norm = matrix / (np.linalg.norm(matrix, axis=1, keepdims=True) + 1e-8)
    return rows_norm @ query_norm


def _rrf(rankings: list[np.ndarray], size: int, k: int = RRF_K) -> np.ndarray:
    """Reciprocal Rank Fusion: sum 1/(k + rank) over each ranking."""
    fused = np.zeros(size, dtype=np.float32)
    for order in rankings:
        for rank, idx in enumerate(order):
            fused[idx] += 1.0 / (k + rank + 1)
    return fused


def get_top_chunks(query: str, foundry_client, k: int = TOP_K) -> list[dict]:
    """Return the top-k chunks for `query`, ranked by dense+lexical fusion.

    Every result carries `score` (cosine similarity, what the relevance gate and
    the UI read) alongside `lexical` and `fused` for diagnostics.
    """
    index = get_index()
    if not len(index):
        return []

    query_vec = np.asarray(foundry_client.embed_one(query), dtype=np.float32)
    dense = index.cosine(query_vec)
    lexical = index.bm25(query)

    # Fuse only the plausible head of each ranking; the tail is noise either way.
    depth = min(len(index), max(k * 5, 20))
    dense_order = np.argsort(dense)[::-1][:depth]
    lexical_order = np.argsort(lexical)[::-1][:depth]
    # An all-zero BM25 (no query term occurs anywhere) would otherwise contribute
    # an arbitrary ranking of ties and dilute the dense signal.
    rankings = [dense_order] if not lexical.any() else [dense_order, lexical_order]
    fused = _rrf(rankings, len(index))

    top = np.argsort(fused)[::-1][:k]
    return [
        {
            **index.chunks[int(i)],
            "score": float(dense[int(i)]),
            "lexical": float(lexical[int(i)]),
            "fused": float(fused[int(i)]),
        }
        for i in top
    ]


def best_score(chunks: list[dict]) -> float:
    """Highest cosine similarity in a result set — what the relevance gate checks.

    Taken across the whole set rather than the first element: fusion can promote
    a lexically strong chunk to the top, and the gate asks whether *anything*
    retrieved is semantically close enough to trust.
    """
    return max((c["score"] for c in chunks), default=0.0)
