"""Unit tests for retrieval (cosine similarity + top-k) in rag.retrieve."""
import numpy as np
import pytest

from rag import store
from rag.retrieve import _cosine_scores, get_top_chunks


def _ingest(fake_client, texts):
    embs = fake_client.embed(texts)
    chunks = [
        {"ordinal": i, "section": None, "text": t, "embedding": e}
        for i, (t, e) in enumerate(zip(texts, embs))
    ]
    store.add_document(filename="d.txt", source_name="Kaynak", file_hash="h1", chunks=chunks)


def test_cosine_scores_known_vectors():
    query = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    matrix = np.array([[1, 0, 0], [0, 1, 0], [1, 1, 0]], dtype=np.float32)
    scores = _cosine_scores(query, matrix)
    assert scores[0] == pytest.approx(1.0, abs=1e-3)   # identical
    assert scores[1] == pytest.approx(0.0, abs=1e-3)   # orthogonal
    assert scores[2] == pytest.approx(0.7071, abs=1e-3)  # 45 degrees


def test_empty_db_returns_no_chunks(tmp_db, fake_client):
    assert get_top_chunks("herhangi bir soru", fake_client) == []


def test_top_chunk_is_the_relevant_one(tmp_db, fake_client):
    _ingest(fake_client, [
        "Sınavda kopya çekmek bir disiplin suçudur.",
        "Burs başvurusu için not ortalaması gerekir.",
        "Gözetmenler sınav salonunda dolaşır.",
    ])
    top = get_top_chunks("kopya çekmek cezası nedir", fake_client, k=2)
    assert len(top) == 2
    assert "kopya" in top[0]["text"].lower()
    assert top[0]["score"] >= top[1]["score"]


def test_k_limits_result_count(tmp_db, fake_client):
    _ingest(fake_client, [f"belge parçası numara {i}" for i in range(6)])
    assert len(get_top_chunks("belge parçası", fake_client, k=3)) == 3
