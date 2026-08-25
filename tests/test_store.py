"""Unit tests for the SQLite persistence layer (rag.store)."""
from rag import store


def _chunk(ordinal, text, embedding):
    return {"ordinal": ordinal, "section": None, "text": text, "embedding": embedding}


def test_add_and_get_roundtrip(tmp_db, fake_client):
    texts = ["kopya çekmek disiplin suçudur", "burs başvuru şartları"]
    embs = fake_client.embed(texts)
    chunks = [_chunk(i, t, e) for i, (t, e) in enumerate(zip(texts, embs))]

    store.add_document(filename="d.txt", source_name="Kaynak D", file_hash="h1", chunks=chunks)

    all_chunks = store.get_all_chunks()
    assert len(all_chunks) == 2
    assert {c["source_name"] for c in all_chunks} == {"Kaynak D"}
    assert isinstance(all_chunks[0]["embedding"], list)
    assert len(all_chunks[0]["embedding"]) == len(embs[0])


def test_document_exists_is_idempotency_check(tmp_db):
    assert store.document_exists("hX") is False
    store.add_document(filename="f", source_name="F", file_hash="hX", chunks=[])
    assert store.document_exists("hX") is True


def test_list_documents_reports_chunk_count(tmp_db, fake_client):
    embs = fake_client.embed(["a", "b", "c"])
    chunks = [_chunk(i, t, e) for i, (t, e) in enumerate(zip("abc", embs))]
    store.add_document(filename="f", source_name="F", file_hash="h1", chunks=chunks)

    docs = store.list_documents()
    assert len(docs) == 1
    assert docs[0]["chunk_count"] == 3


def test_delete_cascades_to_chunks(tmp_db, fake_client):
    embs = fake_client.embed(["x"])
    chunks = [_chunk(0, "x", embs[0])]
    doc_id = store.add_document(filename="f", source_name="F", file_hash="h1", chunks=chunks)
    assert len(store.get_all_chunks()) == 1

    store.delete_document(doc_id)

    assert store.get_all_chunks() == []
    assert store.list_documents() == []
