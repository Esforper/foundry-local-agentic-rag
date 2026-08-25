"""Unit tests for the single-step answer pipeline (rag.answer)."""
from rag import store
from rag.answer import answer_query


def _ingest(fake_client, texts, source_name="Disiplin Kılavuzu"):
    embs = fake_client.embed(texts)
    chunks = [
        {"ordinal": i, "section": None, "text": t, "embedding": e}
        for i, (t, e) in enumerate(zip(texts, embs))
    ]
    store.add_document(filename="d.pdf", source_name=source_name, file_hash="h1", chunks=chunks)


def test_no_documents_returns_fallback_without_calling_model(tmp_db, fake_client):
    res = answer_query("kopya cezası nedir", fake_client)
    assert res["sources"] == []
    assert "belge" in res["answer"].lower()
    assert fake_client.calls == []  # model must NOT be invoked when there is no context


def test_context_is_grounded_and_sources_returned(tmp_db, make_client):
    captured = {}

    def chat_fn(system_prompt, user_prompt):
        captured["system"] = system_prompt
        captured["user"] = user_prompt
        return "Bağlama dayalı cevap."

    client = make_client(chat_fn=chat_fn)
    _ingest(client, ["Kopya çeken öğrenciye kınama veya uzaklaştırma cezası verilebilir."])

    # Strong token overlap -> similarity comfortably above MIN_RELEVANCE.
    res = answer_query("Kopya çeken öğrenciye kınama cezası verilebilir mi?", client)

    assert res["answer"] == "Bağlama dayalı cevap."
    assert res["sources"] and res["sources"][0]["source_name"] == "Disiplin Kılavuzu"
    assert "score" in res["sources"][0]
    # The retrieved chunk is grounded context in the *system* turn, and the user
    # turn is nothing but the question. Anything template-shaped in the user turn
    # gets reproduced verbatim by a 1.7B model instead of answered.
    assert "[Kaynak:" in captured["system"]
    assert "kınama" in captured["system"].lower()
    assert captured["user"] == "Kopya çeken öğrenciye kınama cezası verilebilir mi?"


def test_low_relevance_query_refuses_without_calling_model(tmp_db, fake_client):
    # Out-of-domain query: no token overlap -> similarity below MIN_RELEVANCE.
    _ingest(fake_client, ["Burs başvurusu için not ortalaması gereklidir."])
    res = answer_query("İstanbul tren bileti fiyatı kaç lira?", fake_client)
    assert res["sources"] == []
    assert "yeterli bilgi bulunmuyor" in res["answer"].lower()
    assert fake_client.calls == []  # relevance gate refuses before invoking the model
