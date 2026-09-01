"""Shared test fixtures.

The unit tests never touch Foundry Local. `FakeFoundryClient` stands in for the
real client with a deterministic, dependency-free embedding (word-hash bag) so
that "similar text -> similar vectors" holds, and a scriptable `chat()`.

The graph tests additionally inject LangChain's fake chat models in place of the
three model handles `RegulationAgent` would otherwise build — see
`tests/test_graph.py`. Without that, one assertion about a branch would cost a
full CPU inference.
"""
from __future__ import annotations

import hashlib
import re
from types import SimpleNamespace

import pytest

from rag import retrieve, store

_EMBED_DIM = 128


class FakeFoundryClient:
    """Drop-in replacement for FoundryClient in tests (no model, no network)."""

    #: Present so `RegulationAgent` can be constructed over this double; the
    #: graph tests inject their own models, so neither is ever dialled.
    chat_model = SimpleNamespace(id="fake-chat-model")
    base_url = "http://127.0.0.1:0/v1"

    def __init__(self, chat_fn=None, dim: int = _EMBED_DIM):
        self.chat_fn = chat_fn
        self.dim = dim
        self.calls: list[tuple[str, str]] = []  # (system_prompt, user_prompt) per chat call

    def _embed_one(self, text: str) -> list[float]:
        vec = [0.0] * self.dim
        for tok in re.findall(r"\w+", (text or "").lower()):
            bucket = int(hashlib.md5(tok.encode("utf-8")).hexdigest(), 16) % self.dim
            vec[bucket] += 1.0
        return vec

    def embed(self, texts: list[str]) -> list[list[float]]:
        return [self._embed_one(t) for t in texts]

    def embed_one(self, text: str) -> list[float]:
        return self._embed_one(text)

    def chat(self, system_prompt: str, user_prompt: str, max_tokens: int | None = None,
             temperature: float | None = None) -> str:
        self.calls.append((system_prompt, user_prompt))
        if self.chat_fn is not None:
            return self.chat_fn(system_prompt, user_prompt)
        return "SAHTE MODEL CEVABI"


@pytest.fixture
def fake_client() -> FakeFoundryClient:
    return FakeFoundryClient()


@pytest.fixture
def make_client():
    """Factory so tests can inject a custom chat function."""
    def _make(chat_fn=None) -> FakeFoundryClient:
        return FakeFoundryClient(chat_fn=chat_fn)
    return _make


@pytest.fixture
def tmp_db(tmp_path, monkeypatch):
    """Point the store at a throwaway SQLite file and create the schema.

    The retrieval index is cached per corpus fingerprint, and two tmp databases
    can share one — so the cache is dropped on both sides of the test.
    """
    db = tmp_path / "test_rag.db"
    monkeypatch.setattr(store, "DB_PATH", db)
    retrieve.reset_cache()
    store.init_db()
    yield db
    retrieve.reset_cache()
