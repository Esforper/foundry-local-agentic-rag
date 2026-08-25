"""Shared test fixtures.

The unit tests never touch Foundry Local. `FakeFoundryClient` stands in for the
real client with a deterministic, dependency-free embedding (word-hash bag) so
that "similar text -> similar vectors" holds, and a scriptable `chat()`.
"""
from __future__ import annotations

import hashlib
import json
import re
from types import SimpleNamespace

import pytest

from rag import retrieve, store

_EMBED_DIM = 128


class FakeFoundryClient:
    """Drop-in replacement for FoundryClient in tests (no model, no network)."""

    def __init__(self, chat_fn=None, tool_script=None, dim: int = _EMBED_DIM):
        self.chat_fn = chat_fn
        # tool_script: list of turns, each either a plain string (final answer) or
        # a list of (tool_name, args_dict) to emit as tool calls.
        self.tool_script = list(tool_script or [])
        self.dim = dim
        self.calls: list[tuple[str, str]] = []  # (system_prompt, user_prompt) per chat call
        self.tool_turns: list[list[dict]] = []  # messages seen by chat_with_tools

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

    def supports_tools(self) -> bool:
        return True

    def chat_with_tools(self, messages: list[dict], tools: list[dict],
                        max_tokens: int | None = None):
        """Replay `tool_script`, one entry per call. Falls back to a plain answer."""
        self.tool_turns.append(list(messages))
        turn = self.tool_script.pop(0) if self.tool_script else "SAHTE ARAÇLI CEVAP"
        if isinstance(turn, str):
            return SimpleNamespace(content=turn, tool_calls=None)
        calls = [
            SimpleNamespace(
                id=f"call_{i}",
                function=SimpleNamespace(name=name, arguments=json.dumps(args)),
            )
            for i, (name, args) in enumerate(turn)
        ]
        return SimpleNamespace(content="", tool_calls=calls)


@pytest.fixture
def fake_client() -> FakeFoundryClient:
    return FakeFoundryClient()


@pytest.fixture
def make_client():
    """Factory so tests can inject a custom chat function and/or a tool script."""
    def _make(chat_fn=None, tool_script=None) -> FakeFoundryClient:
        return FakeFoundryClient(chat_fn=chat_fn, tool_script=tool_script)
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
