"""How the app decides which Foundry Local service to talk to.

Booting a service is the correct default but not a cheap one: the SDK's first
call downloads and registers execution providers, which on the reference machine
stalled for over ten minutes behind a CUDA download while the app showed a
spinner. Attaching to the service `foundry status` already reports as Ready took
4.5 seconds. That difference is the whole reason `connect` exists, so the choice
it makes is worth pinning.
"""
from __future__ import annotations

import pytest

from rag import foundry_client as fc


@pytest.fixture
def spy(monkeypatch):
    calls: list[tuple[str, str | None]] = []
    monkeypatch.setattr(fc.FoundryClient, "attach",
                        classmethod(lambda cls, url, **kw: calls.append(("attach", url))))
    monkeypatch.setattr(fc.FoundryClient, "__init__",
                        lambda self, *a, **kw: calls.append(("boot", None)) and None)
    return calls


def test_configured_url_is_attached_to(monkeypatch, spy):
    monkeypatch.setattr(fc, "FOUNDRY_BASE_URL", "http://127.0.0.1:55544/v1")
    fc.FoundryClient.connect()
    assert spy == [("attach", "http://127.0.0.1:55544/v1")]


def test_explicit_url_wins_over_the_environment(monkeypatch, spy):
    monkeypatch.setattr(fc, "FOUNDRY_BASE_URL", "http://127.0.0.1:1/v1")
    fc.FoundryClient.connect("http://127.0.0.1:2/v1")
    assert spy == [("attach", "http://127.0.0.1:2/v1")]


def test_without_a_url_it_boots(monkeypatch, spy):
    monkeypatch.setattr(fc, "FOUNDRY_BASE_URL", "")
    fc.FoundryClient.connect()
    assert spy == [("boot", None)]


def test_a_blank_url_is_not_a_url(monkeypatch, spy):
    """`FOUNDRY_BASE_URL=" "` must not be attached to as if it were an address."""
    monkeypatch.setattr(fc, "FOUNDRY_BASE_URL", "   ")
    fc.FoundryClient.connect()
    assert spy == [("boot", None)]
