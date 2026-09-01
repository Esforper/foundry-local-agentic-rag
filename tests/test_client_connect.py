"""How the app decides which Foundry Local service to talk to.

Booting a service is the correct default but not a cheap one: the SDK's first
call downloads and registers execution providers, and on the reference machine
that stalled for over ten minutes behind a CUDA download while a perfectly good
service was already listening. Attaching to it instead took seconds. That gap is
why `connect` exists and why it looks for a running service before booting one,
so the decision it makes is worth pinning.
"""
from __future__ import annotations

import json
import subprocess
from types import SimpleNamespace

import pytest

from rag import foundry_client as fc

READY = {"service": {"state": "ready", "ready": True,
                     "webUrls": ["http://127.0.0.1:55544"]}}


@pytest.fixture
def spy(monkeypatch):
    """Record which path connect() took without touching a real runtime."""
    calls: list[tuple[str, str | None]] = []
    monkeypatch.setattr(fc.FoundryClient, "attach",
                        classmethod(lambda cls, url, **kw: calls.append(("attach", url))))
    monkeypatch.setattr(fc.FoundryClient, "__init__",
                        lambda self, *a, **kw: calls.append(("boot", None)) and None)
    return calls


def _cli(monkeypatch, stdout: str, returncode: int = 0) -> None:
    monkeypatch.setattr(
        fc.subprocess, "run",
        lambda *a, **kw: SimpleNamespace(returncode=returncode, stdout=stdout, stderr=""),
    )


# --- discovery ------------------------------------------------------------

def test_discovery_reads_the_url_the_cli_reports(monkeypatch):
    _cli(monkeypatch, json.dumps(READY))
    assert fc.discover_service_url() == "http://127.0.0.1:55544/v1"


def test_discovery_is_silent_when_the_cli_is_missing(monkeypatch):
    def explode(*a, **kw):
        raise FileNotFoundError("foundry")
    monkeypatch.setattr(fc.subprocess, "run", explode)
    assert fc.discover_service_url() is None


def test_discovery_is_silent_when_the_cli_times_out(monkeypatch):
    def explode(*a, **kw):
        raise subprocess.TimeoutExpired(cmd="foundry", timeout=8)
    monkeypatch.setattr(fc.subprocess, "run", explode)
    assert fc.discover_service_url() is None


def test_a_service_that_is_not_ready_is_not_a_service(monkeypatch):
    """`ready: false` means the runtime is starting; attaching would just fail."""
    _cli(monkeypatch, json.dumps({"service": {"ready": False,
                                              "webUrls": ["http://127.0.0.1:55544"]}}))
    assert fc.discover_service_url() is None


def test_unparseable_cli_output_is_not_a_url(monkeypatch):
    _cli(monkeypatch, "Foundry Local is starting...")
    assert fc.discover_service_url() is None


def test_a_trailing_slash_does_not_produce_a_double_slash(monkeypatch):
    _cli(monkeypatch, json.dumps({"service": {"ready": True,
                                              "webUrls": ["http://127.0.0.1:55544/"]}}))
    assert fc.discover_service_url() == "http://127.0.0.1:55544/v1"


# --- connect() precedence -------------------------------------------------

def test_explicit_url_wins_over_everything(monkeypatch, spy):
    monkeypatch.setattr(fc, "FOUNDRY_BASE_URL", "http://127.0.0.1:1/v1")
    monkeypatch.setattr(fc, "discover_service_url", lambda: "http://127.0.0.1:2/v1")
    fc.FoundryClient.connect("http://127.0.0.1:3/v1")
    assert spy == [("attach", "http://127.0.0.1:3/v1")]


def test_the_environment_wins_over_discovery(monkeypatch, spy):
    monkeypatch.setattr(fc, "FOUNDRY_BASE_URL", "http://127.0.0.1:1/v1")
    monkeypatch.setattr(fc, "discover_service_url", lambda: "http://127.0.0.1:2/v1")
    fc.FoundryClient.connect()
    assert spy == [("attach", "http://127.0.0.1:1/v1")]


def test_discovery_is_used_when_nothing_is_configured(monkeypatch, spy):
    """The case that matters: plain `streamlit run app.py`, no env var set."""
    monkeypatch.setattr(fc, "FOUNDRY_BASE_URL", "")
    monkeypatch.setattr(fc, "discover_service_url", lambda: "http://127.0.0.1:55544/v1")
    fc.FoundryClient.connect()
    assert spy == [("attach", "http://127.0.0.1:55544/v1")]


def test_without_a_service_it_boots(monkeypatch, spy):
    monkeypatch.setattr(fc, "FOUNDRY_BASE_URL", "")
    monkeypatch.setattr(fc, "discover_service_url", lambda: None)
    fc.FoundryClient.connect()
    assert spy == [("boot", None)]


def test_a_blank_env_var_is_not_a_url(monkeypatch, spy):
    monkeypatch.setattr(fc, "FOUNDRY_BASE_URL", "   ")
    monkeypatch.setattr(fc, "discover_service_url", lambda: None)
    fc.FoundryClient.connect()
    assert spy == [("boot", None)]


def test_a_dead_service_falls_back_to_booting(monkeypatch):
    """Discovery found a URL but attaching failed — boot rather than give up."""
    calls: list[str] = []

    def attach(cls, url, **kw):
        calls.append("attach")
        raise ConnectionError("connection refused")

    monkeypatch.setattr(fc.FoundryClient, "attach", classmethod(attach))
    monkeypatch.setattr(fc.FoundryClient, "__init__",
                        lambda self, *a, **kw: calls.append("boot") and None)
    monkeypatch.setattr(fc, "FOUNDRY_BASE_URL", "")
    monkeypatch.setattr(fc, "discover_service_url", lambda: "http://127.0.0.1:9/v1")

    fc.FoundryClient.connect()
    assert calls == ["attach", "boot"]


def test_connect_reports_what_it_is_doing(monkeypatch, spy):
    """The UI shows these lines; an empty status bar is its own kind of bug."""
    monkeypatch.setattr(fc, "FOUNDRY_BASE_URL", "")
    monkeypatch.setattr(fc, "discover_service_url", lambda: "http://127.0.0.1:55544/v1")
    said: list[str] = []
    fc.FoundryClient.connect(on_status=said.append)
    assert said and "55544" in said[0]


# --- warm_up --------------------------------------------------------------

def test_warm_up_touches_both_models(monkeypatch):
    """A cold chat model is the first question's problem unless it is loaded here."""
    client = fc.FoundryClient.__new__(fc.FoundryClient)
    client.chat_model = SimpleNamespace(id="qwen3-1.7b-generic-cpu")
    touched: list[str] = []
    monkeypatch.setattr(fc.FoundryClient, "embed_one",
                        lambda self, text: touched.append("embed") or [0.0])
    monkeypatch.setattr(fc.FoundryClient, "chat",
                        lambda self, s, u, **kw: touched.append("chat") or "ok")

    timings = client.warm_up()
    assert touched == ["embed", "chat"]
    assert set(timings) == {"embed", "chat"}


def test_warm_up_asks_for_one_token(monkeypatch):
    """The point is loading the model, not generating text."""
    client = fc.FoundryClient.__new__(fc.FoundryClient)
    client.chat_model = SimpleNamespace(id="qwen3-1.7b-generic-cpu")
    seen: dict = {}
    monkeypatch.setattr(fc.FoundryClient, "embed_one", lambda self, text: [0.0])
    monkeypatch.setattr(fc.FoundryClient, "chat",
                        lambda self, s, u, **kw: seen.update(kw) or "ok")

    client.warm_up()
    assert seen.get("max_tokens") == 1


# --- Which build of the model to talk to ----------------------------------
def test_an_accelerated_build_is_preferred_over_the_cpu_one():
    """Same model, same question: 30 seconds on CUDA, 141 on CPU.

    Which variant a service has listed first is arbitrary, so the choice cannot
    be left to list order.
    """
    ids = ["qwen3-1.7b-generic-cpu:2", "qwen3-1.7b-cuda-gpu:2", "phi-4-mini-cpu"]
    assert fc._pick_variant(ids, "qwen3-1.7b") == "qwen3-1.7b-cuda-gpu:2"


def test_the_only_build_available_is_used_even_on_cpu():
    ids = ["qwen3-embedding-0.6b-generic-cpu:1"]
    assert fc._pick_variant(ids, "qwen3-embedding-0.6b") == "qwen3-embedding-0.6b-generic-cpu:1"


def test_an_unlisted_alias_falls_back_to_itself():
    """The service may resolve an alias the /v1/models listing does not spell out."""
    assert fc._pick_variant(["something-else"], "qwen3-1.7b") == "qwen3-1.7b"
