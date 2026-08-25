"""The upload panel's rerun guard.

`st.file_uploader` keeps returning its files on every rerun until the user
removes them, so a panel that ingests whatever the widget hands it and then
calls `st.rerun()` re-enters itself forever. The loop is invisible in a code
review and total in the browser — the page never settles and the demo is over.
These tests pin the guard that stops it.

Streamlit is stubbed rather than run: the behaviour under test is bookkeeping
between reruns, and a fake `st` lets a test *be* the second rerun.
"""
from __future__ import annotations

from types import SimpleNamespace

import pytest

from ui import docs_view


class _FakeStreamlit:
    """Just enough of the `st` surface for `_upload_panel`."""

    def __init__(self, uploaded):
        self._uploaded = uploaded
        self.session_state: dict = {}
        self.reruns = 0
        self.messages: list[tuple[str, str]] = []

    def file_uploader(self, *_args, **_kwargs):
        return self._uploaded

    def spinner(self, *_args, **_kwargs):
        class _Null:
            def __enter__(self): return None
            def __exit__(self, *exc): return False
        return _Null()

    def rerun(self):
        self.reruns += 1
        raise _Rerun

    def toast(self, *_a, **_k): pass
    def success(self, text, *_a, **_k): self.messages.append(("success", text))
    def info(self, text, *_a, **_k): self.messages.append(("info", text))
    def error(self, text, *_a, **_k): self.messages.append(("error", text))


class _Rerun(Exception):
    """Streamlit's rerun aborts the script run; the fake does the same."""


def _upload(name="Yönetmelik.pdf", file_id="u1"):
    return SimpleNamespace(name=name, size=1234, file_id=file_id,
                           getvalue=lambda: b"%PDF-1.4 ...")


def _run(st, ingest_calls, status="ingested"):
    """One Streamlit script run of the upload panel.

    A rerun ends the run rather than failing the test — that is what the real
    thing does, and the next `_run` call is the rerun.
    """
    def ingest_file(name, data, client, source_name=None):
        ingest_calls.append(name)
        return {"status": status, "filename": name, "chunks": 7}

    try:
        docs_view._upload_panel(lambda: object(), ingest_file)
    except _Rerun:
        pass


@pytest.fixture
def st(monkeypatch):
    fake = _FakeStreamlit([_upload()])
    monkeypatch.setattr(docs_view, "st", fake)
    return fake


def test_a_file_is_ingested_once_across_reruns(st):
    calls: list[str] = []

    _run(st, calls)          # the upload
    _run(st, calls)          # the rerun it triggered — same file still in the widget
    _run(st, calls)

    assert calls == ["Yönetmelik.pdf"]
    assert st.reruns == 1, "the panel must not rerun again once nothing is pending"


def test_the_outcome_stays_visible_after_the_rerun(st):
    """The success line is replayed from state.

    The rerun that refreshes the document list also wipes the message printed
    during ingestion, so a panel that only prints once shows the user nothing.
    """
    calls: list[str] = []
    _run(st, calls)
    st.messages.clear()
    _run(st, calls)

    assert [kind for kind, _ in st.messages] == ["success"]


def test_a_failed_file_reports_why_on_every_rerun(st):
    calls: list[str] = []
    _run(st, calls, status="failed")
    st.messages.clear()
    _run(st, calls, status="failed")

    kind, text = st.messages[0]
    assert kind == "error"
    assert "işlenemedi" in text


def test_a_second_distinct_file_is_still_ingested(st):
    calls: list[str] = []
    _run(st, calls)
    st._uploaded = [_upload(), _upload("Burs.pdf", file_id="u2")]
    _run(st, calls)

    assert calls == ["Yönetmelik.pdf", "Burs.pdf"]


def test_uploads_without_a_file_id_still_get_an_identity():
    """Older Streamlit builds expose no `file_id`; name+size must stand in."""
    legacy = SimpleNamespace(name="Burs.pdf", size=99, getvalue=lambda: b"")
    assert docs_view._upload_id(legacy) == "Burs.pdf:99"
