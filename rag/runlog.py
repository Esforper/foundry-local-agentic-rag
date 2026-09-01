"""Run logging: what the agent did, written to files you can open afterwards.

Why this exists
---------------
The failures that matter here happen *once*, in front of someone, and are gone
when the browser is closed: the model picked the wrong tool, or collapsed into a
loop, or the answer looked fine but the grounding check disagreed. Streamlit
prints some of it to the terminal it was started from, mixes it with framework
noise, and keeps none of it.

So every run writes two files under `logs/`:

    logs/asistan.log     human-readable, one line per step, rotated at 2 MB
    logs/sorular.jsonl   one JSON object per question — the whole trace, greppable

The JSONL file is the one to reach for when comparing runs ("how often does it
call the wrong tool?"); the .log file is the one to read when a single question
misbehaved.

Attaching a handler to the *root* logger is deliberate: it also captures the
asyncio and Streamlit noise that otherwise only exists in a terminal window —
including the `ConnectionResetError` Windows raises when a browser tab closes
mid-answer, which looks alarming and is not.
"""
from __future__ import annotations

import json
import logging
import logging.handlers
from datetime import datetime
from pathlib import Path

from .config import BASE_DIR

LOG_DIR = BASE_DIR / "logs"
TEXT_LOG = LOG_DIR / "asistan.log"
JSONL_LOG = LOG_DIR / "sorular.jsonl"

#: Two megabytes is a few thousand answers; three of them is more history than
#: anyone reads and still small enough to hand to someone.
_MAX_BYTES = 2 * 1024 * 1024
_BACKUPS = 3

log = logging.getLogger("rag")

_configured = False


def setup(level: int = logging.INFO) -> None:
    """Attach the file handlers. Safe to call on every Streamlit rerun.

    Idempotent by design: Streamlit re-executes the script top to bottom on
    every interaction, and a `setup()` that added a handler each time would
    write the tenth answer ten times over.
    """
    global _configured
    if _configured:
        return

    LOG_DIR.mkdir(parents=True, exist_ok=True)
    handler = logging.handlers.RotatingFileHandler(
        TEXT_LOG, maxBytes=_MAX_BYTES, backupCount=_BACKUPS, encoding="utf-8"
    )
    handler.setFormatter(logging.Formatter(
        "%(asctime)s  %(levelname)-7s %(name)-12s %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    ))
    handler.set_name("rag-file")

    root = logging.getLogger()
    if not any(getattr(h, "name", "") == "rag-file" for h in root.handlers):
        root.addHandler(handler)
    root.setLevel(min(root.level or level, level))
    log.setLevel(level)
    _configured = True
    log.info("─" * 60)
    log.info("oturum başladı · log: %s", TEXT_LOG)


def models(chat_id: str, embed_id: str, base_url: str) -> None:
    """Which build of each model this session is talking to, and where.

    Worth its own line: the CPU and CUDA builds of the same alias differ by a
    factor of seven on this hardware, and nothing else in the log says which one
    answered.
    """
    hardware = "CPU" if "cpu" in (chat_id or "").lower() else "hızlandırılmış (GPU/NPU)"
    log.info("model: %s · gömme: %s · servis: %s · donanım: %s",
             chat_id, embed_id, base_url or "?", hardware)


def question(text: str) -> None:
    log.info("── SORU: %s", (text or "").strip()[:300])


def node(name: str, elapsed: float) -> None:
    log.info("   [%6.1f sn] düğüm: %s", elapsed, name)


def tool(call: dict, elapsed: float) -> None:
    args = ", ".join(f"{k}={v!r}" for k, v in (call.get("args") or {}).items())
    log.info("   [%6.1f sn] araç: %s(%s) → tür=%s, %s parça, %.2f sn",
             elapsed, call.get("name"), args, call.get("kind"),
             call.get("hits"), call.get("seconds") or 0.0)
    if note := call.get("note"):
        log.warning("            not: %s", note)


def collapsing() -> None:
    log.warning("   cevap kendini tekrarlamaya başladı — ekrana basmayı kestik")


def finished(record: dict) -> None:
    """Summarise a finished question, and append the full trace as JSON."""
    trace = record.get("trace") or {}
    verification = trace.get("verification") or {}
    level = logging.WARNING if trace.get("collapsed") or trace.get("fallback") else logging.INFO
    log.log(
        level,
        "   BİTTİ %.1f sn · mod=%s · tur=%s · yedek=%s · kurtarıldı=%s · onarıldı=%s "
        "· bozuldu=%s · dayanak=%s",
        trace.get("elapsed") or 0.0, trace.get("mode"), trace.get("rounds"),
        trace.get("fallback"), trace.get("recovered"), trace.get("repaired"),
        trace.get("collapsed"),
        verification.get("verdict"),
    )
    if note := verification.get("note"):
        log.info("   doğrulayıcı: %s", note)
    log.info("   cevap: %s", (record.get("answer") or "").replace("\n", " ")[:400])
    _append_jsonl(record)


def failed(exc: BaseException, question_text: str) -> None:
    log.exception("   HATA · soru=%r · %s: %s", question_text[:120], type(exc).__name__, exc)
    _append_jsonl({
        "soru": question_text,
        "hata": f"{type(exc).__name__}: {exc}",
        "answer": "", "sources": [], "trace": {},
    })


def _append_jsonl(record: dict) -> None:
    """One line per question. Never raises: a logging failure must not take the
    answer down with it.

    Writes nothing until `setup()` has run, so importing the agent — in a test,
    in the eval harness, in a notebook — does not start dropping files into the
    repository on its own.
    """
    if not _configured:
        return
    trace = record.get("trace") or {}
    row = {
        "zaman": datetime.now().isoformat(timespec="seconds"),
        "soru": record.get("soru") or record.get("question"),
        "mod": trace.get("mode"),
        "tur": trace.get("rounds"),
        "yedek_arama": trace.get("fallback"),
        "metinden_kurtarildi": trace.get("recovered"),
        "onarildi": trace.get("repaired"),
        "bozuldu": trace.get("collapsed"),
        "sure_sn": round(trace.get("elapsed") or 0.0, 1),
        "araclar": [
            {k: call.get(k) for k in ("name", "args", "kind", "hits", "seconds", "note")}
            for call in trace.get("tool_calls") or []
        ],
        "kaynaklar": [
            {"belge": s.get("source_name"), "madde": s.get("section"), "skor": s.get("score")}
            for s in record.get("sources") or []
        ],
        "dogrulama": trace.get("verification"),
        "cevap": record.get("answer"),
        "hata": record.get("hata"),
    }
    try:
        LOG_DIR.mkdir(parents=True, exist_ok=True)
        with JSONL_LOG.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    except OSError:  # noqa: BLE001 - a full disk must not break the assistant
        log.warning("JSONL kaydı yazılamadı", exc_info=True)
