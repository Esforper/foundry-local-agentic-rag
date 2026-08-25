"""Reusable UI components (HTML/CSS built on ui.theme classes).

Every optional third-party widget degrades gracefully: if the package is not
installed the app still runs with a plain-Streamlit fallback.
"""
from __future__ import annotations

import html
import re

import streamlit as st

from .theme import COLORS, score_color

# --- optional dependency: annotated-text (source highlighting) ---
try:
    from annotated_text import annotated_text  # type: ignore
    _HAS_ANNOTATED = True
except Exception:  # pragma: no cover - optional
    _HAS_ANNOTATED = False

# Small Turkish stopword set so highlighting picks meaningful query terms only.
_STOPWORDS = {
    "için", "nedir", "nelerdir", "olan", "olur", "gibi", "daha", "çok", "hangi",
    "ile", "veya", "ya", "de", "da", "mi", "mu", "mı", "bir", "bu", "şu", "ne",
    "kim", "nasıl", "neden", "kadar", "göre", "ise", "ki", "the", "and", "için",
}


def _esc(text: str) -> str:
    return html.escape(str(text))


# --- Header ---------------------------------------------------------------
_PROFILE_LABEL = {
    "fast": "⚡ Hız profili",
    "balanced": "⚖️ Dengeli profil",
    "quality": "🎯 Kalite profili",
}


def app_header(chat_model: str, embed_model: str, profile: str = "fast") -> None:
    st.markdown(
        f"""
        <div class="dp-header">
          <div class="dp-header-title">
            <div class="dp-mark">📚</div>
            <div>
              <h1>Öğrenci Disiplin Süreçleri Asistanı</h1>
              <div class="dp-header-sub">
                <span class="dp-pill dot">Yerel &amp; çevrimdışı</span>
                &nbsp;<span class="dp-pill">{_esc(_PROFILE_LABEL.get(profile, profile))}</span>
                &nbsp;<span class="dp-pill neutral">Sohbet · {_esc(chat_model)}</span>
                &nbsp;<span class="dp-pill neutral">Embedding · {_esc(embed_model)}</span>
              </div>
            </div>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


#: One question per route, so a first-time user can see the router switch
#: strategies without having to invent a compound question themselves.
EXAMPLES = [
    ("⚡", "Sınavda kopya çeken öğrenciye hangi ceza verilir?", "tek odaklı → Basit"),
    ("🧠", "Kopya çeken bir öğrenci için süreç nasıl işler ve savunma hakkı nasıl kullanılır?",
     "bileşik soru → Derin"),
    ("🛠️", "Madde 54'e göre kınama cezası hangi eylemleri kapsar?", "madde atfı → Araçlı"),
    ("🚫", "Yemekhanede bugün ne var?", "alan dışı → Reddet"),
]


def example_questions() -> None:
    """Starter questions, labelled with the route each one triggers."""
    st.markdown(
        '<div class="dp-examples-title">Örnek sorular — her biri farklı bir stratejiyi tetikler</div>',
        unsafe_allow_html=True,
    )
    rows = "".join(
        f'<div class="dp-example"><span class="dp-example-icon">{icon}</span>'
        f'<span class="dp-example-q">{_esc(question)}</span>'
        f'<span class="dp-pill neutral">{_esc(note)}</span></div>'
        for icon, question, note in EXAMPLES
    )
    st.markdown(f'<div class="dp-examples">{rows}</div>', unsafe_allow_html=True)


# --- Metrics --------------------------------------------------------------
def metrics_row(doc_count: int, chunk_count: int) -> None:
    c1, c2 = st.columns(2)
    for col, val, label in (
        (c1, doc_count, "Yüklü belge"),
        (c2, chunk_count, "Toplam parça"),
    ):
        col.markdown(
            f"""<div class="dp-metric">
                  <div class="dp-metric-val">{val}</div>
                  <div class="dp-metric-label">{label}</div>
                </div>""",
            unsafe_allow_html=True,
        )


# --- Document row (card markup; the delete button is added by the caller) --
def document_card(source_name: str, chunk_count: int) -> None:
    st.markdown(
        f"""<div class="dp-card">
              <div class="dp-card-title">📄 {_esc(source_name)}</div>
              <div class="dp-card-meta">{chunk_count} parça</div>
            </div>""",
        unsafe_allow_html=True,
    )


# --- Empty state (CSS-animated; optional Lottie if a local asset exists) ---
def empty_state_docs() -> None:
    from .lottie import render_local_lottie

    shown = render_local_lottie("empty_docs", height=170)
    if not shown:
        st.markdown(
            """<div class="dp-empty">
                 <div class="dp-mark" style="margin:0 auto 8px;width:46px;height:46px;
                      font-size:24px;animation:dp-pulse 1.6s ease-in-out infinite;">📁</div>
                 <div class="dp-empty-title">Henüz belge yok</div>
                 <div>Yukarıdan PDF, TXT veya MD yükleyerek başla.</div>
               </div>""",
            unsafe_allow_html=True,
        )


# --- Similarity score bar (inline HTML string) ----------------------------
def score_bar_html(score: float) -> str:
    pct = max(0, min(100, round(float(score) * 100)))
    color = score_color(float(score))
    return (
        f'<div class="dp-score"><div class="dp-track">'
        f'<div class="dp-fill" style="width:{pct}%;background:{color};"></div></div>'
        f'<span class="dp-score-val">{score:.2f}</span></div>'
    )


# --- Verifier verdict card ------------------------------------------------
_VERDICT_META = {
    "grounded": ("grounded", "✅", "Cevap kaynaklara dayanıyor"),
    "partial": ("partial", "⚠️", "Cevap kısmen kaynaklara dayanıyor"),
    "ungrounded": ("ungrounded", "❌", "Cevapta kaynak dışı içerik olabilir"),
}


def verdict_card(verification: dict | None) -> None:
    v = verification or {}
    verdict = v.get("verdict", "unknown")
    meta = _VERDICT_META.get(verdict)
    if not meta:
        return
    cls, icon, title = meta
    note = _esc(v.get("note", "")).strip()
    note_html = f'<div class="dp-v-note">{note}</div>' if note else ""
    st.markdown(
        f"""<div class="dp-verdict {cls}">
              <div class="dp-v-icon">{icon}</div>
              <div><div class="dp-v-title">Doğrulayıcı ajan · {title}</div>{note_html}</div>
            </div>""",
        unsafe_allow_html=True,
    )


# --- Sources (score bar + optional highlighted preview) -------------------
def _query_terms(question: str) -> list[str]:
    terms = re.findall(r"\w{4,}", (question or "").lower(), flags=re.UNICODE)
    return [t for t in dict.fromkeys(terms) if t not in _STOPWORDS]


def _highlighted_preview(text: str, terms: list[str]) -> None:
    """Render preview with query terms highlighted (annotated-text or fallback)."""
    preview = text[:320] + ("…" if len(text) > 320 else "")
    if not terms:
        st.caption(preview)
        return
    pattern = re.compile("(" + "|".join(re.escape(t) for t in terms) + ")", re.IGNORECASE)
    if _HAS_ANNOTATED:
        parts: list = []
        for i, piece in enumerate(pattern.split(preview)):
            if not piece:
                continue
            if i % 2 == 1:  # captured (matched) group
                parts.append((piece, "", COLORS["brand_soft"]))
            else:
                parts.append(piece)
        annotated_text(*parts)
    else:  # fallback: markdown bold on matches
        st.caption(pattern.sub(r"**\1**", preview))


def render_sources(sources: list[dict], question: str = "") -> None:
    """Citation panel: document, section breadcrumb, similarity, matched preview.

    The breadcrumb is the part worth reading — "MADDE 54 › b) ... uzaklaştırma"
    tells the user which rule the answer came from, which a file name alone
    never does.
    """
    if not sources:
        return
    terms = _query_terms(question)
    with st.expander(f"📄 Kullanılan kaynaklar ({len(sources)})"):
        for s in sources:
            st.markdown(
                f'<div class="dp-src-doc">📄 {_esc(s["source_name"])}</div>'
                + (f'<div class="dp-src-section">{_esc(s["section"])}</div>'
                   if s.get("section") else ""),
                unsafe_allow_html=True,
            )
            # A section lookup (madde_getir) has no similarity score; a 0.00 bar
            # would read as "irrelevant" when it is simply not a search result.
            if s.get("score") is None:
                st.markdown(
                    '<span class="dp-pill neutral">madde ile doğrudan getirildi</span>',
                    unsafe_allow_html=True,
                )
            else:
                st.markdown(score_bar_html(s["score"]), unsafe_allow_html=True)
            _highlighted_preview(s.get("text", ""), terms)
            st.markdown('<div style="height:10px"></div>', unsafe_allow_html=True)


def error_result(exc: Exception, partial: list[str]) -> dict:
    """Turn a runtime failure into a normal answer so the chat survives it.

    Any text already streamed is kept — a truncated answer with an explicit note
    is more useful than an empty bubble, and it tells the user how far it got.
    """
    text = "".join(partial).strip()
    message = (
        f"⚠️ Cevap üretilirken bir hata oluştu: **{type(exc).__name__}: {exc}**\n\n"
        "Yerel çalışma zamanı uzun bir istemde bellek sınırına takılmış olabilir. "
        "Soruyu **⚡ Basit** modda tekrar deneyin ya da açık uygulamaları kapatın."
    )
    if text:
        message = f"{text}\n\n---\n\n{message}"
    return {
        "answer": message,
        "sources": [],
        "trace": {"route": {"mode": "hata", "reason": str(exc)[:200]},
                  "verification": {"verdict": "skipped", "note": ""}},
    }


def answer_meta(trace: dict | None, model: str) -> None:
    """One-line strip under an answer: which route ran, how long it took."""
    if not trace:
        return
    from .agent_view import ROUTE_META

    mode = (trace.get("route") or {}).get("mode", "basit")
    icon, title, _ = ROUTE_META.get(mode, ("•", mode, ""))
    chips = [f'<span class="dp-pill">{icon} {_esc(title)}</span>']
    if (elapsed := trace.get("elapsed")) is not None:
        chips.append(f'<span class="dp-pill neutral">⏱ {elapsed:.1f} sn</span>')
    if (rounds := trace.get("rounds")) is not None:
        chips.append(f'<span class="dp-pill neutral">🛠 {rounds} araç turu</span>')
    if trace.get("repaired"):
        chips.append('<span class="dp-pill neutral">🔁 yeniden üretildi</span>')
    chips.append(f'<span class="dp-pill neutral">{_esc(model)}</span>')
    st.markdown(f'<div class="dp-meta">{"".join(chips)}</div>', unsafe_allow_html=True)
