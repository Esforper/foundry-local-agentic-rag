"""Reusable UI components (HTML/CSS built on ui.theme classes).

Markup here is emitted as HTML rather than assembled from Streamlit widgets
wherever the layout matters — the masthead and the article spine are grids, and
a grid cannot be built out of separate st.* calls.
"""
from __future__ import annotations

import html
import re

import streamlit as st

from rag.focus import figures

from .theme import score_color

# Small Turkish stopword set so highlighting picks meaningful query terms only.
_STOPWORDS = {
    "için", "nedir", "nelerdir", "olan", "olur", "gibi", "daha", "çok", "hangi",
    "ile", "veya", "ya", "de", "da", "mi", "mu", "mı", "bir", "bu", "şu", "ne",
    "kim", "nasıl", "neden", "kadar", "göre", "ise", "ki", "the", "and", "için",
}


def _esc(text) -> str:
    return html.escape(str(text))


#: Turkish casing rules differ from the default: dotted i uppercases to İ and
#: dotless ı to I. Both CSS `text-transform` and `str.upper()` get this wrong,
#: so labels are uppercased here and the CSS leaves them alone.
_TR_UPPER = str.maketrans({"i": "İ", "ı": "I"})


def tr_upper(text: str) -> str:
    return text.translate(_TR_UPPER).upper()


# --- Masthead -------------------------------------------------------------
_PROFILE_LABEL = {"fast": "Hız", "balanced": "Dengeli", "quality": "Kalite"}


def app_header(chat_model: str, embed_model: str, profile: str = "fast",
               documents: int | None = None, chunks: int | None = None) -> None:
    """The masthead: what this is, what it has read, and what it runs on.

    Built like the front page of an official publication because that is what
    the assistant quotes all day — seal, wordmark, foil rule, then the issue
    line. The corpus counts belong up here rather than only in the Belgeler tab:
    the first question anyone has about a document assistant is what it has
    read, and an answer is worth less if you cannot see the size of the shelf.
    """
    facts = ['<span class="dp-fact dp-live">yerel · çevrimdışı</span>']
    if documents is not None and chunks is not None:
        facts.append(
            f'<span class="dp-fact"><b>{documents}</b> belge · <b>{chunks}</b> parça</span>'
        )
    facts += [
        f'<span class="dp-fact">sohbet <b>{_esc(chat_model)}</b></span>',
        f'<span class="dp-fact">gömme <b>{_esc(embed_model)}</b></span>',
        f'<span class="dp-fact">profil <b>{_esc(_PROFILE_LABEL.get(profile, profile))}</b></span>',
    ]
    st.markdown(
        f"""
        <div class="dp-masthead">
          <div class="dp-mast-top">
            <div class="dp-seal">§</div>
            <div class="dp-mast-words">
              <div class="dp-eyebrow">ÖĞRENCİ İŞLERİ · YÖNETMELİK MASASI</div>
              <h1>Okul Yönetmeliği Asistanı</h1>
              <div class="dp-mast-lede">
                Ders, sınav, burs, disiplin — sorunuzu yazın; asistan yüklü
                yönetmelikleri kendisi arar ve cevabını dayandığı maddeyle verir.
              </div>
            </div>
          </div>
          <div class="dp-mast-rule"></div>
          <div class="dp-mast-rail">{"".join(facts)}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


#: Starter questions — and every one of them was run against the real model
#: before it was put here.
#:
#: Every one of these was run against the live model and the corpus before it
#: was listed here, and the answer checked against the article it came from —
#: a starter question that fails is worse than no starter question. Questions
#: that *looked* good and were dropped for failing that check: "Bir akademik
#: yıl için en az kaç AKTS kredisi gerekir?" (answered 360, which is the
#: six-year programme total), "Sınav kâğıdının yeniden incelenmesi için kaç iş
#: günü?" (answered 2, the article says three), "Disiplin cezası kaç yıl içinde
#: verilmezse zamanaşımına uğrar?" (looped), and "Final sınavından en az kaç
#: puan almak gerekir?" — that last one is instructive: the article puts both
#: numbers in one sentence ("ders başarı notunun ... en az 60, final ... en az
#: 50"), and the model answered 50 on one run and 60 on the next. A question
#: whose answer shares a sentence with a second number is not a question this
#: model answers reliably, and the starter screen is not the place to find out.
#:
#: Five ask the documents and one does not, on purpose: the last one shows that
#: the agent can decline to search, which is the half of the design that is
#: invisible when every example retrieves.
#:
#: Doğrulanmış cevaplar: %70 · otuz gün · on beş gün · yedi gün · MADDE 16 a–e.
EXAMPLES = [
    "Teorik derslere en az yüzde kaç devam zorunludur?",
    "Disiplin soruşturması en geç kaç gün içinde sonuçlandırılır?",
    "Disiplin cezasına kaç gün içinde itiraz edilebilir?",
    "Öğrenciye savunma için en az kaç gün süre verilir?",
    "Burs hangi durumlarda kesilir?",
    "Sen nesin, neler yapabilirsin?",
]


def example_questions() -> str | None:
    """The empty state, as an invitation to act. Returns the question clicked.

    Real buttons rather than a printed list: an empty screen that only *shows*
    what could be asked still leaves the first move to the reader, and the
    first move is the one that costs a demo its momentum.
    """
    st.markdown(
        f'<div class="dp-examples-title">{tr_upper("Şunları sorabilirsiniz")}</div>',
        unsafe_allow_html=True,
    )
    picked = None
    columns = st.columns(2)
    for i, question in enumerate(EXAMPLES):
        if columns[i % 2].button(question, key=f"ornek_{i}", use_container_width=True):
            picked = question
    return picked


# --- The answer ------------------------------------------------------------
_ANSWER_SEQ = "dp_answer_seq"


def answer_card(text: str, key: str | None = None) -> None:
    """Render an answer as the answer, not as one more block in the bubble.

    An assistant message carries four things — the answer, the tools that were
    run, the grounding verdict and the sources — and they used to be set at the
    same size, so the eye had nothing to land on. This gives the answer its own
    label, its own type size and a closing rule; the rest keeps the size it had.

    `key` scopes the styling (Streamlit stamps it on the DOM as `st-key-…`), so
    it must be unique per rendered answer. Callers replaying a history pass the
    message index; a live answer gets the next number in the session.
    """
    if key is None:
        st.session_state[_ANSWER_SEQ] = st.session_state.get(_ANSWER_SEQ, 0) + 1
        key = f"canli{st.session_state[_ANSWER_SEQ]}"
    with st.container(key=f"dpcevap_{key}"):
        stated = figures(text)
        if len(stated) == 1:
            # The figure is the answer to most questions asked here, and it is
            # the thing a reader scans for. Pulled out only when the answer
            # states exactly one: with two in play there is no way to know
            # which one the question wanted, and a confidently displayed wrong
            # number is worse than none.
            st.markdown(
                f'<p class="dp-answer-label">CEVAP</p>'
                f'<p class="dp-answer-figure">{html.escape(stated[0])}</p>',
                unsafe_allow_html=True,
            )
        else:
            st.markdown('<p class="dp-answer-label">CEVAP</p>', unsafe_allow_html=True)
        st.markdown(text)


# --- Metrics --------------------------------------------------------------
def metrics_row(doc_count: int, chunk_count: int) -> None:
    c1, c2 = st.columns(2)
    for col, val, label in (
        (c1, doc_count, tr_upper("Yüklü belge")),
        (c2, chunk_count, tr_upper("Toplam parça")),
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
              <div class="dp-card-title">{_esc(source_name)}</div>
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
                 <div class="dp-seal" style="margin:0 auto;">§</div>
                 <div class="dp-empty-title">Raf boş</div>
                 <div>Yukarıdan bir PDF, TXT ya da MD yükleyin; asistan onu okusun.</div>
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


# --- The stamp: the grounding verdict, pressed onto the answer ------------
_STAMP = {
    "grounded": ("grounded", "✓", "DAYANAKLI", "Kaynaklara dayanıyor"),
    "partial": ("partial", "!", "KISMİ", "Kısmen kaynaklara dayanıyor"),
    "ungrounded": ("ungrounded", "✕", "ŞÜPHELİ", "Kaynak dışı içerik olabilir"),
}


def verdict_card(verification: dict | None) -> None:
    """Stamp the answer with what the grounding check found.

    Only three verdicts get a stamp. "skipped" and "unknown" deliberately show
    nothing: a stamp that says "not checked" would still read, at a glance, as a
    stamp — and the whole value of this mark is that it means something.
    """
    meta = _STAMP.get((verification or {}).get("verdict", ""))
    if not meta:
        return
    cls, glyph, word, title = meta
    note = _esc((verification or {}).get("note", "")).strip()
    st.markdown(
        f"""<div class="dp-stamp-row">
              <div class="dp-stamp {cls}">
                <div class="dp-stamp-glyph">{glyph}</div>
                <div class="dp-stamp-word">{word}</div>
              </div>
              <div>
                <div class="dp-stamp-title">{title}</div>
                <div class="dp-stamp-note">{note}</div>
              </div>
            </div>""",
        unsafe_allow_html=True,
    )


# --- Sources: the article spine ------------------------------------------
def _query_terms(question: str) -> list[str]:
    terms = re.findall(r"\w{4,}", (question or "").lower(), flags=re.UNICODE)
    return [t for t in dict.fromkeys(terms) if t not in _STOPWORDS]


def _highlight(text: str, terms: list[str], budget: int = 340) -> str:
    """Escaped passage preview with the question's own words marked."""
    preview = text[:budget] + ("…" if len(text) > budget else "")
    escaped = _esc(preview)
    if not terms:
        return escaped
    pattern = re.compile("(" + "|".join(re.escape(t) for t in terms) + ")", re.IGNORECASE)
    return pattern.sub(r'<mark class="dp-hit">\g<1></mark>', escaped)


#: Breadcrumb levels kept in the gutter. The tail is the specific part —
#: "MADDE 54 › a) Kınama" says which rule; the ancestors above it repeat what
#: the document name already says, and a four-line gutter reads as noise.
_PATH_TAIL = 2
_PATH_MAX = 64
_BREADCRUMB = " › "


def short_path(path: str) -> str:
    """The most specific end of an article path, trimmed to fit the gutter.

    Ancestors are dropped from the front and length is trimmed from the back.
    Both ends matter but not equally: "MADDE 54 › b)" is what identifies the
    rule, so it survives, while the sentence that names the penalty can lose
    its tail and still be recognisable.
    """
    label = _BREADCRUMB.join(path.split(_BREADCRUMB)[-_PATH_TAIL:])
    return label if len(label) <= _PATH_MAX else label[: _PATH_MAX - 1].rstrip() + "…"


def spine_row(path: str | None, body: str, source_name: str = "") -> str:
    """One article-path row: the path hangs left, the text hangs beside it.

    `source_name` is omitted inside a single document's own outline, where
    repeating the file name on every line would say nothing.
    """
    label = _esc(short_path(path)) if path else "madde yolu yok"
    unpathed = "" if path else " dp-unpathed"
    doc = f'<span class="dp-spine-doc">{_esc(source_name)}</span>' if source_name else ""
    return (
        f'<div class="dp-spine">'
        f'<div class="dp-spine-path{unpathed}">{label}{doc}</div>'
        f'<div class="dp-spine-body">{body}</div>'
        f"</div>"
    )


def render_sources(sources: list[dict], question: str = "") -> None:
    """Citation panel, laid out the way the regulation itself is.

    The article path is the point, so it gets the left gutter rather than a
    footnote-sized chip: "MADDE 54 › b) … uzaklaştırma" is what tells the reader
    which rule the answer came from, and a file name alone never does.
    """
    if not sources:
        return
    terms = _query_terms(question)
    with st.expander(f"Kaynaklar · {len(sources)} belge parçası"):
        rows = []
        for s in sources:
            # A section lookup (madde_getir) carries no similarity score; a 0.00
            # bar would read as "irrelevant" when it is simply not a search hit.
            head = (score_bar_html(s["score"]) if s.get("score") is not None
                    else '<div class="dp-score"><span class="dp-score-val">'
                         "madde ile getirildi</span></div>")
            body = f'{head}<div style="margin-top:6px">{_highlight(s.get("text", ""), terms)}</div>'
            rows.append(spine_row(s.get("section"), body, s["source_name"]))
        st.markdown("".join(rows), unsafe_allow_html=True)


def error_result(exc: Exception, partial: list[str]) -> dict:
    """Turn a runtime failure into a normal answer so the chat survives it.

    Any text already streamed is kept — a truncated answer with an explicit note
    is more useful than an empty bubble, and it tells the user how far it got.
    """
    text = "".join(partial).strip()
    message = (
        f"⚠️ Cevap üretilirken bir hata oluştu: **{type(exc).__name__}: {exc}**\n\n"
        "Yerel çalışma zamanı uzun bir istemde bellek sınırına takılmış olabilir. "
        "Soruyu daha kısa yazıp tekrar deneyin ya da açık uygulamaları kapatın."
    )
    if text:
        message = f"{text}\n\n---\n\n{message}"
    return {
        "answer": message,
        "sources": [],
        "trace": {"tool_calls": [], "rounds": 0, "mode": "hata",
                  "error": str(exc)[:200],
                  "verification": {"verdict": "skipped", "note": ""}},
    }


def answer_meta(trace: dict | None, model: str) -> None:
    """One-line strip under an answer: what it cost, and whether it was retried."""
    if not trace:
        return
    parts = []
    if (elapsed := trace.get("elapsed")) is not None:
        parts.append(f"<span>süre <b>{elapsed:.1f} sn</b></span>")
    if rounds := trace.get("rounds"):
        parts.append(f"<span>araç turu <b>{rounds}</b></span>")
    if trace.get("recovered"):
        # Worth surfacing rather than hiding: the model asked for this tool, it
        # just wrote the request as prose instead of emitting it.
        parts.append("<span>araç çağrısı metinden kurtarıldı</span>")
    if trace.get("fallback"):
        # Worth surfacing: the model did not pick a tool and the graph picked
        # one for it, so the answer is plain RAG rather than an agent's choice.
        parts.append('<span class="dp-meta-flag">araç seçilemedi · aramaya düşüldü</span>')
    if trace.get("repaired"):
        parts.append('<span class="dp-meta-flag">cevap yeniden üretildi</span>')
    if trace.get("collapsed"):
        parts.append('<span class="dp-meta-flag">model iki denemede de bozuldu</span>')
    parts.append(f"<span>{_esc(model)}</span>")
    st.markdown(f'<div class="dp-meta">{"".join(parts)}</div>', unsafe_allow_html=True)
