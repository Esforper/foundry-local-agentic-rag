"""Streamlit "Belgeler" tab: upload, inspect and remove the knowledge base.

Beyond upload/delete this view answers a question the old one could not: *how
was this document actually cut up?* Retrieval quality is decided at ingest time,
so being able to open a document and read its section breadcrumbs is the fastest
way to see whether chunking understood the file — and the clearest way to show
that it did.
"""
from __future__ import annotations

import html

import streamlit as st

from rag import store
from ui import components as C


def _esc(text) -> str:
    return html.escape(str(text))


#: Uploads already handled in this session, by Streamlit's per-upload id.
_HANDLED_KEY = "_handled_uploads"


def _upload_id(file) -> str:
    """Stable identity for one upload across reruns."""
    return getattr(file, "file_id", None) or f"{file.name}:{file.size}"


def _upload_panel(get_client, ingest_file) -> None:
    uploaded = st.file_uploader(
        "PDF, TXT veya MD dosyası (birden fazla seçebilirsin)",
        type=["pdf", "txt", "md"],
        accept_multiple_files=True,
    )
    if not uploaded:
        return

    # The widget keeps returning its files on every rerun until the user removes
    # them, so the panel has to remember what it already ingested. Without this
    # the rerun below re-enters here, finds the same file, and reruns again —
    # an endless loop the user cannot escape.
    handled: set[str] = st.session_state.setdefault(_HANDLED_KEY, set())
    pending = [f for f in uploaded if _upload_id(f) not in handled]
    results = st.session_state.setdefault("_upload_results", {})

    if pending:
        client = get_client()
        for file in pending:
            with st.spinner(f"'{file.name}' işleniyor (parçalanıyor ve gömülüyor)..."):
                result = ingest_file(file.name, file.getvalue(), client, source_name=file.name)
            handled.add(_upload_id(file))
            results[_upload_id(file)] = result
            if result["status"] == "ingested":
                st.toast(f"{file.name} eklendi", icon="✅")

    # Outcomes are replayed from state, not only printed once: the document list
    # below is redrawn on every rerun and the user must still see why a file is
    # missing from it.
    for file in uploaded:
        result = results.get(_upload_id(file))
        if not result:
            continue
        if result["status"] == "ingested":
            st.success(f"✅ {file.name} eklendi ({result['chunks']} parça).")
        elif result["status"] == "skipped":
            st.info(f"ℹ️ {file.name} zaten yüklüydü, atlandı.")
        else:
            # A failed file is not just "an error": the reason decides what the
            # user has to do next, so it is shown rather than a status code.
            st.error(f"❌ {file.name} işlenemedi — {result.get('detail', result.get('reason'))}")

    if pending:
        st.rerun()  # refresh the document list; `handled` stops this repeating


def _document_row(doc: dict) -> None:
    col_card, col_del = st.columns([8, 1], vertical_alignment="center")
    with col_card:
        C.document_card(doc["source_name"], doc["chunk_count"])
    if col_del.button("🗑️", key=f"del_{doc['id']}", help="Belgeyi sil"):
        store.delete_document(doc["id"])
        st.toast(f"{doc['source_name']} silindi", icon="🗑️")
        st.rerun()

    with st.expander(f"🔎 '{doc['source_name']}' nasıl parçalandı?"):
        _section_outline(doc["id"])


def _section_outline(doc_id: int, limit: int = 40) -> None:
    """Show the document's chunks as the section outline the chunker derived."""
    chunks = store.get_document_chunks(doc_id, limit=limit)
    if not chunks:
        st.caption("Bu belge için parça bulunamadı.")
        return

    st.caption(
        "Her satır bir parça. Başlık yolu (breadcrumb) parçanın metnine de eklenir; "
        "böylece bir liste hangi maddeye ait olduğunu kaybetmez."
    )
    for chunk in chunks:
        section = chunk["section"] or "—"
        preview = (chunk["text"] or "").split("\n", 1)[-1][:150]
        st.markdown(
            f'<div class="dp-outline">'
            f'<div class="dp-outline-sec">{_esc(section)}</div>'
            f'<div class="dp-outline-txt">{_esc(preview)}…</div>'
            f"</div>",
            unsafe_allow_html=True,
        )
    total = store.count_document_chunks(doc_id)
    if total > limit:
        st.caption(f"…ve {total - limit} parça daha.")


def render(get_client, ingest_file) -> None:
    st.subheader("Belge Yükle")
    _upload_panel(get_client, ingest_file)

    st.divider()

    docs = store.list_documents()
    C.metrics_row(len(docs), sum(d["chunk_count"] for d in docs))

    st.subheader("Yüklü Belgeler")
    if not docs:
        C.empty_state_docs()
        return
    for doc in docs:
        _document_row(doc)
