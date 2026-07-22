"""Streamlit UI for the local disciplinary-process RAG assistant.

Run with:  streamlit run app.py
"""
import streamlit as st

from rag import store
from rag.answer import answer_query
from rag.config import CHAT_MODEL_ALIAS, EMBED_MODEL_ALIAS
from rag.foundry_client import FoundryClient
from rag.ingest import ingest_file

st.set_page_config(page_title="Disiplin Süreçleri Asistanı", page_icon="📚", layout="wide")


@st.cache_resource(show_spinner="Foundry Local başlatılıyor, modeller yükleniyor "
                                "(ilk açılışta birkaç dakika sürebilir)...")
def get_foundry_client() -> FoundryClient:
    """Boot Foundry Local once per session (cached across Streamlit reruns)."""
    return FoundryClient()


store.init_db()

st.title("📚 Öğrenci Disiplin Süreçleri Asistanı")
st.caption(f"Yerel & çevrimdışı · Sohbet: {CHAT_MODEL_ALIAS} · Embedding: {EMBED_MODEL_ALIAS}")

tab_docs, tab_chat = st.tabs(["📁 Belgeler", "💬 Sohbet"])

# --- Documents tab ---
with tab_docs:
    st.subheader("Belge Yükle")
    uploaded = st.file_uploader(
        "PDF, TXT veya MD dosyası (birden fazla seçebilirsin)",
        type=["pdf", "txt", "md"],
        accept_multiple_files=True,
    )
    if uploaded:
        client = get_foundry_client()
        for uf in uploaded:
            with st.spinner(f"'{uf.name}' işleniyor..."):
                result = ingest_file(uf.name, uf.getvalue(), client, source_name=uf.name)
            if result["status"] == "ingested":
                st.success(f"✅ {uf.name} eklendi ({result['chunks']} parça).")
            elif result["status"] == "skipped":
                st.info(f"ℹ️ {uf.name} zaten yüklüydü, atlandı.")
            else:
                st.error(f"❌ {uf.name} işlenemedi: {result.get('reason')}")

    st.divider()
    st.subheader("Yüklü Belgeler")
    docs = store.list_documents()
    if not docs:
        st.write("Henüz belge yok. Yukarıdan yükleyerek başla.")
    else:
        for d in docs:
            col_name, col_count, col_del = st.columns([5, 2, 1])
            col_name.write(f"**{d['source_name']}**")
            col_count.write(f"{d['chunk_count']} parça")
            if col_del.button("🗑️ Sil", key=f"del_{d['id']}"):
                store.delete_document(d["id"])
                st.rerun()

# --- Chat tab ---
with tab_chat:
    st.subheader("Soru Sor")
    question = st.text_input(
        "Sorunuz",
        placeholder="Örn: Sınavda kopya çekerken yakalanan öğrenci için süreç ve ceza seçenekleri nelerdir?",
    )
    if st.button("Cevapla", type="primary") and question.strip():
        client = get_foundry_client()
        with st.spinner("Cevap hazırlanıyor..."):
            result = answer_query(question, client)
        st.markdown("### Cevap")
        st.write(result["answer"])
        if result["sources"]:
            with st.expander("Kullanılan kaynaklar"):
                for s in result["sources"]:
                    st.markdown(f"**{s['source_name']}** — benzerlik: {s['score']:.2f}")
                    preview = s["text"][:300] + ("..." if len(s["text"]) > 300 else "")
                    st.caption(preview)
