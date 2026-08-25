"""Streamlit UI for the local disciplinary-process RAG assistant.

Run with:  python -m streamlit run app.py

The chat tab is built around the router: by default the assistant *chooses* how
to answer each question (refuse / one-shot / decompose / use tools) and shows
that choice, because on CPU inference the choice is the difference between
half a minute and several. The mode selector can override it so the routes can
be compared on the same question.

This file stays a thin orchestration layer; look-and-feel lives in ui/.
"""
import streamlit as st

from rag import store
from rag.agents.orchestrator import Orchestrator
from rag.config import CHAT_MODEL_ALIAS, EMBED_MODEL_ALIAS, PROFILE
from rag.foundry_client import FoundryClient
from rag.ingest import ingest_file
from ui import chat as chatui
from ui import components as C
from ui import docs_view, tests_view
from ui.agent_view import (
    LiveAgentSteps,
    render_agent_trace,
    render_route_card,
    render_tool_calls,
)
from ui.theme import inject_css

st.set_page_config(page_title="Disiplin Süreçleri Asistanı", page_icon="📚", layout="wide")
inject_css()

#: Label -> force_mode passed to the orchestrator (None lets the router decide).
MODES = {
    "🤖 Otomatik": None,
    "⚡ Basit": "basit",
    "🧠 Derin": "derin",
    "🛠️ Araçlı": "arac",
}


@st.cache_resource(show_spinner="Foundry Local'e bağlanılıyor, modeller hazırlanıyor "
                                "(ilk açılışta birkaç dakika sürebilir)...")
def get_foundry_client() -> FoundryClient:
    """Connect once per process (cached across sessions and Streamlit reruns).

    Set FOUNDRY_BASE_URL to the URL `foundry status` prints and this attaches to
    the running service instead of booting a second one — seconds instead of the
    execution-provider download.
    """
    return FoundryClient.connect()


store.init_db()
C.app_header(CHAT_MODEL_ALIAS, EMBED_MODEL_ALIAS, PROFILE)

tab_chat, tab_docs, tab_tests = st.tabs(["💬 Sohbet", "📁 Belgeler", "🧪 Testler"])

# --- Chat tab -------------------------------------------------------------
with tab_chat:
    chatui.ensure_history()

    top_l, top_r = st.columns([5, 1], vertical_alignment="bottom")
    with top_l:
        mode_label = st.radio(
            "Yanıt modu",
            list(MODES),
            horizontal=True,
            help="**Otomatik**: yönlendirici ajan soruyu inceleyip stratejiyi kendisi seçer "
                 "(model çağrısı yapmadan). **Basit**: tek adımda getir-cevapla. "
                 "**Derin**: alt-sorulara böl, ayrı ayrı ara, sentezle. "
                 "**Araçlı**: model kendi aramasını yapar (belge_ara / madde_getir).",
        )
    with top_r:
        if st.button("🧹 Temizle", help="Sohbet geçmişini sil", use_container_width=True):
            chatui.clear()
            st.rerun()

    if not chatui.history():
        C.example_questions()

    chatui.render_history()

    if question := st.chat_input("Sorunuzu yazın…"):
        with st.chat_message("user"):
            st.markdown(question)
        chatui.add_user(question)

        client = get_foundry_client()
        with st.chat_message("assistant"):
            steps = LiveAgentSteps()
            route_slot = st.empty()
            answer_slot = st.empty()

            result = None
            buffer: list[str] = []
            try:
                for event in Orchestrator(client).answer_stream(
                    question, on_step=steps.start, force_mode=MODES[mode_label]
                ):
                    if event["type"] == "route":
                        steps.set_route(event["route"]["mode"])
                        with route_slot.container():
                            render_route_card(event["route"])
                    elif event["type"] == "delta":
                        buffer.append(event["text"])
                        answer_slot.markdown("".join(buffer))
                    elif event["type"] == "repaired":
                        # The streamed text collapsed; replace what the user saw.
                        buffer = [event["text"]]
                        answer_slot.markdown(event["text"])
                        st.toast("Cevap bozuk üretildi, yeniden denendi", icon="🔁")
                    else:
                        result = event
            except Exception as exc:  # noqa: BLE001 - shown to the user below
                # The local runtime can run out of memory on a long prompt. Losing
                # the whole conversation to that would be worse than the failure
                # itself, so the error becomes an answer and the chat continues.
                result = C.error_result(exc, buffer)

            if result is None:
                # The stream ended without a final event — treat it like a failure
                # rather than letting a None reach the renderer.
                result = C.error_result(RuntimeError("Akış tamamlanmadı."), buffer)

            trace = result["trace"]
            steps.finish(trace.get("elapsed"))
            answer_slot.markdown(result["answer"])
            C.answer_meta(trace, CHAT_MODEL_ALIAS)
            C.verdict_card(trace.get("verification"))
            render_tool_calls(trace.get("tool_calls", []))
            render_agent_trace(trace)
            C.render_sources(result["sources"], question)

        chatui.add_assistant(result["answer"], result["sources"], trace, question)

# --- Documents tab --------------------------------------------------------
with tab_docs:
    docs_view.render(get_foundry_client, ingest_file)

# --- Tests tab ------------------------------------------------------------
with tab_tests:
    st.subheader("📋 Plan Uyum Matrisi")
    st.caption("Projenin, plan PDF'sindeki her gereksinimi nasıl karşıladığı.")
    tests_view.render_plan_matrix()

    st.divider()
    st.subheader("🧪 Birim Testleri")
    st.caption("Model gerektirmez — çekirdek mantık (chunking, retrieval, ajanlar) + plan-uyum kontrolleri.")
    tests_view.render_unit_tests()

    st.divider()
    st.subheader("▶️ Canlı Değerlendirme")
    st.caption("Gerçek modeli çalıştırır: cevaplanabilir / cevaplanamaz / edge soru seti, gecikme ölçümü.")
    tests_view.render_eval(get_foundry_client)
