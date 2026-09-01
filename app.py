"""Streamlit UI for the local school-regulations RAG assistant.

Run with:  python -m streamlit run app.py

One message box, one answer. There is no strategy selector: the agent decides
what to do by choosing a tool (search the regulations, look an article up, or
answer without documents), and the interface reports that decision rather than
asking the user to make it.

This file stays a thin orchestration layer; look-and-feel lives in ui/, and the
agent itself lives in rag/graph/.
"""
import streamlit as st

from rag import runlog, store
from rag.config import CHAT_MODEL_ALIAS, EMBED_MODEL_ALIAS, PROFILE
from rag.foundry_client import FoundryClient
from rag.graph import RegulationAgent
from rag.ingest import ingest_file
from ui import chat as chatui
from ui import components as C
from ui import docs_view, tests_view
from ui.agent_view import LiveAgentSteps
from ui.theme import inject_css

st.set_page_config(page_title="Okul Yönetmeliği Asistanı", page_icon="📜", layout="wide")
inject_css()
# Every run leaves a trace on disk: logs/asistan.log and logs/sorular.jsonl.
# Attached before anything else so a failure during boot is in the file too.
runlog.setup()


@st.cache_resource(show_spinner=False)
def _boot(_on_status=None) -> tuple[FoundryClient, dict]:
    """Connect and load both models, once per process.

    Deliberately emits no UI. Streamlit replays the elements a cached function
    wrote on the run that filled the cache, but not the updates made to them —
    so a status widget created in here comes back on every rerun still showing
    its first label, spinning forever next to an app that is long since ready.
    The leading underscore keeps the callback out of the cache key.
    """
    client = FoundryClient.connect(on_status=_on_status)
    return client, client.warm_up(on_status=_on_status)


def get_foundry_client() -> FoundryClient:
    """The client, plus a one-time account of what it cost to get ready.

    Models are loaded on page load rather than lazily, because a question asked
    on a cold runtime pays for the load, and the first question is usually the
    one someone is watching.
    """
    if st.session_state.get("_boot_reported"):
        return _boot()[0]
    with st.status("Foundry Local'e bağlanılıyor…", expanded=True) as status:
        client, timings = _boot(_on_status=lambda text: status.update(label=text))
        status.update(
            label=f"Modeller hazır · gömme {timings['embed']} sn "
                  f"· sohbet {timings['chat']} sn",
            state="complete", expanded=False,
        )
    st.session_state["_boot_reported"] = True
    return client


@st.cache_resource(show_spinner=False)
def get_agent(_client: FoundryClient) -> RegulationAgent:
    """One agent per process: building it compiles the graph and opens two model
    handles, neither of which changes between questions."""
    return RegulationAgent(_client)


store.init_db()
# The masthead is drawn into a slot claimed before the runtime is dialled, so it
# keeps its place at the top of the page while being filled in afterwards with
# the model ids the service actually resolved. Which *build* is running is the
# difference between a 30-second answer and a four-minute one on this machine
# (`qwen3-1.7b-cuda-gpu` against `-generic-cpu`), so it belongs on the screen
# rather than in a terminal someone has to go and read.
masthead = st.empty()
chat_label, embed_label = CHAT_MODEL_ALIAS, EMBED_MODEL_ALIAS

# Warm up on page load rather than on the first question. If the runtime cannot
# be reached the app still renders — the Belgeler tab and the saved evaluation
# results work without a model, and the error belongs next to the question that
# needed one, not in place of the whole page.
try:
    _client = get_foundry_client()
    chat_label = getattr(_client.chat_model, "id", CHAT_MODEL_ALIAS)
    embed_label = getattr(_client.embed_model, "id", EMBED_MODEL_ALIAS)
    runlog.models(chat_label, embed_label, getattr(_client, "base_url", ""))
except Exception as exc:  # noqa: BLE001 - surfaced as a banner, not a crash
    st.error(
        f"Foundry Local'e bağlanılamadı: **{type(exc).__name__}: {exc}**\n\n"
        "`foundry status` ile servisin çalıştığını doğrulayın; "
        "gerekirse `foundry model load qwen3-1.7b` ile modeli yükleyin."
    )

_docs = store.list_documents()
with masthead.container():
    C.app_header(chat_label, embed_label, PROFILE,
                 documents=len(_docs), chunks=sum(d["chunk_count"] for d in _docs))

tab_chat, tab_docs, tab_tests = st.tabs(["Sohbet", "Belgeler", "Testler"])

#: Shown in place of the answer while it is being rescued. Both replace text the
#: reader was already watching, so they say what happened rather than going blank.
_LOOPING = "_Model kendini tekrarlamaya başladı — cevap yeniden üretiliyor…_"
_RETRYING = "_Cevap yeniden üretiliyor…_"


def answer_question(question: str) -> dict:
    """Stream one answer into the page, and return it for the history.

    The stream is a single vocabulary of events (see `RegulationAgent.stream`),
    so this loop is the whole of the UI's knowledge about the agent: nodes drive
    the ledger, tool events are logged as they return, deltas are typed into the
    answer, and `repair` replaces what was typed when a generation collapsed.
    """
    steps = LiveAgentSteps()
    answer_slot = st.empty()
    buffer: list[str] = []
    result = None

    try:
        for event in get_agent(get_foundry_client()).stream(question):
            kind = event["type"]
            if kind == "node":
                if event["phase"] == "start":
                    if event["name"] == "repair":
                        # The repair turn is not painted: it is a second attempt
                        # at a generation that already failed, and watching the
                        # same collapse arrive twice helps nobody. Its result
                        # lands with the final event.
                        buffer.clear()
                        answer_slot.markdown(_RETRYING)
                        st.toast("Cevap bozuk üretildi, yeniden deneniyor", icon="🔁")
                    steps.begin(event["name"])
                else:
                    steps.done(event["name"])
            elif kind == "tool":
                steps.tool(event["call"])
            elif kind == "collapsing":
                # The model started repeating itself. Every further token is
                # more of the same, so the screen stops here rather than filling
                # with it while the graph decides what to do.
                buffer.clear()
                answer_slot.markdown(_LOOPING)
            elif kind == "delta":
                buffer.append(event["text"])
                answer_slot.markdown("".join(buffer) + "▌")
            elif kind == "final":
                result = event
    except Exception as exc:  # noqa: BLE001 - shown to the user as the answer
        # The local runtime can run out of memory on a long prompt. Losing the
        # whole conversation to that would be worse than the failure itself, so
        # the error becomes an answer and the chat continues — and the traceback
        # goes to logs/asistan.log, where it can still be read afterwards.
        runlog.failed(exc, question)
        result = C.error_result(exc, buffer)
        steps.fail(f"Hata: {type(exc).__name__}")

    if result is None:
        result = C.error_result(RuntimeError("Akış tamamlanmadı."), buffer)
        steps.fail("Akış tamamlanmadı")
    else:
        steps.finish(result["trace"].get("elapsed"))

    # The streamed text was plain, so the reader could watch it arrive; the
    # finished answer is typeset as one (see `C.answer_card`).
    with answer_slot.container():
        C.answer_card(result["answer"])
    return result


# --- Chat tab -------------------------------------------------------------
with tab_chat:
    chatui.ensure_history()

    # The conversation is drawn into a container declared before the input, so
    # the question box sits under it. Inside a tab `st.chat_input` renders where
    # it is called rather than pinning itself to the window, and called in
    # source order it would land above the answer it just produced.
    conversation = st.container()
    typed = st.chat_input("Bir soru sorun…")

    with conversation:
        picked = None
        if not chatui.history():
            starters = st.empty()
            with starters.container():
                picked = C.example_questions()
            if picked or typed:
                # This screen's job is done the moment it is used; leaving the
                # cards up while an answer is being written reads as an app that
                # ignored the click.
                starters.empty()
        else:
            _, col_clear = st.columns([6, 1], vertical_alignment="center")
            if col_clear.button("Temizle", help="Sohbet geçmişini sil", use_container_width=True):
                chatui.clear()
                st.rerun()

        chatui.render_history()

        if question := (typed or picked):
            with st.chat_message("user"):
                st.markdown(question)
            chatui.add_user(question)

            with st.chat_message("assistant"):
                result = answer_question(question)
                chatui.render_assistant_extras({
                    "trace": result["trace"], "sources": result["sources"],
                    "question": question,
                })

            chatui.add_assistant(result["answer"], result["sources"], result["trace"], question)

# --- Documents tab --------------------------------------------------------
with tab_docs:
    docs_view.render(get_foundry_client, ingest_file)

# --- Tests tab ------------------------------------------------------------
with tab_tests:
    st.subheader("Plan uyum matrisi")
    st.caption("Projenin, plan PDF'sindeki her gereksinimi nasıl karşıladığı.")
    tests_view.render_plan_matrix()

    st.divider()
    st.subheader("Birim testleri")
    st.caption("Model gerektirmez — çekirdek mantık (parçalama, getirme, graf) + plan-uyum kontrolleri.")
    tests_view.render_unit_tests()

    st.divider()
    st.subheader("Canlı değerlendirme")
    st.caption("Gerçek modeli çalıştırır: cevaplanabilir / cevaplanamaz / uç soru seti, gecikme ölçümü.")
    tests_view.render_eval(get_foundry_client)
