"""Plan-conformance tests.

Each test asserts that the repository actually satisfies a requirement from
`Summer School Foundry Local Plan.pdf`. The mapping lives in
`eval/plan_requirements.json`; the meta-test at the bottom guarantees every
requirement points at a real check here (so the matrix can never drift silently).

These are static/structural checks (no model needed) — the *functional* proof
that the assistant answers correctly on real questions is the live eval
(`python -m eval.run_eval`).
"""
from __future__ import annotations

import ast
import json
import sqlite3
from pathlib import Path
from types import SimpleNamespace

BASE = Path(__file__).resolve().parents[1]


def _src(rel: str) -> str:
    return (BASE / rel).read_text(encoding="utf-8")


# --- Phase 1: foundations ---
def test_foundry_client_local_llm():
    from rag.foundry_client import FoundryClient
    assert hasattr(FoundryClient, "chat")
    src = _src("rag/foundry_client.py")
    assert "FoundryLocalManager" in src  # runs the model locally / offline


def test_embeddings_available():
    from rag.foundry_client import FoundryClient
    assert hasattr(FoundryClient, "embed") and hasattr(FoundryClient, "embed_one")


def test_cosine_similarity_search():
    import numpy as np
    from rag.retrieve import _cosine_scores
    q = np.array([1.0, 0.0], dtype=np.float32)
    m = np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32)
    scores = _cosine_scores(q, m)
    assert scores[0] > 0.99 and abs(scores[1]) < 0.01


def test_sqlite_storage_schema(tmp_db):
    con = sqlite3.connect(tmp_db)
    try:
        tables = {r[0] for r in con.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        assert {"documents", "chunks"} <= tables
        chunk_cols = {r[1] for r in con.execute("PRAGMA table_info(chunks)")}
        assert {"text", "embedding", "doc_id"} <= chunk_cols
    finally:
        con.close()


def test_prompt_engineering_rules():
    from rag.answer import SYSTEM_PROMPT
    low = SYSTEM_PROMPT.lower()
    assert "yeterli bilgi bulunmuyor" in low          # "say you don't know"
    assert "uydurma" in low                            # do not fabricate
    assert "belge" in low or "madde" in low            # cite the source


def test_project_structure():
    for rel in ("rag/__init__.py", "rag/config.py", "app.py", "requirements.txt"):
        assert (BASE / rel).exists(), f"eksik: {rel}"


# --- Phase 2: implementation ---
def test_chunking_exists():
    from rag.ingest import _chunk_text
    assert _chunk_text("bir\niki\nüç")  # returns non-empty chunks


def test_ingest_embeds_chunks():
    src = _src("rag/ingest.py")
    assert "foundry_client.embed(" in src
    assert "store.add_document(" in src


def test_idempotent_ingestion(tmp_db):
    from rag import store
    src = _src("rag/ingest.py")
    assert "_file_hash" in src and "document_exists" in src
    assert store.document_exists("nope") is False
    store.add_document("f", "F", "hASH", chunks=[])
    assert store.document_exists("hASH") is True


def test_get_top_chunks_topk(tmp_db, fake_client):
    from rag import store
    from rag.retrieve import get_top_chunks
    texts = [f"belge parçası {i}" for i in range(5)]
    embs = fake_client.embed(texts)
    store.add_document("f", "F", "h1", chunks=[
        {"ordinal": i, "section": None, "text": t, "embedding": e}
        for i, (t, e) in enumerate(zip(texts, embs))
    ])
    assert len(get_top_chunks("belge", fake_client, k=3)) == 3


def test_answer_query_pipeline(tmp_db, fake_client):
    from rag.answer import answer_query
    res = answer_query("herhangi bir soru", fake_client)
    assert {"answer", "sources"} <= res.keys()


def test_streamlit_ui():
    """Plan option B: a Streamlit UI — one question box, three tabs."""
    src = _src("app.py")
    # Parsed rather than imported: importing it would boot Foundry Local, and a
    # model download is not what a unit test should be waiting on.
    ast.parse(src)
    assert "import streamlit" in src
    assert "st.chat_input" in src
    for tab in ("Sohbet", "Belgeler", "Testler"):
        assert tab in src
    # The strategy selector is gone on purpose: the agent chooses a tool, and
    # asking the user to choose one instead is what turned the old interface
    # into a control panel for the backend.
    assert "st.radio" not in src


def test_source_citations():
    assert "[Kaynak:" in _src("rag/answer.py")               # citations embedded in the context
    assert "def render_sources" in _src("ui/components.py")   # UI renders a source panel
    assert "render_sources" in _src("ui/chat.py")             # ...and every answer uses it


# --- Phase 3: testing & documentation ---
def test_question_set_categories():
    cases = json.loads(_src("eval/questions.json"))["cases"]
    cats = {c["category"] for c in cases}
    assert {"answerable", "unanswerable"} <= cats
    assert sum(1 for c in cases if c["category"] == "answerable") >= 3
    assert sum(1 for c in cases if c["category"] == "unanswerable") >= 1


def test_edge_cases_covered():
    cases = json.loads(_src("eval/questions.json"))["cases"]
    edge = [c for c in cases if c["category"] == "edge"]
    assert any(not c["question"].strip() for c in edge)      # empty-query case present
    assert "question.strip()" in _src("eval/run_eval.py")    # eval guards empty input (no model call)
    assert "chat_input" in _src("app.py")                    # UI uses chat_input (never submits empty)


def test_eval_harness_reports():
    from eval.run_eval import evaluate, render_markdown, save_results  # noqa: F401
    fake_rows = [{
        "id": "x1", "category": "answerable", "question": "s?", "mode": "simple",
        "latency": 1.0, "answer": "cevap", "sources": [{"source_name": "S", "score": 0.9}],
        "refused": False, "guarded": False, "verification": None, "verdict": "✅", "note": "ok",
    }]
    md = render_markdown([{"mode": "simple", "rows": fake_rows}])
    assert "Değerlendirme Raporu" in md and "1.0s" in md


def test_latency_measured():
    src = _src("eval/run_eval.py")
    assert "perf_counter" in src and "latency" in src


def test_grounding_verification(fake_client):
    """Every answer is checked against the passages it was supposed to use.

    The shipped default is the lexical check (free, instant); the LLM verifier
    stays available and is asserted alongside it so both paths keep working.
    """
    from rag.verify import check_grounding, verify_with_model

    chunks = [{"source_name": "S", "text": "Kopya çeken öğrenciye kınama cezası verilir."}]

    grounded = check_grounding("Kopya çeken öğrenciye kınama cezası verilir.", chunks)
    assert grounded["verdict"] == "grounded"
    assert fake_client.calls == [], "the default check must not spend a model call"

    invented = check_grounding("Öğrencinin diploması iptal edilip tazminat ödetilir.", chunks)
    assert invented["verdict"] == "ungrounded"

    graded = verify_with_model(
        lambda system, user, max_tokens=None: '{"verdict": "grounded", "note": "ok"}',
        "q", "a", chunks,
    )
    assert graded["verdict"] == "grounded"


def test_readme_sections():
    readme = _src("README.md")
    assert "Test & Değerlendirme" in readme
    assert "Kurulum" in readme and "Mimari" in readme


def test_modules_documented():
    for path in (BASE / "rag").rglob("*.py"):
        if path.name == "__init__.py":
            continue
        tree = ast.parse(path.read_text(encoding="utf-8"))
        assert ast.get_docstring(tree), f"modül docstring'i eksik: {path.relative_to(BASE)}"


# --- Beyond the plan: the agentic layer ---
def test_agent_graph_is_a_langgraph_state_machine(fake_client):
    """The agent is a compiled LangGraph, and its nodes are the pipeline.

    Asserted structurally because the graph *is* the architecture: drop a node
    and an answer still comes out — just unverified, or unrepaired.
    """
    from langchain_core.language_models.fake_chat_models import FakeMessagesListChatModel
    from langgraph.graph.state import CompiledStateGraph

    from rag.graph import RegulationAgent

    empty = FakeMessagesListChatModel(responses=[])
    agent = RegulationAgent(fake_client, tool_llm=empty, answer_llm=empty, repair_llm=empty)

    assert isinstance(agent.graph, CompiledStateGraph)
    assert {"select", "tools", "answer", "repair", "verify"} <= set(agent.graph.get_graph().nodes)


def test_tool_calling_agent(tmp_db, fake_client):
    """Searching the documents and answering without them are separate tools.

    Which one the model calls is the agent's only decision, and it decides more
    than the wording: a `belge_ara` answer is cited and graded, a `genel_cevap`
    answer is neither, because there is no document claim in it to grade.
    """
    from langchain_core.language_models.fake_chat_models import (
        FakeMessagesListChatModel,
        GenericFakeChatModel,
    )
    from langchain_core.messages import AIMessage

    from rag import store
    from rag.graph import RegulationAgent
    from rag.graph.tools import build_tools

    assert {tool.name for tool in build_tools(fake_client)} == {
        "belge_ara", "madde_getir", "genel_cevap"
    }

    texts = ["Kopya çeken öğrenciye kınama cezası verilebilir."]
    embs = fake_client.embed(texts)
    store.add_document("d.pdf", "Kılavuz", "h1", chunks=[
        {"ordinal": 0, "section": None, "text": texts[0], "embedding": embs[0]}
    ])

    def _agent(call: dict, answer: str) -> RegulationAgent:
        return RegulationAgent(
            fake_client,
            tool_llm=FakeMessagesListChatModel(responses=[
                AIMessage(content="", tool_calls=[{**call, "id": "c1", "type": "tool_call"}])
            ]),
            answer_llm=GenericFakeChatModel(messages=iter([AIMessage(answer)] * 4)),
            repair_llm=GenericFakeChatModel(messages=iter([AIMessage(answer)] * 4)),
        )

    searched = _agent({"name": "belge_ara", "args": {"sorgu": "kopya"}},
                      "Kopya çeken öğrenciye kınama cezası verilebilir.").answer("kopya cezası?")
    assert searched["trace"]["tool_calls"][0]["name"] == "belge_ara"
    assert searched["sources"]

    chatted = _agent({"name": "genel_cevap", "args": {"konu": "selam"}},
                     "Merhaba!").answer("merhaba")
    assert chatted["trace"]["mode"] == "genel"
    assert chatted["sources"] == []


def test_chunks_carry_their_section():
    """Every chunk names the article it came from — see rag/chunking.py."""
    from rag.chunking import chunk_document

    text = (
        "MADDE 54-(1) Disiplin cezaları:\n"
        "a) Kınama: Kınama cezasını gerektiren eylemler şunlardır:\n"
        "1) Sınavlarda kopyaya teşebbüs etmek,\n"
        "b) Uzaklaştırma: Bu cezayı gerektiren eylemler şunlardır:\n"
        "1) Sınavlarda kopya çekmek,\n"
    )
    chunks = chunk_document(text)
    assert chunks and all(c.section for c in chunks)
    assert any("Kınama" in c.section for c in chunks)


def test_hybrid_retrieval(tmp_db, fake_client):
    """Retrieval fuses a dense ranking with a lexical (BM25) one."""
    from rag import store
    from rag.retrieve import get_index, get_top_chunks

    texts = [
        "Kopya çeken öğrenciye kınama cezası verilir.",
        "Burs başvurusu için not ortalaması gerekir.",
    ]
    embs = fake_client.embed(texts)
    store.add_document("d.pdf", "Kılavuz", "h1", chunks=[
        {"ordinal": i, "section": None, "text": t, "embedding": e}
        for i, (t, e) in enumerate(zip(texts, embs))
    ])

    assert get_index().bm25("kopya cezası").any(), "lexical scorer must contribute"
    top = get_top_chunks("kopya cezası nedir", fake_client, k=1)
    assert "kopya" in top[0]["text"].lower()
    assert {"score", "lexical", "fused"} <= top[0].keys()


def test_decoding_avoids_greedy_collapse():
    """Sampling must stay clear of greedy, and every call path must share it.

    At temperature 0.1 the 1.7B model collapsed into a loop — one 5-gram
    repeated 34 times, built entirely from context words, so the grounding check
    passed it. `frequency_penalty` stops the loop by returning nothing at all on
    this runtime, so it must stay off. Both are easy to "tidy" back later.
    """
    from rag import config
    from rag.foundry_client import _decoding

    assert config.TEMPERATURE >= 0.35, "greedy decoding degenerates into repetition"
    assert config.FREQUENCY_PENALTY == 0.0, "this runtime returns an empty answer for it"

    params = _decoding(None)
    assert params["temperature"] == config.TEMPERATURE
    assert params["top_p"] == config.TOP_P
    # Sending the field at all — even as 0.0 — corrupts decoding on this build:
    # the same prompt that answers correctly comes back as "e33333333…".
    assert "frequency_penalty" not in params

    # chat / chat_stream / chat_with_tools must all route through _decoding, so a
    # guard added to one path cannot be missing from another.
    src = _src("rag/foundry_client.py")
    assert src.count("_decoding(") >= 4  # definition + three call sites

    # The graph reaches the same runtime through LangChain, so both rules have
    # to hold on that path too — a guard protecting only the legacy client is
    # no guard at all.
    from rag.graph.llm import make_chat_model

    model = make_chat_model(SimpleNamespace(chat_model=SimpleNamespace(id="m"),
                                            base_url="http://127.0.0.1:0/v1"))
    assert model.temperature == config.TEMPERATURE
    assert model.top_p == config.TOP_P
    assert "frequency_penalty" not in (model.model_kwargs or {})


def test_context_budget_is_enforced():
    """Prompt length is capped, because prefill dominates latency on CPU."""
    from rag.answer import build_context

    chunks = [
        {"source_name": "K", "section": None, "text": "x" * 900, "score": 0.9}
        for _ in range(10)
    ]
    assert len(build_context(chunks, budget=1800)) <= 2000


# --- Meta: the matrix must stay in sync with the tests ---
def test_every_requirement_maps_to_a_real_check():
    reqs = json.loads(_src("eval/plan_requirements.json"))["requirements"]
    g = globals()
    for r in reqs:
        check = r.get("check")
        if check:
            assert check in g and callable(g[check]), f"{r['id']} -> eksik kontrol: {check}"


def test_the_answer_budget_stays_small_enough_to_cut_a_loop():
    """The most effective setting in the config, and the easiest to "tidy" back.

    A repetition loop needs room. Measured over the same eight questions on
    qwen3-1.7b: 400 tokens gave 3/8 correct with 4 collapses; 220 tokens with a
    three-sentence rule gave 6/8 with 1. Raising this budget undoes that.
    """
    from rag import config
    from rag.answer import SYSTEM_PROMPT

    assert config.MAX_OUTPUT_TOKENS <= 260, "a longer budget is a longer loop"
    assert "3 cümle" in SYSTEM_PROMPT, "the sentence cap is half of the fix"
