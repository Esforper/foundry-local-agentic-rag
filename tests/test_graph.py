"""The LangGraph agent: which tool ran, and what the graph does when it doesn't.

Every test here injects scripted models in place of the real ones. That is not
only for speed — it is the only way to assert on the branches that exist
*because* a small model misbehaves (no tool call, a call written as prose, a
collapsed answer). Those cases cannot be provoked on demand from a real model.
"""
from __future__ import annotations

from langchain_core.language_models.fake_chat_models import (
    FakeMessagesListChatModel,
    GenericFakeChatModel,
)
from langchain_core.messages import AIMessage

from rag import store
from rag.graph import RegulationAgent
from rag.graph.llm import ThinkFilter
from rag.graph.state import merge_chunks

CEZA = "Kopya çeken öğrenciye kınama cezası verilir ve sınav notu sıfır sayılır."


def _ingest(client, texts, source_name="Disiplin Yönetmeliği", section=None, file_hash="h1"):
    from rag import retrieve

    embeddings = client.embed(texts)
    store.add_document(
        filename="d.pdf", source_name=source_name, file_hash=file_hash,
        chunks=[
            {"ordinal": i, "section": section, "text": text, "embedding": embedding}
            for i, (text, embedding) in enumerate(zip(texts, embeddings))
        ],
    )
    retrieve.reset_cache()


def _call(name: str, **args) -> AIMessage:
    """An assistant turn that emits one tool call, the way the real model would."""
    return AIMessage(content="", tool_calls=[
        {"name": name, "args": args, "id": "call_1", "type": "tool_call"}
    ])


def _agent(client, *, tool_turns, answer="Kınama cezası verilir.", repair=None):
    return RegulationAgent(
        client,
        tool_llm=FakeMessagesListChatModel(responses=list(tool_turns)),
        answer_llm=GenericFakeChatModel(messages=iter([AIMessage(answer)] * 8)),
        repair_llm=GenericFakeChatModel(messages=iter([AIMessage(repair or answer)] * 8)),
    )


# --- The happy path: search tool -> grounded, cited, verified ---------------
def test_search_tool_produces_a_cited_answer(tmp_db, fake_client):
    _ingest(fake_client, [CEZA])
    agent = _agent(fake_client, tool_turns=[_call("belge_ara", sorgu="kopya cezası")],
                   answer=CEZA)

    result = agent.answer("kopya cezası nedir?")

    assert result["trace"]["tool_calls"][0]["name"] == "belge_ara"
    assert result["trace"]["mode"] == "belge"
    assert result["sources"], "a document answer must carry its sources"
    assert result["trace"]["verification"]["verdict"] == "grounded"


def test_article_lookup_is_trusted_without_a_similarity_score(tmp_db, fake_client):
    """`madde_getir` fetches by name, so there is no score — and none is needed."""
    _ingest(fake_client, [CEZA], section="MADDE 54 › a) Kınama")
    agent = _agent(fake_client, tool_turns=[_call("madde_getir", madde="MADDE 54")],
                   answer=CEZA)

    result = agent.answer("Madde 54 ne diyor?")

    assert result["sources"] and result["sources"][0]["score"] is None
    assert result["answer"] == CEZA, "an unscored lookup must not trip the relevance gate"


# --- The general-answer tool: the other half of the requested split --------
def test_general_tool_answers_without_documents(tmp_db, fake_client):
    _ingest(fake_client, [CEZA])
    agent = _agent(fake_client, tool_turns=[_call("genel_cevap", konu="selamlaşma")],
                   answer="Merhaba! Okul yönetmelikleriyle ilgili sorularınızı yanıtlayabilirim.")

    result = agent.answer("merhaba")

    assert result["trace"]["mode"] == "genel"
    assert result["sources"] == [], "a conversational answer cites nothing"
    assert result["trace"]["verification"]["verdict"] == "skipped", (
        "there is no document claim to grade"
    )


def test_a_documents_question_waved_through_as_chat_is_searched_anyway(tmp_db, fake_client):
    """Observed on qwen3-1.7b: "burs hangi durumlarda kesilir" came back as
    `genel_cevap`, and the answer was invented out of the file names.

    The correction is not a keyword list — it is the relevance gate. Retrieval
    runs anyway, and if the corpus answers the question, it is a documents
    question no matter which tool the model picked.
    """
    _ingest(fake_client, [CEZA])
    agent = _agent(fake_client, tool_turns=[_call("genel_cevap", konu="kopya cezası")],
                   answer=CEZA)

    result = agent.answer("Kopya çeken öğrenciye kınama cezası verilir mi?")

    names = [call["name"] for call in result["trace"]["tool_calls"]]
    assert names == ["genel_cevap", "belge_ara"]
    assert result["trace"]["mode"] == "belge"
    assert result["sources"], "the rescued answer must carry the passages it used"
    assert result["trace"]["tool_calls"][1]["note"]


# --- What the graph does when the model misbehaves -------------------------
def test_a_missing_tool_call_falls_back_to_search(tmp_db, fake_client):
    """The agent degrading to plain RAG is the whole point of the fallback."""
    _ingest(fake_client, [CEZA])
    agent = _agent(fake_client, tool_turns=[AIMessage("Bence kınama verilir.")], answer=CEZA)

    result = agent.answer("kopya cezası nedir?")

    assert result["trace"]["fallback"] is True
    assert result["trace"]["tool_calls"][0]["name"] == "belge_ara"
    assert result["sources"], "the fallback must still produce cited evidence"


def test_a_greeting_the_model_did_not_route_is_answered_not_refused(tmp_db, fake_client):
    """The graph guessed a search, found nothing, and must not answer a hello
    with "belgelerde yeterli bilgi bulunmuyor" — which is what it used to do."""
    _ingest(fake_client, [CEZA])
    agent = _agent(fake_client, tool_turns=[AIMessage("")], answer="Merhaba! Nasıl yardımcı olabilirim?")

    result = agent.answer("Merhaba, sen nesin?")

    assert result["trace"]["mode"] == "genel"
    assert "yeterli bilgi bulunmuyor" not in result["answer"].lower()
    assert result["sources"] == []


def test_a_tool_call_written_as_prose_is_recovered(tmp_db, fake_client):
    """qwen3-1.7b prints the call it meant to emit; the raw JSON must not be the answer."""
    printed = 'Aracı çağırıyorum: {"name": "belge_ara", "arguments": {"sorgu": "kopya"}}'
    _ingest(fake_client, [CEZA])
    agent = _agent(fake_client, tool_turns=[AIMessage(printed)], answer=CEZA)

    result = agent.answer("kopya cezası nedir?")

    assert result["trace"]["tool_calls"][0]["args"] == {"sorgu": "kopya"}
    assert result["trace"]["fallback"] is False, "this was the model's own call, recovered"


def test_unknown_tool_name_is_reported_not_raised(tmp_db, fake_client):
    _ingest(fake_client, [CEZA])
    agent = _agent(fake_client, tool_turns=[_call("olmayan_arac", x=1)], answer=CEZA)

    result = agent.answer("kopya cezası nedir?")

    assert "Bilinmeyen araç" in result["trace"]["tool_calls"][0]["preview"]


def test_a_collapsed_conversational_answer_is_replaced(tmp_db, fake_client):
    """The one path with no passages, so neither repair nor grounding covers it.

    Observed on "Neler yapabilirsin?": the model wrote the same block four times
    and it reached the user with no flag, because a conversational answer is
    never graded.
    """
    block = ("Bu soruya cevap vermek için, **Soruşturmanın Temel Kavramları** ve "
             "**Soruşturmanın Yapılış Şekli** gibi konulara dair bilgileri kullanarak "
             "cevap verilebilir.")
    _ingest(fake_client, [CEZA])
    agent = _agent(fake_client, tool_turns=[_call("genel_cevap", konu="kapsam")],
                   answer=f"{block}\n\n### Cevap:\n\n{block}\n\n### Cevap:\n\n{block}")

    result = agent.answer("Neler yapabilirsin?")

    assert result["trace"]["mode"] == "genel"
    assert block not in result["answer"]


def test_a_collapsed_answer_is_regenerated_once(tmp_db, fake_client):
    """A looped answer is built from context words, so grounding alone passes it."""
    _ingest(fake_client, [CEZA])
    agent = _agent(
        fake_client,
        tool_turns=[_call("belge_ara", sorgu="kopya")],
        answer="Kopya çeken öğrencinin sınav notu, " * 8,
        repair=CEZA,
    )

    result = agent.answer("kopya cezası nedir?")

    assert result["trace"]["repaired"] is True
    assert result["answer"] == CEZA


def test_a_repair_that_refuses_is_rejected(tmp_db, fake_client):
    """The retry sees one passage, so its "no information" is not evidence of none.

    Neither text is shown: not the refusal, which would be a confident false
    negative, and not the loop the first attempt produced. The sources stay, so
    the reader still gets the article.
    """
    _ingest(fake_client, [CEZA])
    looped = "Kopya çeken öğrencinin sınav notu, " * 8
    agent = _agent(fake_client, tool_turns=[_call("belge_ara", sorgu="kopya")],
                   answer=looped, repair="Bu konuda elimdeki belgelerde yeterli bilgi bulunmuyor.")

    result = agent.answer("kopya cezası nedir?")

    assert result["trace"]["repaired"] is False
    assert result["trace"]["collapsed"] is True
    assert "yeterli bilgi bulunmuyor" not in result["answer"]
    assert "sınav notu, Kopya" not in result["answer"]
    assert result["sources"], "the article the answer failed to summarise still stands"


# --- The gates ------------------------------------------------------------
def test_out_of_domain_question_is_refused_without_writing_an_answer(tmp_db, fake_client):
    _ingest(fake_client, [CEZA])
    agent = _agent(fake_client, tool_turns=[_call("belge_ara", sorgu="yemekhane menüsü")],
                   answer="Bugün pilav var.")

    result = agent.answer("Yemekhanede bugün ne var?")

    assert "yeterli bilgi bulunmuyor" in result["answer"].lower()
    assert result["sources"] == []


def test_an_empty_corpus_says_so(tmp_db, fake_client):
    agent = _agent(fake_client, tool_turns=[_call("belge_ara", sorgu="kopya")])

    result = agent.answer("kopya cezası nedir?")

    assert "belge" in result["answer"].lower()
    assert result["trace"]["rounds"] >= 1


def test_an_empty_question_never_reaches_the_model(tmp_db, fake_client):
    agent = _agent(fake_client, tool_turns=[_call("belge_ara", sorgu="x")])

    result = agent.answer("   ")

    assert result["trace"]["tool_calls"] == []
    assert result["trace"]["rounds"] == 0


# --- Streaming: what the interface actually consumes -----------------------
def test_stream_emits_nodes_tools_deltas_then_one_final(tmp_db, fake_client):
    _ingest(fake_client, [CEZA])
    agent = _agent(fake_client, tool_turns=[_call("belge_ara", sorgu="kopya")], answer=CEZA)

    events = list(agent.stream("kopya cezası nedir?"))
    kinds = [event["type"] for event in events]

    assert kinds[-1] == "final" and kinds.count("final") == 1
    assert "tool" in kinds and "delta" in kinds
    assert {"select", "tools", "answer", "verify"} <= {
        event["name"] for event in events if event["type"] == "node"
    }
    # A node announces itself before it works: on CPU the answer node is tens of
    # seconds long, and a stepper lit on completion would stay dark throughout.
    assert events[0] == {"type": "node", "name": "select", "phase": "start"}


def test_streamed_text_matches_the_final_answer(tmp_db, fake_client):
    _ingest(fake_client, [CEZA])
    agent = _agent(fake_client, tool_turns=[_call("belge_ara", sorgu="kopya")], answer=CEZA)

    events = list(agent.stream("kopya cezası nedir?"))
    streamed = "".join(e["text"] for e in events if e["type"] == "delta")

    # Whitespace is normalised away on both sides: the fake model streams one
    # word per chunk and drops the spaces between them, which a real server
    # does not. What matters is that the text the user watched arrive is the
    # text that ends up in the history.
    assert "".join(streamed.split()) == "".join(events[-1]["answer"].split())


# --- Small pieces with their own failure modes -----------------------------
def test_evidence_accumulates_across_rounds_keeping_the_better_score():
    merged = merge_chunks(
        [{"id": 1, "score": 0.5}, {"id": 2, "score": 0.9}],
        [{"id": 1, "score": 0.8}, {"id": 3, "score": 0.4}],
    )
    assert {c["id"] for c in merged} == {1, 2, 3}
    assert next(c for c in merged if c["id"] == 1)["score"] == 0.8


def test_a_streamed_delta_keeps_its_whitespace():
    """Trimming each delta deletes every space between words.

    It shipped once, and the answer read "Sınavdakopyaçekenöğrenci" — one word,
    because the same helper that tidies a finished message was used on tokens.
    """
    from langchain_core.messages import AIMessageChunk

    from rag.graph.llm import chunk_text, text_of

    assert chunk_text(AIMessageChunk(content=" ceza")) == " ceza"
    assert text_of(AIMessageChunk(content="  ceza  ")) == "ceza"


def test_think_filter_hides_the_reasoning_block_from_the_stream():
    f = ThinkFilter()
    shown = "".join(f.feed(part) for part in ["<think>", "iç ", "ses", "</think>", "Cevap."])
    assert shown == "Cevap."


def test_think_filter_releases_text_when_there_is_no_block():
    f = ThinkFilter()
    shown = "".join(f.feed(part) for part in ["Kopya çeken öğrenciye ", "kınama cezası verilir."])
    assert shown.startswith("Kopya çeken")
    assert (shown + f.flush()).strip().endswith("verilir.")


# --- A collapse the reader should not have to sit through ------------------
def test_a_looping_answer_stops_being_painted(tmp_db, fake_client):
    """Observed live: a 234-second question whose answer repeated one sentence.

    The graph already reruns a collapsed generation, but that check only fires
    once the generation *finishes* — another minute of the same sentence filling
    the screen. The stream now notices while it is still arriving.
    """
    looped = ("Bu durum, eğitim-öğretim ve sınav yönetmeliklerine göre aşağıdaki "
              "kurallara dayanarak ne olur? Cevap: ") * 12
    _ingest(fake_client, [CEZA])
    agent = _agent(fake_client, tool_turns=[_call("belge_ara", sorgu="kopya")],
                   answer=looped, repair=CEZA)

    events = list(agent.stream("kopya cezası nedir?"))

    assert any(event["type"] == "collapsing" for event in events)
    painted = "".join(e["text"] for e in events if e["type"] == "delta")
    assert len(painted.split()) < len(looped.split()) / 2, "painting continued past the loop"


def test_the_repair_attempt_is_never_painted(tmp_db, fake_client):
    """It is a second try at a generation that failed; showing it live means
    watching the same collapse twice."""
    looped = "Kopya çeken öğrencinin sınav notu, " * 10
    _ingest(fake_client, [CEZA])
    agent = _agent(fake_client, tool_turns=[_call("belge_ara", sorgu="kopya")],
                   answer=looped, repair=CEZA)

    events = list(agent.stream("kopya cezası nedir?"))

    assert {e.get("node") for e in events if e["type"] == "delta"} <= {"answer"}
    assert events[-1]["answer"] == CEZA, "the repaired text still arrives, with the result"


def test_a_recovered_call_is_reported_as_such(tmp_db, fake_client):
    """Probed against the live runtime, qwen3-1.7b emitted a structured call in
    1 of 12 attempts — the rest arrived as text. That is worth saying out loud
    rather than hiding behind a working answer."""
    printed = '<tool_call> {"name": "belge_ara", "arguments": {"sorgu": "kopya"}} </tool_call>'
    _ingest(fake_client, [CEZA])
    agent = _agent(fake_client, tool_turns=[AIMessage(printed)], answer=CEZA)

    result = agent.answer("kopya cezası nedir?")

    assert result["trace"]["recovered"] is True
    assert result["trace"]["fallback"] is False


def test_a_search_query_that_dropped_the_question_is_widened(tmp_db, fake_client):
    """Measured live: "Sınavda kopya çeken öğrenciye hangi ceza verilir?" was
    searched as "hangi ceza verilir?", which finds the article on repeat
    offences rather than the one that lists the penalty."""
    _ingest(fake_client, [CEZA])
    agent = _agent(fake_client, tool_turns=[_call("belge_ara", sorgu="hangi ceza verilir?")],
                   answer=CEZA)

    result = agent.answer("Sınavda kopya çeken öğrenciye hangi ceza verilir?")

    call = result["trace"]["tool_calls"][0]
    # Replaced, not appended: repeating the shared words double-weights them and
    # measurably pushed the penalty article out of the top three.
    assert call["args"]["sorgu"] == "Sınavda kopya çeken öğrenciye hangi ceza verilir?"
    assert call["note"]


def test_a_focused_query_is_left_alone(tmp_db, fake_client):
    """The model writing a better query than the question is the point of the
    tool; widening that would undo it."""
    _ingest(fake_client, [CEZA])
    agent = _agent(fake_client, tool_turns=[_call("belge_ara", sorgu="kopya çeken öğrenci sınav")],
                   answer=CEZA)

    result = agent.answer("Sınavda kopya çeken öğrenciye hangi ceza verilir?")

    call = result["trace"]["tool_calls"][0]
    assert call["args"]["sorgu"] == "kopya çeken öğrenci sınav"
    assert not call.get("note")


def test_a_query_with_new_words_is_combined_not_replaced(tmp_db, fake_client):
    """A query that contributes terms the question never used is worth keeping;
    only a truncation is thrown away for the question."""
    _ingest(fake_client, [CEZA])
    agent = _agent(fake_client,
                   tool_turns=[_call("belge_ara", sorgu="uzaklaştırma yaptırım")], answer=CEZA)

    result = agent.answer("Sınavda kopya çeken öğrenciye hangi ceza verilir?")

    sorgu = result["trace"]["tool_calls"][0]["args"]["sorgu"]
    assert sorgu.startswith("uzaklaştırma yaptırım")
    assert "kopya" in sorgu


# --- The prompt quoted back as an answer -----------------------------------
def test_the_prompt_scaffolding_is_stripped_from_the_answer():
    """Measured in the app: a correct answer arrived wearing the context block.

    Only the last line is the model's own; the first two are its prompt.
    """
    from rag.graph.agent import strip_scaffolding

    echoed = (
        "**KAYNAK METİNLER:** [Kaynak: Öğrenci Disiplin Soruşturması Kılavuzu.pdf]\n"
        "[Kaynak: Kılavuz · 2. SORUŞTURMA AÇILMASI]\n"
        "**Soru:** Disiplin soruşturması en geç kaç gün içinde sonuçlandırılır?\n"
        "**CEVAP:** Disiplin soruşturması en geç 30 gün içinde sonuçlandırılır."
    )

    assert strip_scaffolding(echoed) == (
        "Disiplin soruşturması en geç 30 gün içinde sonuçlandırılır."
    )


def test_an_answer_without_scaffolding_is_untouched():
    from rag.graph.agent import strip_scaffolding

    plain = "Öğrenciye savunma için en az yedi gün süre verilir.\n\nNot: Bu bilgilendirme amaçlıdır."
    assert strip_scaffolding(plain) == plain


def test_an_answer_that_is_all_scaffolding_is_kept_rather_than_emptied():
    """A blank bubble is worse than a mangled one the reader can judge."""
    from rag.graph.agent import strip_scaffolding

    only = "**KAYNAK METİNLER:**\n[Kaynak: X]"
    assert strip_scaffolding(only) == only


def test_the_scaffolding_is_stripped_in_its_turkish_inflected_forms():
    """Second run, same model, different suffix: "Soruyu:" and "Cevabı:".

    Matching the bare stems would have caught neither.
    """
    from rag.graph.agent import strip_scaffolding

    echoed = (
        "**Soruyu:**\n"
        '"Sınavda kopya çeken öğrenciye hangi ceza verilir?"\n'
        "**Cevabı:**\n"
        "Öğrenciye, aldığı disiplin cezasının yanı sıra sıfır notu verilir."
    )

    cleaned = strip_scaffolding(echoed)

    assert "Soruyu:" not in cleaned
    assert cleaned.endswith("sıfır notu verilir.")


def test_the_question_requoted_under_the_label_goes_with_it():
    from rag.graph.agent import strip_scaffolding

    question = "Sınavda kopya çeken öğrenciye hangi ceza verilir?"
    echoed = f'**Soru:**\n"{question}"\n**Cevap:** Sıfır notu verilir.'

    assert strip_scaffolding(echoed, question) == "Sıfır notu verilir."


def test_a_throat_clearing_opener_is_dropped():
    """Measured: "Bu soruyu cevaplayalım:" on its own line, then the answer.

    In a chat bubble that line pushes the answer below the fold for nothing.
    """
    from rag.graph.agent import strip_scaffolding

    echoed = "Bu soruyu cevaplayalım:\n\n**Cevap:** Disiplin soruşturması en geç otuz gün içinde sonuçlandırılır."

    assert strip_scaffolding(echoed) == (
        "Disiplin soruşturması en geç otuz gün içinde sonuçlandırılır."
    )


def test_a_sentence_that_merely_starts_with_bu_soru_is_kept():
    """The opener rule ends at a colon; a real sentence must survive it."""
    from rag.graph.agent import strip_scaffolding

    real = "Bu soruya yönetmelikte doğrudan bir karşılık bulunmuyor."
    assert strip_scaffolding(real) == real


# --- Refusing over evidence that is right there ----------------------------

def test_a_refusal_written_over_a_matching_article_is_replaced_by_the_article(
        tmp_db, fake_client):
    """The prompt offers "belgelerde yeterli bilgi bulunmuyor" for when the
    passages do not answer, and the model reaches for it when they do.

    Observed on "Bursu kesilen öğrenci tekrar burslu olabilir mi?": the article
    came back at 0.68 and the focused context was the one sentence that answers
    it. A refusal there is not honesty, it is a failure to read one sentence.
    """
    _ingest(fake_client, [CEZA])
    agent = _agent(fake_client, tool_turns=[_call("belge_ara", sorgu="kopya cezası")],
                   answer="Bu konuda elimdeki belgelerde yeterli bilgi bulunmuyor.")

    result = agent.answer("kopya cezası nedir?")

    assert result["trace"]["quoted"], "the regulation should be quoted instead"
    assert CEZA.split(".")[0] in result["answer"]


def test_a_refusal_with_no_passages_behind_it_still_stands(tmp_db, fake_client):
    """Only a refusal contradicted by evidence is overruled."""
    _ingest(fake_client, [CEZA])
    agent = _agent(fake_client, tool_turns=[_call("belge_ara", sorgu="zeplin bakımı")],
                   answer="Bu konuda elimdeki belgelerde yeterli bilgi bulunmuyor.")

    result = agent.answer("Zeplin bakımı nasıl yapılır?")

    assert not result["trace"]["quoted"]
    assert result["answer"] == "Bu konuda elimdeki belgelerde yeterli bilgi bulunmuyor."


def test_a_refusal_over_an_unmatched_passage_is_left_alone(tmp_db, fake_client):
    """Above the relevance gate is not the same as answering the question.

    "Merhaba" retrieved a form whose score cleared the gate; the focus step
    matched none of it and handed back the retriever's best guess, and quoting
    that put the form's signature line on screen as the answer. A refusal is the
    honest answer there.
    """
    _ingest(fake_client, ["Bulundurulacak şahidin adı ve soyadı, görevi ve imzası yazılır."])
    agent = _agent(fake_client, tool_turns=[_call("belge_ara", sorgu="merhaba")],
                   answer="Bu konuda elimdeki belgelerde yeterli bilgi bulunmuyor.")

    result = agent.answer("Merhaba")

    assert not result["trace"]["quoted"], "an unmatched passage must not be quoted"
    assert "şahidin" not in result["answer"].lower()


# --- Recognising a refusal however it is worded ----------------------------

def test_a_reworded_refusal_is_still_a_refusal():
    """All three were produced over passages that answered the question.

    Matching the prompt's exact sentence caught none of them: two ran past a
    character bound because of the disclaimer, and the third was reworded.
    """
    from rag.graph.agent import _refuses

    assert _refuses("Bu konuda elimdeki belgelerde yeterli bilgi bulunmuyor. "
                    "**Not:** Bu bilgilendirme amaçlıdır, resmî bir görüş değildir.")
    assert _refuses("Bu soruya dayandığı belgeye göre cevap verilir. Bu konuda "
                    "elimdeki belgelerde yeterli bilgi bulunmuyor. **Not:** Bu "
                    "bilgilendirme amaçlıdır, resmî bir görüş değildir.")
    assert _refuses("Bu soruya dayandığımız belgelerde yeterli bilgi bulunmuyor.")


def test_an_answer_is_not_read_as_a_refusal():
    from rag.graph.agent import _refuses

    assert not _refuses("Öğrenciye savunma için en az **7 gün** süre verilir.")
    assert not _refuses("Disiplin cezasına **15 gün içinde** itiraz edilebilir. "
                        "**Not:** Bu bilgilendirme amaçlıdır, resmî bir görüş değildir.")
    assert not _refuses("Belgelerde bu konuya dair bilgi var: öğrenciye yedi gün süre "
                        "verilir ve bu süre yazılı bildirilir. Ayrıca tebliğ günü "
                        "hesaba katılmaz.")


def test_an_answer_that_quotes_its_own_instructions_is_replaced():
    """"Sen nesin?" was answered with the prompt's rule against repeating the prompt."""
    from rag.graph.agent import GENERAL_FALLBACK, GENERAL_SYSTEM_PROMPT, _echoes

    assert _echoes("Bu soruya cevap verilebilir. Ama sen bu soruyu ya da bu kuralları "
                   "TEKRARLAMA.", GENERAL_SYSTEM_PROMPT)
    assert not _echoes(GENERAL_FALLBACK, GENERAL_SYSTEM_PROMPT)
    assert not _echoes("Merhaba! Ders ve sınav kuralları konusunda yardımcı olabilirim.",
                       GENERAL_SYSTEM_PROMPT)


def test_an_answer_with_no_number_to_a_number_question_is_replaced(tmp_db, fake_client):
    """Measured: asked "kaç gün içinde itiraz edilebilir?" over a passage saying
    "on beş gün içinde", the model answered that the period "üniversite yönetimi
    tarafından belirlenir" — fluent, and graded grounded, because every word of
    it is in the passage. What is not in it is a number.
    """
    _ingest(fake_client, ["Disiplin cezalarına karşı on beş gün içinde üniversite "
                          "yönetim kuruluna itiraz edilebilir."])
    agent = _agent(fake_client, tool_turns=[_call("belge_ara", sorgu="itiraz süresi")],
                   answer="İtiraz süresi üniversite yönetimi tarafından belirlenir.")

    result = agent.answer("Disiplin cezasına kaç gün içinde itiraz edilebilir?")

    assert result["trace"]["quoted"]
    assert "on beş gün" in result["answer"]


def test_a_number_question_answered_with_its_number_is_left_alone(tmp_db, fake_client):
    _ingest(fake_client, ["Disiplin cezalarına karşı on beş gün içinde üniversite "
                          "yönetim kuruluna itiraz edilebilir."])
    agent = _agent(fake_client, tool_turns=[_call("belge_ara", sorgu="itiraz süresi")],
                   answer="Disiplin cezasına on beş gün içinde itiraz edilebilir.")

    result = agent.answer("Disiplin cezasına kaç gün içinde itiraz edilebilir?")

    assert not result["trace"]["quoted"]


def test_a_reply_with_the_question_buried_in_it_is_replaced(tmp_db, fake_client):
    """Measured — "Sen nesin, neler yapabilirsin?" came back three times its own
    length with itself sitting inside it. Restating the question is not answering
    it, whatever is wrapped around the restatement.
    """
    from rag.graph.agent import GENERAL_FALLBACK

    _ingest(fake_client, [CEZA])
    agent = _agent(fake_client, tool_turns=[_call("genel_cevap", konu="tanıtım")],
                   answer="Bu soruya cevap vermek için, sen nesin, neler yapabilirsin? "
                          "YÖNETMELİKLERDEN KAYNAKLI ANLATIMLAR YAPABILIR SİN?")

    result = agent.answer("Sen nesin, neler yapabilirsin?")

    assert result["answer"] == GENERAL_FALLBACK


def test_a_real_conversational_answer_survives(tmp_db, fake_client):
    _ingest(fake_client, [CEZA])
    agent = _agent(fake_client, tool_turns=[_call("genel_cevap", konu="tanıtım")],
                   answer="Yüklü yönetmeliklerden ders, sınav ve burs kurallarını "
                          "kaynağıyla anlatabilirim.")

    result = agent.answer("Sen nesin, neler yapabilirsin?")

    assert result["answer"].startswith("Yüklü yönetmeliklerden")
