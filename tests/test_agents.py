"""Unit tests for the agent layer (rag.agents): router, planner, tools, verifier."""
from rag import store
from rag.agents.base import extract_json_array, extract_json_object
from rag.agents.orchestrator import Orchestrator
from rag.agents.planner import PlannerAgent
from rag.agents.react import ReactAgent
from rag.agents.router import RouterAgent
from rag.agents.verifier import VerifierAgent, check_grounding
from rag.config import MAX_SUBQUESTIONS


def _ingest(client, texts, source_name="Disiplin Kılavuzu", file_hash="h1", section=None):
    embs = client.embed(texts)
    store.add_document(
        filename="d.pdf", source_name=source_name, file_hash=file_hash,
        chunks=[
            {"ordinal": i, "section": section, "text": t, "embedding": e}
            for i, (t, e) in enumerate(zip(texts, embs))
        ],
    )


# --- JSON extraction helpers (small models are not strict about format) ---
def test_extract_json_array_clean():
    assert extract_json_array('["a", "b"]') == ["a", "b"]


def test_extract_json_array_embedded_in_prose():
    assert extract_json_array('İşte alt-sorular: ["a", "b"] bitti.') == ["a", "b"]


def test_extract_json_array_falls_back_to_bullets():
    assert extract_json_array("1. birinci soru\n2. ikinci soru") == ["birinci soru", "ikinci soru"]


def test_extract_json_array_empty():
    assert extract_json_array("") == []
    assert extract_json_array("düz metin, liste yok") == []


def test_extract_json_object():
    assert extract_json_object('{"verdict": "grounded"}') == {"verdict": "grounded"}
    assert extract_json_object("json yok") == {}


# --- Planner ---
def test_planner_falls_back_to_original_question(make_client):
    client = make_client(chat_fn=lambda s, u: "biçimsiz, listesiz cevap")
    assert PlannerAgent(client).plan("Kopya cezası nedir?") == ["Kopya cezası nedir?"]


def test_planner_parses_and_caps_subquestions(make_client):
    many = '["a", "b", "c", "d", "e", "f", "g"]'
    client = make_client(chat_fn=lambda s, u: many)
    subs = PlannerAgent(client).plan("karmaşık soru")
    assert len(subs) == MAX_SUBQUESTIONS


# --- Router: the decision layer, and it must not call the model ---
def test_router_refuses_empty_question(fake_client):
    route = RouterAgent(fake_client).route("   ")
    assert route.mode == "reddet"
    assert fake_client.calls == []


def test_router_refuses_out_of_domain(tmp_db, fake_client):
    _ingest(fake_client, ["Burs başvurusu için not ortalaması gereklidir."])
    route = RouterAgent(fake_client).route("İstanbul tren bileti fiyatı kaç lira?")
    assert route.mode == "reddet"
    assert fake_client.calls == []


def test_router_picks_simple_for_focused_question(tmp_db, fake_client):
    _ingest(fake_client, ["Kopya çeken öğrenciye kınama cezası verilebilir."])
    route = RouterAgent(fake_client).route("Kopya çeken öğrenciye kınama cezası verilir mi?")
    assert route.mode == "basit"
    assert route.chunks, "route must carry the retrieval it already paid for"
    assert fake_client.calls == []


def test_router_picks_deep_for_compound_question(tmp_db, fake_client):
    _ingest(fake_client, ["Kopya çeken öğrenciye kınama cezası verilebilir ve savunma hakkı vardır."])
    route = RouterAgent(fake_client).route(
        "Kopya çeken öğrenciye hangi kınama cezası verilir ve savunma hakkı nasıl kullanılır?"
    )
    assert route.mode == "derin"
    assert fake_client.calls == []


def test_router_keeps_focused_question_simple_despite_scattered_evidence(tmp_db, fake_client):
    """Evidence spread over several documents is not by itself a reason to decompose.

    The simple route already retrieves across the whole corpus, so a single
    focused question gets every relevant document in one pass. Routing it deep
    would buy nothing and cost an extra model call — which on CPU is ~25 seconds.
    """
    for i, name in enumerate(("Kılavuz", "Sınav Kuralları", "Yönetmelik")):
        _ingest(
            fake_client,
            [f"Sınavda kopya çeken öğrenciye ceza verilir. Belge {i}."],
            source_name=name, file_hash=f"h{i}",
        )

    # k is passed explicitly: the rule under test is about the routing decision,
    # not about the profile's default top-k, which is tuned for latency.
    route = RouterAgent(fake_client).route(
        "Sınavda kopya çeken öğrenciye hangi ceza verilir?", k=3
    )
    assert route.signals["belge_sayisi"] >= 3
    assert route.mode == "basit"


def test_router_picks_tool_route_for_article_reference(tmp_db, fake_client):
    _ingest(fake_client, ["Kopya çeken öğrenciye kınama cezası verilebilir."])
    route = RouterAgent(fake_client).route("Madde 54 kopya cezası hakkında ne diyor?")
    assert route.mode == "arac"
    assert route.article_ref == "MADDE 54"


# --- Verifier: lexical grounding by default ---
def test_grounding_flags_unsupported_answer():
    chunks = [{"text": "Kopya çeken öğrenciye kınama cezası verilir.", "source_name": "S"}]
    result = check_grounding(
        "Öğrenciye tazminat ödetilir ve diploması iptal edilerek sicili silinir.", chunks
    )
    assert result["verdict"] == "ungrounded"
    assert result["judged"] >= 1


def test_grounding_accepts_supported_answer():
    chunks = [{"text": "Kopya çeken öğrenciye kınama cezası verilir.", "source_name": "S"}]
    result = check_grounding("Kopya çeken öğrenciye kınama cezası verilir.", chunks)
    assert result["verdict"] == "grounded"


def test_grounding_ignores_boilerplate_footer():
    chunks = [{"text": "Kopya çeken öğrenciye kınama cezası verilir.", "source_name": "S"}]
    result = check_grounding(
        "Kopya çeken öğrenciye kınama cezası verilir.\n"
        "Not: Bu bilgilendirme amaçlıdır, resmî bir görüş değildir.",
        chunks,
    )
    assert result["judged"] == 1  # the footer is not graded as a factual claim


def test_grounding_catches_degenerate_repetition():
    """A looped answer is built from context words, so grounding alone passes it.

    Observed on qwen3-1.7b at temperature 0.1: the answer collapsed into
    "kopya çeken öğrencinin sınav notu" repeated a dozen times and the lexical
    check scored it 1/1 supported.
    """
    chunks = [{"text": "Kopya çeken öğrencinin sınav notu sıfır sayılır.", "source_name": "S"}]
    looped = "Kopya çeken öğrencinin sınav notu, " * 8
    result = check_grounding(looped, chunks)
    assert result["verdict"] == "ungrounded"
    assert "tekrar" in result["note"].lower()


def test_grounding_catches_character_level_collapse():
    """The other collapse shape: "e33333333333…".

    It has no judgeable sentence, so the lexical check reported "nothing to
    check" and the answer reached the user with a neutral badge.
    """
    chunks = [{"text": "Kopya çeken öğrenciye kınama cezası verilir.", "source_name": "S"}]
    result = check_grounding("e" + "3" * 200, chunks)
    assert result["verdict"] == "ungrounded"
    assert result["method"] == "degeneracy:karakter"


def test_grounding_catches_a_duplicated_block():
    """The third collapse shape: the same passage pasted under several headings.

    Observed answering "savunma hakkı **ve** süresi": the model wrote three
    numbered sections, each quoting the identical paragraph. Word-level
    repetition counting misses it (three copies is not a loop) and character
    diversity misreports it as gibberish, so it is detected as its own kind.
    """
    quote = ("> a) Hakkında disiplin soruşturması açılan öğrenciye isnat edilen suçun "
             "neden ibaret olduğu, savunmasını yapacağı tarihten en az yedi gün önce "
             "yazılı olarak bildirilir.")
    answer = f"### 1. Savunma hakkı\n\n{quote}\n\n### 2. Savunma süresi\n\n{quote}"
    chunks = [{"text": quote, "source_name": "S"}]

    result = check_grounding(answer, chunks)
    assert result["verdict"] == "ungrounded"
    assert result["method"] == "degeneracy:yineleme"
    assert "birden fazla kez" in result["note"]


def test_grounding_does_not_flag_a_normal_numbered_answer():
    """A list whose items differ is ordinary structure, not a collapse."""
    chunks = [{"text": "Kınama yazılı bildirilir. Uzaklaştırmada öğrenci derslere giremez.",
               "source_name": "S"}]
    answer = (
        "Cezalar şunlardır:\n\n"
        "1. Kınama verilir ve öğrenciye yazılı olarak bildirilir.\n\n"
        "2. Uzaklaştırma verilir ve öğrenci derslere giremez."
    )
    assert check_grounding(answer, chunks)["verdict"] != "ungrounded"


def test_grounding_does_not_flag_normal_repetition():
    chunks = [{"text": "Kopya çeken öğrenciye kınama cezası verilir. "
                       "Uzaklaştırma cezası da verilebilir.", "source_name": "S"}]
    answer = ("Kopya çeken öğrenciye kınama cezası verilir. "
              "Ayrıca uzaklaştırma cezası da verilebilir.")
    assert check_grounding(answer, chunks)["verdict"] != "ungrounded"


def test_verifier_default_makes_no_model_call(fake_client):
    chunks = [{"text": "Kopya çeken öğrenciye kınama cezası verilir.", "source_name": "S"}]
    VerifierAgent(fake_client).verify("q", "Kopya çeken öğrenciye kınama cezası verilir.", chunks)
    assert fake_client.calls == []


def test_verifier_with_model_normalizes_invalid_verdict(make_client):
    client = make_client(chat_fn=lambda s, u: '{"verdict": "belki", "note": "x"}')
    result = VerifierAgent(client).verify_with_model("q", "a", [{"source_name": "S", "text": "t"}])
    assert result["verdict"] == "unknown"


def test_verifier_with_model_accepts_valid_verdict(make_client):
    client = make_client(chat_fn=lambda s, u: '{"verdict": "grounded", "note": "tamam"}')
    result = VerifierAgent(client).verify_with_model("q", "a", [{"source_name": "S", "text": "t"}])
    assert result["verdict"] == "grounded"
    assert result["note"] == "tamam"


# --- ReAct agent ---
def test_react_agent_runs_tool_then_answers(tmp_db, make_client):
    """One tool round, then the answer — composed from what the tool retrieved."""
    client = make_client(
        chat_fn=lambda s, u: "Araçtan gelen bilgiye göre kınama cezası verilir.",
        tool_script=[[("belge_ara", {"sorgu": "kopya cezası"})], "artık araç çağırmıyorum"],
    )
    _ingest(client, ["Kopya çeken öğrenciye kınama cezası verilebilir."])

    result = ReactAgent(client).answer("kopya cezası nedir?")

    assert result["answer"] == "Araçtan gelen bilgiye göre kınama cezası verilir."
    assert [c["name"] for c in result["tool_calls"]] == ["belge_ara"]
    assert result["sources"], "chunks the tool retrieved become citations"
    assert result["rounds"] == 1


def test_react_agent_refuses_when_it_never_calls_a_tool(tmp_db, make_client):
    """No tool call, no evidence — so the model's own text is never used.

    Whatever it wrote came from parametric memory, which is the one thing a
    grounded assistant must not pass off as sourced.
    """
    client = make_client(tool_script=["Kendi bildiğimden cevap veriyorum."])

    result = ReactAgent(client).answer("soru")

    assert "yeterli bilgi bulunmuyor" in result["answer"].lower()
    assert result["tool_calls"] == []
    assert result["rounds"] == 0


def test_react_agent_recovers_a_tool_call_written_as_text(tmp_db, make_client):
    """qwen3-1.7b sometimes prints the call instead of emitting it structurally.

    Before this was handled, the raw JSON became the user-facing answer.
    """
    printed = '{"name": "belge_ara", "arguments": {"sorgu": "kopya cezası"}}'
    client = make_client(
        chat_fn=lambda s, u: "Kaynaklara göre kınama cezası verilir.",
        tool_script=[printed],
    )
    _ingest(client, ["Kopya çeken öğrenciye kınama cezası verilebilir."])

    result = ReactAgent(client).answer("kopya cezası nedir?")

    assert [c["name"] for c in result["tool_calls"]] == ["belge_ara"]
    assert result["answer"] == "Kaynaklara göre kınama cezası verilir."
    assert '{"name"' not in result["answer"], "raw JSON must never reach the user"


def test_react_agent_reports_unknown_tool_to_the_model(tmp_db, make_client):
    """An unknown tool is recorded as a failed call, and yields no evidence."""
    client = make_client(tool_script=[
        [("olmayan_arac", {})],
        "artık araç çağırmıyorum",
    ])
    result = ReactAgent(client).answer("soru")

    assert "Bilinmeyen araç" in result["tool_calls"][0]["result"]
    assert "yeterli bilgi bulunmuyor" in result["answer"].lower()


def test_react_agent_writes_the_answer_in_a_separate_turn(tmp_db, make_client):
    """When the tool budget runs out, the answer comes from the answer prompt.

    Asked to write prose while still holding the tool-selection instructions, the
    model replied with the instruction list itself. The final turn therefore uses
    `rag.answer`'s prompt — the same one the simple route and the grounding check
    are built around.
    """
    # Both rounds call a tool, so the loop exhausts its budget.
    client = make_client(
        chat_fn=lambda s, u: "Kaynaklara göre kınama cezası verilir.",
        tool_script=[
            [("belge_ara", {"sorgu": "kopya"})],
            [("madde_getir", {"madde": "MADDE 54"})],
        ],
    )
    _ingest(client, ["Kopya çeken öğrenciye kınama cezası verilebilir."],
            section="MADDE 54 › a) Kınama")

    result = ReactAgent(client, max_rounds=2).answer("kopya cezası nedir?")

    assert result["answer"] == "Kaynaklara göre kınama cezası verilir."
    assert result["rounds"] == 2
    assert len(client.calls) == 1, "one composing call after the loop"
    system_prompt, user_prompt = client.calls[0]
    assert "KAYNAK METİNLER" in system_prompt, "must compose under the answer prompt"
    assert "araç" not in system_prompt.lower(), "not under the tool-selection prompt"
    assert "[Kaynak:" in system_prompt, "the retrieved passages are the context"
    assert user_prompt == "kopya cezası nedir?", "the user turn is only the question"


def test_react_agent_refuses_when_tools_found_nothing(tmp_db, make_client):
    """No evidence means no answer — the model is never asked to fill the gap."""
    client = make_client(
        chat_fn=lambda s, u: "uydurma bir cevap",
        tool_script=[
            [("madde_getir", {"madde": "MADDE 999"})],
            [("madde_getir", {"madde": "MADDE 998"})],
        ],
    )
    result = ReactAgent(client, max_rounds=2).answer("Madde 999 ne diyor?")

    assert "yeterli bilgi bulunmuyor" in result["answer"].lower()
    assert client.calls == [], "no composing call without evidence"


# --- Orchestrator ---
def test_orchestrator_no_documents(tmp_db, make_client):
    client = make_client(chat_fn=lambda s, u: '["alt soru"]')
    res = Orchestrator(client).answer("soru")
    assert res["sources"] == []
    assert "belge" in res["answer"].lower()
    assert res["trace"]["route"]["mode"] == "reddet"


def test_orchestrator_refusal_costs_no_model_call(tmp_db, fake_client):
    _ingest(fake_client, ["Burs başvurusu için not ortalaması gereklidir."])
    res = Orchestrator(fake_client).answer("İstanbul tren bileti fiyatı kaç lira?")
    assert "yeterli bilgi bulunmuyor" in res["answer"].lower()
    assert fake_client.calls == []


def test_orchestrator_simple_route_answers_in_one_call(tmp_db, make_client):
    client = make_client(chat_fn=lambda s, u: "Tek adımlı cevap.")
    _ingest(client, ["Kopya çeken öğrenciye kınama cezası verilebilir."])

    res = Orchestrator(client).answer("Kopya çeken öğrenciye kınama cezası verilir mi?")

    assert res["answer"] == "Tek adımlı cevap."
    assert res["trace"]["route"]["mode"] == "basit"
    assert len(client.calls) == 1, "simple route must not run planner or synthesizer"
    assert res["sources"][0]["source_name"] == "Disiplin Kılavuzu"


def test_orchestrator_deep_route_plans_and_synthesizes(tmp_db, make_client):
    def role_chat(system_prompt, user_prompt):
        if "PLANLAYICI" in system_prompt:
            return '["kopya cezası nedir"]'
        return "Sentezlenmiş nihai cevap."

    client = make_client(chat_fn=role_chat)
    _ingest(client, ["Sınavda kopya çeken öğrenciye kınama veya uzaklaştırma cezası verilebilir."])

    res = Orchestrator(client).answer(
        "kopya çeken öğrenciye hangi ceza verilir ve savunma hakkı nasıl işler?",
        force_mode="derin",
    )

    assert res["answer"] == "Sentezlenmiş nihai cevap."
    assert res["sources"] and res["sources"][0]["source_name"] == "Disiplin Kılavuzu"
    assert res["trace"]["sub_questions"] == ["kopya cezası nedir"]
    assert res["trace"]["verification"]["verdict"] in {"grounded", "partial", "ungrounded", "unknown"}


def test_orchestrator_repairs_a_collapsed_answer(tmp_db, make_client):
    """A degenerate answer is regenerated rather than shown.

    Neither the model nor the grounding check flags a decoding loop, so the
    orchestrator detects it and asks again — on a shorter context, which is both
    less likely to loop and cheaper.
    """
    replies = iter(["Kopya " * 40, "Kopya çeken öğrenciye kınama cezası verilir."])

    client = make_client(chat_fn=lambda s, u: next(replies))
    _ingest(client, ["Kopya çeken öğrenciye kınama cezası verilebilir."])

    res = Orchestrator(client).answer("Kopya çeken öğrenciye kınama cezası verilir mi?")

    assert res["answer"] == "Kopya çeken öğrenciye kınama cezası verilir."
    assert res["trace"]["repaired"] is True
    assert len(client.calls) == 2, "exactly one retry, not a loop"


def test_orchestrator_keeps_first_answer_when_repair_also_collapses(tmp_db, make_client):
    """A second collapse must not silently replace the first."""
    client = make_client(chat_fn=lambda s, u: "Kopya " * 40)
    _ingest(client, ["Kopya çeken öğrenciye kınama cezası verilebilir."])

    res = Orchestrator(client).answer("Kopya çeken öğrenciye kınama cezası verilir mi?")

    assert res["trace"]["repaired"] is True
    assert len(client.calls) == 2
    # The user is not left guessing: the verifier reports the collapse.
    assert res["trace"]["verification"]["verdict"] == "ungrounded"


def test_repair_does_not_replace_an_answer_with_a_refusal(tmp_db, make_client):
    """The retry sees one passage; a refusal from it is not evidence of anything.

    Observed on the eval set: a collapsed three-passage answer was replaced by
    "yeterli bilgi bulunmuyor" generated from the single best passage, while the
    fact being asked about sat in the two passages the retry never saw. A wrong
    refusal reads as authoritative, so it must not win over an answer the
    verifier is about to flag as broken.
    """
    replies = iter(["Kopya " * 40, "Bu konuda elimdeki belgelerde yeterli bilgi bulunmuyor."])

    client = make_client(chat_fn=lambda s, u: next(replies))
    _ingest(client, ["Kopya çeken öğrenciye kınama cezası verilebilir."])

    res = Orchestrator(client).answer("Kopya çeken öğrenciye kınama cezası verilir mi?")

    assert "yeterli bilgi bulunmuyor" not in res["answer"]
    assert res["trace"]["repaired"] is True
    assert res["trace"]["verification"]["verdict"] == "ungrounded"


def test_repair_does_not_replace_an_answer_with_an_empty_one(tmp_db, make_client):
    replies = iter(["Kopya " * 40, "   "])

    client = make_client(chat_fn=lambda s, u: next(replies))
    _ingest(client, ["Kopya çeken öğrenciye kınama cezası verilebilir."])

    res = Orchestrator(client).answer("Kopya çeken öğrenciye kınama cezası verilir mi?")
    assert res["answer"].strip()


def test_orchestrator_records_step_order(tmp_db, make_client):
    client = make_client(chat_fn=lambda s, u: "Cevap.")
    _ingest(client, ["Kopya çeken öğrenciye kınama cezası verilebilir."])

    steps: list[str] = []
    Orchestrator(client).answer(
        "Kopya çeken öğrenciye kınama cezası verilir mi?", on_step=steps.append
    )
    assert steps[0] == "route"
    assert "answer" in steps
