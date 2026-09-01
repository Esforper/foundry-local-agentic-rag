"""The agent, as a LangGraph state graph.

    START → seç ──(araç çağrısı)──→ araçlar ──┐
              │                     │         │ (kanıt yoksa ve tur kaldıysa)
              │ (çağrı yok)         │         └──→ seç
              ▼                     ▼
              └──────────────→   cevapla ──(bozuksa)──→ onar
                                     │                    │
                                     └────→ doğrula ←─────┘ → END

One path, not four
------------------
The previous design routed each question to one of four hand-written pipelines.
This one has a single path and lets the *model* make the only branching decision
that matters: which tool to call. `belge_ara` and `madde_getir` lead to a
grounded, cited, verified answer; `genel_cevap` leads to an ordinary
conversational one. See `rag.graph.tools` for why that split is the design.

What survives from the old pipeline, and why
--------------------------------------------
* **Two turns, two prompts.** Selecting a tool and writing prose are separate
  model calls under separate system prompts. Asked to do both at once, a 1.7B
  model answered with its own tool instructions.
* **A deterministic fallback.** When the model emits no tool call — which it
  does — the graph calls `belge_ara` with the raw question itself. The agent
  degrades to plain RAG instead of to an empty answer.
* **The relevance gate, the repair retry and the grounding check**, all of which
  were paid for in measurements (see `docs/superpowers/specs/`).
"""
from __future__ import annotations

import json
import re
import time
from collections.abc import Iterator

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langgraph.graph import END, START, StateGraph

from .. import runlog, store
from ..answer import NO_DOCS, NO_RELEVANT, prompt_with_context
from ..focus import as_context, as_quote, asks_number, figures, focus
from ..config import MAX_TOOL_ROUNDS, MIN_RELEVANCE, REPAIR_TEMPERATURE
from ..retrieve import best_score, tokenize
from ..verify import check_grounding, degeneracy
from . import llm as L
from .state import AgentState, initial_state
from .tools import FALLBACK_TOOL, build_tools

# This prompt has exactly one job: pick a tool. It says nothing about writing an
# answer, because this turn never writes one.
#
# Short on purpose, and measured. A longer version — a stated default plus a
# worked example of a call — was probed against the live model and was worse on
# every count: a usable call came back on 3 of 6 attempts where this one managed
# 6 of 6, it produced malformed argument objects ({"sorgu": …, "ceza": …}), and
# it cost 2-8 seconds more per turn. A 1.7B model shown an example of a tool
# call writes *about* tool calls.
TOOL_SYSTEM_PROMPT = """Yönetmelik belgelerinde arama yapan bir asistansın.

Görevin: kullanıcının sorusuna karşılık gelen aramayı yapmak. Kendi bilginle
cevaplama — her zaman bir araç çağır.

- Soruda madde numarası geçiyorsa (ör. "madde 54") → `madde_getir`
- Belge gerektirmeyen sohbet (selam, "sen nesin") → `genel_cevap`
- Diğer her durumda → `belge_ara`
"""

#: Used when the model chose `genel_cevap`. No sources, so the rules are about
#: what it must *not* claim rather than about citing.
#:
#: Every line is a rule, and the situation arrives underneath as labelled data
#: (see `_general_context`). Written as prose guidance instead — "kullanıcıya
#: kısaca yardımcı ol, kapsamını söyle" — qwen3-1.7b answered a greeting by
#: printing that sentence back. This model continues whatever it is shown, so
#: it must never be shown something that reads like an answer.
GENERAL_SYSTEM_PROMPT = """Sen bir üniversitenin yönetmelik asistanısın.
Bu soru belge araması gerektirmiyor.

Kurallar:
- Doğrudan cevabı yaz. Soruyu ya da bu kuralları TEKRARLAMA.
- Yönetmelik maddesi, ceza, süre, oran gibi okul kurallarına dair bilgi UYDURMA.
- Sorulan konu kapsamının dışındaysa, kısaca neyle yardımcı olabileceğini söyle.
- Türkçe, sıcak ve en fazla 3 cümle.

Örnek soru: selam
Örnek cevap: Merhaba! Ders, sınav, burs ve disiplin kurallarını yüklü yönetmeliklerden \
bakıp kaynağıyla birlikte anlatabilirim."""

#: Used when the model answers a conversational turn by repeating it — which a
#: 1.7B model does with a bare greeting, whatever the prompt says. A canned
#: sentence is not a good answer, but it is a real one, and this path has no
#: document claim in it to get wrong.
GENERAL_FALLBACK = (
    "Merhaba! Yüklü yönetmelik ve yönergelerden ders, sınav, burs, disiplin ve etik "
    "kurallarına dair sorularınızı kaynak göstererek yanıtlayabilirim."
)


#: Shown when both the answer and its retry collapsed. The sources stay on the
#: screen underneath, so the reader still gets the article this was supposed to
#: summarise — which is more than 2000 characters of a repeated sentence gave them.
COLLAPSED_ANSWER = (
    "Bu soru için sağlıklı bir cevap üretilemedi — model aynı cümleyi tekrarlayıp durdu "
    "(iki deneme). Aşağıdaki kaynaklar sorunuza karşılık gelen maddeler; dilerseniz soruyu "
    "daha dar sorun, ör. tek bir durumu ya da tek bir maddeyi."
)


#: Share of the question's content words a search query must keep before the
#: graph stops widening it. Half is deliberately lenient: a query that keeps the
#: subject ("kopya çekme") is left alone, one that keeps only the verb phrase
#: ("hangi ceza verilir") is not.
_QUERY_COVERAGE = 0.5

#: How much better the user's own question must retrieve before the graph
#: overrules the query the model wrote. Small on purpose: the two searches are
#: scored on the same scale, so any real margin is a real difference, and the
#: tie goes to the model because rewriting the query is what the tool is for.
_SECOND_OPINION_MARGIN = 0.03


#: Lines the model copied out of its own prompt rather than writing. Small
#: models continue whatever structure they are shown, and this one shows them a
#: labelled context block — so a correct answer arrives wearing the scaffolding:
#:
#:     **KAYNAK METİNLER:** [Kaynak: … Kılavuzu.pdf · 2. SORUŞTURMA AÇILMASI]
#:     **Soru:** Disiplin soruşturması en geç kaç gün içinde sonuçlandırılır?
#:     **CEVAP:** Disiplin soruşturması **en geç 30 gün** içinde sonuçlandırılır.
#:
#: Only the third line is an answer. Stripping the other two is not editing what
#: the model said — it is removing what the prompt said, quoted back.
#: `Soru\w*` rather than `Soru`, because Turkish inflects the label it copies:
#: the same model wrote "**Soru:**" one run and "**Soruyu:**" the next.
_SCAFFOLD_LINE = re.compile(
    r"^\s*[*_#>\s-]*(?:KAYNAK\s+METİNLER\w*|KAPSAM\w*|YÜKLÜ\s+BELGELER|DURUM|Soru\w*)\s*[:：]",
    re.IGNORECASE,
)
_SOURCE_LINE = re.compile(r"^\s*(?:[*_#>\s-]*)\[Kaynak\s*:", re.IGNORECASE)
#: A leading "Cevap:" label on the line that finally answers. Two details earn
#: their keep: `Ceva[pb]\w*` catches the inflected "Cevabı", and the trailing
#: `[*_\s]*` removes the emphasis the label came wrapped in — stripping only
#: the word would leave the closing asterisks stranded.
_ANSWER_LABEL = re.compile(r"^\s*[*_#>\s-]*Ceva[pb]\w*\s*[:：][*_\s]*", re.IGNORECASE)


#: A line that only announces an answer is coming — "Bu soruyu cevaplayalım:",
#: "Bu soruya göre:". The model clearing its throat, which in a chat bubble
#: pushes the actual answer below the fold. The trailing colon is what makes
#: this safe: a real sentence starting "Bu soruya…" ends in a full stop.
_OPENER = re.compile(r"^\s*[*_#>\s-]*Bu soru\w*[^:\n]{0,60}:\s*$", re.IGNORECASE)


def _bare(line: str) -> str:
    """A line reduced to its letters and digits, for comparing it to a question."""
    return "".join(ch for ch in (line or "").lower() if ch.isalnum())


def strip_scaffolding(text: str, question: str = "") -> str:
    """Drop the prompt's own labels from an answer that quoted them back.

    `question` lets the line that is merely the question, requoted, go with
    them — the model writes it under the "Soru:" label it copied, and it is no
    more an answer than the label above it.

    Never returns empty: if every line looks like scaffolding the original is
    kept, because a mangled answer the reader can judge beats a blank one.
    """
    asked = _bare(question)
    kept = []
    for line in (text or "").splitlines():
        if _SCAFFOLD_LINE.match(line) or _SOURCE_LINE.match(line) or _OPENER.match(line):
            continue
        if asked and _bare(line) == asked:
            continue
        # Stripped per line rather than once: the "Cevap:" label turns up on
        # whichever line finally answers, which is rarely the first one.
        kept.append(_ANSWER_LABEL.sub("", line, count=1))
    cleaned = "\n".join(kept).strip()
    # Collapse the blank lines the removals left behind.
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    return cleaned or (text or "").strip()


#: Below this a question is too short for containing it to mean anything —
#: "selam" appears inside plenty of sensible replies.
_MIRROR_MIN = 12


def _mirrors(question: str, answer: str) -> bool:
    """Whether the answer is the question handed back, whole or embedded.

    The length bound alone was not enough. Measured — "Sen nesin, neler
    yapabilirsin?" came back as "Bu soruya cevap vermek için, senin nesin, neler
    yapabilirsin? YÖNETMELİKLERDEN KAYNAKLI ANLATIMLAR YAPABILIR SİN?", which is
    three times the length of the question with the question sitting inside it.
    A reply that restates the question verbatim is not answering it; on this
    path there is no case where it should.
    """
    def norm(text: str) -> str:
        return "".join(ch for ch in (text or "").lower() if ch.isalnum())

    q, a = norm(question), norm(answer)
    if not a or a == q:
        return True
    return len(q) >= _MIRROR_MIN and q in a

#: A tool call the model wrote as prose instead of emitting structurally.
#: qwen3-1.7b does this intermittently; without recovery the raw JSON would
#: become the user-facing answer, which is exactly what used to happen.
_TEXT_TOOL_CALL = re.compile(
    r'\{\s*"name"\s*:\s*"(\w+)"\s*,\s*"(?:arguments|parameters|args)"\s*:\s*(\{.*?\})\s*\}',
    re.S,
)


def _tool_call_in_text(content: str) -> dict | None:
    """Recover a tool call the model printed as text, in LangChain's call shape."""
    match = _TEXT_TOOL_CALL.search(content or "")
    if not match:
        return None
    try:
        args = json.loads(match.group(2))
    except json.JSONDecodeError:
        return None
    if not isinstance(args, dict):
        return None
    return {"name": match.group(1), "args": args, "id": "call_metin_0", "type": "tool_call"}


def _fallback_call(question: str) -> dict:
    """The call the graph makes on the model's behalf when it made none."""
    return {
        "name": FALLBACK_TOOL,
        "args": {"sorgu": question},
        "id": "call_yedek_0",
        "type": "tool_call",
    }


def is_refusal(answer: str) -> bool:
    """Whether the assistant declined rather than answered.

    A refusal must not be presented with citations. The passages that failed the
    relevance gate are exactly the ones the answer is saying it cannot use, and
    listing them under "Kullanılan kaynaklar" would claim the opposite.
    """
    return (answer or "").strip() in {NO_DOCS, NO_RELEVANT}


#: A refusal, however the model chose to word it. Matching the prompt's exact
#: sentence was not enough — measured over 120 runs, three failures were
#: refusals written over passages that answered the question, and each was
#: phrased differently:
#:
#:     "Bu konuda elimdeki belgelerde yeterli bilgi bulunmuyor. **Not:** …"
#:     "Bu soruya dayandığı belgeye göre cevap verilir. Bu konuda elimdeki…"
#:     "Bu soruya dayandığımız belgelerde yeterli bilgi bulunmuyor."
#:
#: The first two carried the sentence but ran past the length bound; the third
#: reworded it and was not recognised at all. The shape is stable even when the
#: wording is not: somewhere in it, the documents do not have the information.
_REFUSAL_SHAPE = re.compile(
    r"(?:belge|kaynak|metin)\w*\s+(?:\w+\s+){0,2}?(?:yeterli\s+)?bilgi\s+"
    r"(?:bulunmuyor|bulunamadı|yok|mevcut değil)",
    re.IGNORECASE,
)
#: The disclaimer the answer prompt appends. It is not part of what was said, so
#: it is removed before the answer is measured.
_DISCLAIMER = re.compile(r"[*_\s]*Not\s*:.*$", re.IGNORECASE | re.DOTALL)
#: A refusal may be preceded by a sentence of throat-clearing and nothing more.
_REFUSAL_MAX_SENTENCES = 2


def _refuses(answer: str) -> bool:
    """Whether an answer declines, once its disclaimer and throat-clearing are set aside.

    Two sentences is the bound rather than a character count: a refusal that
    reaches for a preamble is still a refusal, and an answer with three real
    sentences in it is saying something.
    """
    body = " ".join(_DISCLAIMER.sub("", answer or "").split())
    if not _REFUSAL_SHAPE.search(body):
        return False
    sentences = [s for s in re.split(r"(?<=[.!?])\s+", body) if len(s.split()) >= 3]
    return len(sentences) <= _REFUSAL_MAX_SENTENCES


#: Words of prompt shared with an answer before the answer is the prompt.
#: Four, because three catches ordinary Turkish ("bir görüş değildir") and five
#: missed the case this exists for.
_ECHO_NGRAM = 4


def _echoes(answer: str, prompt: str) -> bool:
    """Whether an answer is quoting the instructions it was given.

    `strip_scaffolding` removes a copied *line*; this catches a copied clause.
    Measured — "Sen nesin, neler yapabilirsin?" was answered "Bu soruya cevap
    verilebilir. Ama sen bu soruyu ya da bu kuralları TEKRARLAMA.", which is the
    prompt's own rule against repeating the prompt, repeated. A rule the reader
    was never meant to see is not an answer, whatever else is wrong with it.
    """
    def grams(text: str) -> set[str]:
        words = re.sub(r"[^\w\s]", " ", (text or "").lower()).split()
        return {" ".join(words[i : i + _ECHO_NGRAM])
                for i in range(len(words) - _ECHO_NGRAM + 1)}

    return bool(grams(answer) & grams(prompt))


def _scored(chunks: list[dict]) -> list[float]:
    return [c["score"] for c in chunks if c.get("score") is not None]


def _is_relevant(chunks: list[dict]) -> bool:
    """Whether retrieved passages are close enough to be answered from.

    Passages fetched by article number carry no similarity score, and that is
    not a low score — the model asked for MADDE 54 by name and got MADDE 54. So
    an unscored result set passes, while a searched one must clear the gate that
    keeps out-of-domain questions from being answered out of loosely related text.
    """
    scores = _scored(chunks)
    if not scores:
        return bool(chunks)
    return max(scores) >= MIN_RELEVANCE


def _order(chunks: list[dict]) -> list[dict]:
    """Best evidence first; article lookups ahead of weak search hits."""
    return sorted(chunks, key=lambda c: (c.get("score") is None, c.get("score") or 0),
                  reverse=True)


def sources_of(chunks: list[dict]) -> list[dict]:
    """The citation panel's view of the evidence."""
    return [
        {
            "source_name": c["source_name"],
            "section": c.get("section"),
            "score": c.get("score"),
            "text": c["text"],
        }
        for c in _order(chunks)
    ]


def _writer():
    """LangGraph's custom-stream writer, or a sink when not streaming."""
    try:
        from langgraph.config import get_stream_writer

        return get_stream_writer()
    except Exception:  # noqa: BLE001 - invoke() outside a stream has no writer
        return lambda _payload: None


def _begin(name: str):
    """Announce that a node started, and hand back its writer.

    LangGraph's `updates` stream reports a node when it *finishes*, which is the
    wrong moment for a progress indicator: the slowest node in this graph is the
    one writing the answer, and a stepper that lights it up on completion would
    stay dark for the entire wait. So each node says when it starts.
    """
    emit = _writer()
    emit({"type": "node", "name": name, "phase": "start"})
    return emit


class RegulationAgent:
    """Builds and runs the graph. One instance per Foundry Local client.

    The three model handles are injectable so the graph can be unit-tested
    against scripted replies — which is the only way to test the branch logic
    without a multi-minute CPU inference per assertion.
    """

    def __init__(self, foundry_client, *, tool_llm=None, answer_llm=None, repair_llm=None):
        self.fc = foundry_client
        self.tools = build_tools(foundry_client)
        self._by_name = {tool.name: tool for tool in self.tools}
        self.tool_llm = (
            tool_llm if tool_llm is not None else L.tool_model(foundry_client, self.tools)
        )
        self.answer_llm = (
            answer_llm if answer_llm is not None else L.answer_model(foundry_client)
        )
        self.repair_llm = (
            repair_llm if repair_llm is not None
            else L.answer_model(foundry_client, temperature=REPAIR_TEMPERATURE)
        )
        self.graph = self._build()

    # --- graph ------------------------------------------------------------
    def _build(self):
        builder = StateGraph(AgentState)
        builder.add_node("select", self._select)
        builder.add_node("tools", self._run_tools)
        builder.add_node("answer", self._answer)
        builder.add_node("repair", self._repair)
        builder.add_node("verify", self._verify)

        builder.add_edge(START, "select")
        builder.add_conditional_edges("select", self._after_select,
                                      {"tools": "tools", "answer": "answer"})
        builder.add_conditional_edges("tools", self._after_tools,
                                      {"select": "select", "answer": "answer"})
        builder.add_conditional_edges("answer", self._after_answer,
                                      {"repair": "repair", "verify": "verify"})
        builder.add_edge("repair", "verify")
        builder.add_edge("verify", END)
        return builder.compile()

    # --- nodes ------------------------------------------------------------
    def _select(self, state: AgentState) -> dict:
        """One tool-selection turn. Always leaves a decision in `messages`."""
        _begin("select")
        question = state["question"]
        seed = [] if state.get("messages") else [
            SystemMessage(TOOL_SYSTEM_PROMPT),
            HumanMessage(question),
        ]
        conversation = list(state.get("messages") or []) + seed
        reply = self.tool_llm.invoke(L.with_no_think(conversation))

        if getattr(reply, "tool_calls", None):
            return {"messages": seed + [reply]}

        if recovered := _tool_call_in_text(L.text_of(reply)):
            # The model meant to call a tool and typed it out instead. Replacing
            # its message with a well-formed call is the difference between a
            # round of evidence and handing the user raw JSON.
            #
            # And this is not the exception on this runtime — it is the rule.
            # Probed against the live service, qwen3-1.7b emitted a *structured*
            # call in 1 of 12 attempts; the other 11 arrived as text, wrapped in
            # `<tool_call>` tags or a fenced block. Without this branch the agent
            # would fall back to a plain search on almost every question.
            return {
                "messages": seed + [AIMessage(content="", tool_calls=[recovered])],
                "recovered": True,
            }

        if not state.get("rounds"):
            return {
                "messages": seed + [AIMessage(content="", tool_calls=[_fallback_call(question)])],
                "fallback": True,
            }
        # Later rounds: the model has evidence and nothing more to look up.
        return {"messages": seed + [AIMessage(content=L.text_of(reply))]}

    def _run_tools(self, state: AgentState) -> dict:
        """Execute the calls the model just made, and record what they returned."""
        emit = _begin("tools")
        last = state["messages"][-1]
        messages: list[ToolMessage] = []
        chunks: list[dict] = []
        trace: list[dict] = []
        kinds: set[str] = set()

        for call in getattr(last, "tool_calls", []) or []:
            started = time.perf_counter()
            call, widened = self._widen_search(call, state["question"])
            message, artifact = self._invoke_tool(call)
            messages.append(message)
            kinds.add(artifact.get("kind", "belge"))
            chunks.extend(artifact.get("chunks", []))
            entry = {
                "name": call["name"],
                "args": call.get("args", {}),
                "kind": artifact.get("kind", "belge"),
                "hits": len(artifact.get("chunks", [])),
                "preview": (message.content or "")[:400],
                "seconds": round(time.perf_counter() - started, 2),
            }
            if widened:
                entry["note"] = "sorgu soruyu kaybetmişti — soruyla genişletildi"
            trace.append(entry)
            emit({"type": "tool", "call": entry})

        if kinds & {"belge"}:
            chunks, second = self._second_opinion(chunks, trace, state["question"])
            if second:
                trace.append(second)
                emit({"type": "tool", "call": second})

        mode = state.get("mode", "belge")
        if chunks:
            mode = "belge"
        elif kinds == {"genel"}:
            mode = "genel"
        if mode == "genel":
            # The model can wave a documents question through as small talk, and
            # on a 1.7B model it does: "burs hangi durumlarda kesilir" came back
            # as `genel_cevap`, and the answer was invented from the file names.
            # So the choice is checked against the corpus rather than trusted —
            # see `_rescue_general`.
            rescue, rescued = self._rescue_general(state["question"])
            if rescued:
                chunks, mode = rescue["chunks"], "belge"
                trace.append(rescue["call"])
                emit({"type": "tool", "call": rescue["call"]})
        elif state.get("fallback") and not _is_relevant(chunks):
            # The graph invented this search because the model called nothing —
            # and it found nothing. Two readings, and the model already gave us
            # the tiebreak: it did not think this was a question for the
            # documents. Observed on "Merhaba, sen nesin?", which used to be met
            # with "belgelerde yeterli bilgi bulunmuyor". Answer it as
            # conversation instead, under the prompt that forbids inventing rules.
            mode, chunks = "genel", []
            if trace:
                trace[-1]["note"] = "belgelerde karşılığı yok — sohbet olarak cevaplandı"
        return {
            "messages": messages,
            "chunks": chunks,
            "tool_calls": trace,
            "rounds": state.get("rounds", 0) + 1,
            "mode": mode,
        }

    def _second_opinion(self, chunks: list[dict], trace: list[dict],
                        question: str) -> tuple[list[dict], dict | None]:
        """Search the user's own question too, and keep whichever did better.

        Letting the model write the query is the point of having a tool, and
        most of the time its query is better than the question. But it is a 1.7B
        model, and when its query is worse it is *silently* worse — the search
        succeeds, returns the wrong article, and every stage downstream does its
        job faithfully on the wrong evidence. Measured on "Bir dersten başarılı
        sayılmak için en az kaç puan gerekir?": the model's own query topped out
        at 0.413 against the relevance gate's 0.40, so the same question passed
        or failed depending on the sampling; the question asked verbatim scores
        0.470 and finds MADDE 15, which is the article that answers it.

        `_widen_search` guards the same failure from the other end, but it reads
        the query's *wording*. This reads the result, which is the thing that
        actually decides the answer. One extra embedding, no model call — about
        a second against a twenty-second answer.
        """
        searched = {str((entry.get("args") or {}).get("sorgu") or "")
                    for entry in trace if entry.get("name") == FALLBACK_TOOL}
        if not searched or question in searched:
            return chunks, None

        started = time.perf_counter()
        message = self._by_name[FALLBACK_TOOL].invoke(_fallback_call(question))
        artifact = getattr(message, "artifact", None) or {}
        theirs = artifact.get("chunks", [])
        if best_score(theirs) <= best_score(chunks) + _SECOND_OPINION_MARGIN:
            return chunks, None
        return theirs, {
            "name": FALLBACK_TOOL,
            "args": {"sorgu": question},
            "kind": "belge",
            "hits": len(theirs),
            "note": f"modelin sorgusu daha zayıf kaldı ({best_score(chunks):.2f}) — "
                    f"soru aynen arandı ({best_score(theirs):.2f})",
            "preview": (message.content or "")[:400],
            "seconds": round(time.perf_counter() - started, 2),
        }

    def _rescue_general(self, question: str) -> tuple[dict, bool]:
        """Search anyway when the model said a question needs no documents.

        The test is the relevance gate itself, not a keyword list: run the
        retrieval the model declined to run, and if something in the corpus
        clears the same threshold every other answer has to clear, the question
        was a documents question and is answered as one.

        Cheap enough to be unconditional — one embedding, no model call — and
        self-correcting in the other direction too: for an actual greeting
        nothing clears the gate and the conversational answer stands.
        """
        started = time.perf_counter()
        tool = self._by_name[FALLBACK_TOOL]
        message = tool.invoke(_fallback_call(question))
        artifact = getattr(message, "artifact", None) or {}
        chunks = artifact.get("chunks", [])
        if not _is_relevant(chunks):
            return {}, False
        return {
            "chunks": chunks,
            "call": {
                "name": FALLBACK_TOOL,
                "args": {"sorgu": question},
                "kind": "belge",
                "hits": len(chunks),
                "note": "kural sorusu — belgesiz cevap yerine arama yapıldı",
                "preview": (message.content or "")[:400],
                "seconds": round(time.perf_counter() - started, 2),
            },
        }, True

    @staticmethod
    def _widen_search(call: dict, question: str) -> tuple[dict, bool]:
        """Put the question back into a search query that dropped it.

        The model writes its own query, and that is the point — but roughly one
        in three come back missing the word the question turns on. Measured:
        "Sınavda kopya çeken öğrenciye hangi ceza verilir?" was searched as
        "hangi ceza verilir?", which retrieves the article about *repeat
        offences* instead of the one listing the penalty for copying.

        Only when the query has actually lost most of the question's content
        words — a focused "kopya çekme" is left alone, because writing a better
        query than the question is the point of having the tool.

        How it is put back matters, and this was measured. Appending the
        question to a query that was merely a *truncation* of it double-weights
        the words both share, and that pushed the answer out of reach:

            "hangi ceza verilir? Sınavda kopya çeken öğrenciye hangi ceza…"
                → MADDE 27 (0.59), MADDE 28, MADDE 54/(6) — procedure, no penalty
            "Sınavda kopya çeken öğrenciye hangi ceza verilir?"
                → MADDE 27 (0.67), MADDE 54/ç uzaklaştırma, MADDE 28 — the answer

        So a truncation is *replaced* by the question, and only a query that
        contributed new words of its own is combined with it.
        """
        if call.get("name") != FALLBACK_TOOL:
            return call, False
        args = call.get("args") or {}
        query = str(args.get("sorgu") or "")
        asked, searched = set(tokenize(question)), set(tokenize(query))
        if not asked or len(asked & searched) >= len(asked) * _QUERY_COVERAGE:
            return call, False
        widened = question if searched <= asked else f"{query} {question}".strip()
        return {**call, "args": {**args, "sorgu": widened}}, True

    def _invoke_tool(self, call: dict) -> tuple[ToolMessage, dict]:
        """Run one call. Never raises — the model has to be able to read the failure."""
        tool = self._by_name.get(call["name"])
        if tool is None:
            return ToolMessage(
                content=f"Bilinmeyen araç: {call['name']}",
                tool_call_id=call.get("id", "call_0"), name=call["name"],
            ), {}
        try:
            message = tool.invoke(call)
        except Exception as exc:  # noqa: BLE001 - handed back to the model as text
            return ToolMessage(
                content=f"Araç çalıştırılamadı ({type(exc).__name__}: {exc}). "
                        "Parametreleri kontrol et.",
                tool_call_id=call.get("id", "call_0"), name=call["name"],
            ), {}
        return message, (getattr(message, "artifact", None) or {})

    def _answer(self, state: AgentState) -> dict:
        """Write the answer, under the prompt the chosen tool implies."""
        _begin("answer")
        question = state["question"]
        if state.get("mode") == "genel":
            reply = self.answer_llm.invoke(
                L.prompt(f"{GENERAL_SYSTEM_PROMPT}\n\n{self._general_context(state)}", question)
            )
            written = strip_scaffolding(L.text_of(reply), question)
            # A conversational turn has no passages, so neither the repair node
            # (which regenerates from the best passage) nor the grounding check
            # applies to it — which left the one path where a collapsed answer
            # reached the user with nothing flagged. Observed on "Neler
            # yapabilirsin?": the same block, four times. Here the substitution
            # is the repair, and it costs nothing.
            if (_mirrors(question, written) or degeneracy(written)
                    or _echoes(written, GENERAL_SYSTEM_PROMPT)):
                written = GENERAL_FALLBACK
            return {"answer": written}

        chunks = state.get("chunks") or []
        if not chunks:
            return {"answer": NO_DOCS if not store.list_documents() else NO_RELEVANT}
        if not _is_relevant(chunks):
            return {"answer": NO_RELEVANT}

        # The model is handed the sentences that bear on the question, not the
        # passages they sit in — roughly 500 characters instead of 1800. The
        # bulk is what it used to echo (see `rag.focus`).
        picked = focus(question, _order(chunks))
        reply = self.answer_llm.invoke(
            L.prompt(prompt_with_context(as_context(picked)), question)
        )
        written = strip_scaffolding(L.text_of(reply), question)
        dodged = (asks_number(question) and not figures(written)
                  and any(figures(item["text"]) for item in picked))
        if picked and not picked[0].get("unmatched") and (
                not written or _refuses(written) or dodged):
            # "Bu konuda elimdeki belgelerde yeterli bilgi bulunmuyor" is a line
            # the prompt offers for when the passages do not answer — and the
            # model reaches for it even when they plainly do. Observed on "Bursu
            # kesilen öğrenci tekrar burslu olabilir mi?", whose article came
            # back at 0.68 and whose focused context was the single sentence
            # "(3) Bursu kesilen öğrenciler, tekrar burslu statüye geri
            # dönemezler." Refusing over that is not honesty, it is a failure to
            # read one sentence, and the reader is owed the sentence. Same
            # remedy as a collapse: quote the regulation.
            #
            # `dodged` is the same failure wearing a suit. Asked "kaç gün içinde
            # itiraz edilebilir?" over a passage that says "on beş gün içinde",
            # the model answered "itiraz edilebilir süresi, üniversite yönetimi
            # tarafından belirlenir" — fluent, built from the passage's own
            # words, and graded grounded, because every word of it *is* in the
            # passage. What is not in it is a number. A quantity question whose
            # answer states no quantity did not answer.
            #
            # Only when the focus step actually matched the question. When it
            # merely handed back the retriever's best guess, a refusal is the
            # honest answer and quoting is worse than saying nothing: "Merhaba"
            # retrieved a form above the relevance gate and was answered with
            # its signature line, quoted as if it were a rule.
            return {"answer": as_quote(picked, reason="refusal"),
                    "focused": picked, "quoted": True}
        return {"answer": written or NO_RELEVANT, "focused": picked}

    @staticmethod
    def _general_context(state: AgentState) -> str:
        """The note the conversational answer is written from.

        Only `genel_cevap`'s own output qualifies. A search result must never
        reach this prompt: the passages that land here are exactly the ones that
        failed the relevance gate, and handing a model text it has been told not
        to cite is how an off-topic passage ends up quoted as an answer.
        """
        notes = [
            message.content for message in state.get("messages", [])
            if isinstance(message, ToolMessage)
            and message.name == "genel_cevap" and message.content
        ]
        if notes:
            return "\n".join(notes)
        from .tools import scope_note

        return f"{scope_note()}\nDURUM: Bu soru için belgelerde eşleşme bulunamadı."

    def _repair(self, state: AgentState) -> dict:
        """Regenerate once from the single best passage after a collapsed answer.

        Two things change, not one: a higher temperature breaks the sampling
        loop, and a *shorter* context removes what primed it. These documents
        repeat their own phrasing heavily, and three such passages in front of a
        1.7B model is what makes it start echoing them.
        """
        _begin("repair")
        picked = (state.get("focused") or focus(state["question"], _order(state.get("chunks") or [])))[:1]
        reply = self.repair_llm.invoke(
            # Without the article path: one passage needs no label to be told
            # apart, and a model on its second attempt writes from whatever is
            # in front of it, headings included. See `focus.as_context`.
            L.prompt(prompt_with_context(as_context(picked, labels=False)), state["question"])
        )
        retried = strip_scaffolding(L.text_of(reply), state["question"])
        runlog.log.info("   onarım denendi (tek pasaj, sıcaklık %.2f)", REPAIR_TEMPERATURE)
        if not self._retry_is_better(retried, picked):
            # Two collapses on the same question. The summary is beyond this
            # model today — but the answer is a sentence in the corpus, and the
            # focus step already found it. Quoting the regulation is a worse
            # answer than a good summary and a far better one than none.
            quoted = as_quote(state.get("focused") or picked)
            return {
                "answer": quoted or COLLAPSED_ANSWER,
                "repaired": False, "collapsed": True, "quoted": bool(quoted),
            }
        return {"answer": retried, "repaired": True}

    @staticmethod
    def _retry_is_better(retried: str, picked: list[dict]) -> bool:
        """Whether a repair may replace the answer that collapsed.

        A second collapse is the obvious rejection. The subtle one is a refusal:
        the retry sees only the best passage, so it can truthfully report that
        its context says nothing while the evidence sat in the passages it was
        not given — a confident false negative, which is worse than the broken
        answer because the broken answer is at least flagged.

        And the dangerous one is invention. A retry runs hotter, on one passage,
        after the model has already failed once on this question — and when it
        goes wrong it goes wrong fluently. Measured over twenty runs of "Burs
        hangi durumlarda kesilir?", both failures carried the same two flags:
        repaired, and ungrounded. "1. Burs talebi sona erdiğinde 2. Burs talebi
        reddedildiğinde" is not in any regulation; it is the shape of the answer
        with the content made up. So the retry has to clear the same grounding
        bar the first attempt is judged by, and the passage it was written from
        is what it is judged against. Failing that, the passage itself is shown.
        """
        text = (retried or "").strip()
        if not text or degeneracy(text):
            return False
        if NO_RELEVANT.rstrip(".").lower() in text.lower():
            return False
        if picked and check_grounding(text, picked)["verdict"] == "ungrounded":
            return False
        return True

    def _verify(self, state: AgentState) -> dict:
        """Lexical grounding check. Costs nothing and cannot itself hallucinate."""
        _begin("verify")
        chunks = state.get("chunks") or []
        answer = state.get("answer", "")
        if state.get("collapsed"):
            # The verdict describes what the reader is looking at. A quote of
            # the regulation cannot be wrong about the regulation; what failed
            # is the summary, and the meta strip says so.
            if state.get("quoted"):
                return {"verification": {
                    "verdict": "grounded",
                    "note": "Özet üretilemedi; gösterilen metin belgeden birebir alıntıdır.",
                }}
            return {"verification": {
                "verdict": "ungrounded",
                "note": "Model üretimi iki denemede de bozuldu; cevap gösterilmedi. "
                        "Kaynaklar aşağıda.",
            }}
        if is_refusal(answer):
            return {"verification": {"verdict": "skipped", "note": "Cevap üretilmedi."}}
        if state.get("mode") == "genel" or not chunks:
            return {"verification": {"verdict": "skipped",
                                     "note": "Belgeye dayalı bir iddia yok."}}
        return {"verification": check_grounding(answer, chunks)}

    # --- edges ------------------------------------------------------------
    @staticmethod
    def _after_select(state: AgentState) -> str:
        last = state["messages"][-1]
        return "tools" if getattr(last, "tool_calls", None) else "answer"

    @staticmethod
    def _after_tools(state: AgentState) -> str:
        """One more search only when the first one came back empty-handed.

        Each round re-sends the whole conversation, and prefill dominates
        latency on CPU — so a round is a latency multiplier, not a free retry.
        """
        if state.get("mode") == "genel" or state.get("chunks"):
            return "answer"
        return "select" if state.get("rounds", 0) < MAX_TOOL_ROUNDS else "answer"

    @staticmethod
    def _after_answer(state: AgentState) -> str:
        answer = state.get("answer", "")
        if state.get("chunks") and degeneracy(answer):
            return "repair"
        return "verify"

    # --- running ----------------------------------------------------------
    def stream(self, question: str) -> Iterator[dict]:
        """Run the graph, emitting UI events as they happen.

        Four LangGraph stream modes are read at once and flattened into one
        vocabulary the interface understands:

            {"type": "node", "name": "select" | "tools" | ..., "phase": "start" | "done"}
            {"type": "tool", "call": {...}}     — as each tool returns
            {"type": "delta", "text": "...", "node": "answer"}
            {"type": "collapsing"}              — stop painting, this one is looping
            {"type": "final", "answer", "sources", "trace"}

        Only the `answer` node is painted. The repair turn is a *recovery*
        attempt at a generation that already failed, and streaming it means the
        reader watches the same collapse happen twice; its result arrives with
        the final event instead.
        """
        started = time.perf_counter()
        runlog.question(question)
        if not (question or "").strip():
            yield from self._empty_question()
            return

        final: AgentState | None = None
        think = L.ThinkFilter()
        painted: list[str] = []
        collapsing = False
        for mode, payload in self.graph.stream(
            initial_state(question), stream_mode=["values", "updates", "messages", "custom"]
        ):
            if mode == "values":
                final = payload
            elif mode == "updates":
                for name in payload:
                    yield {"type": "node", "name": name, "phase": "done"}
            elif mode == "custom":
                if payload.get("type") == "node" and payload.get("phase") == "start":
                    runlog.node(payload["name"], time.perf_counter() - started)
                elif payload.get("type") == "tool":
                    runlog.tool(payload["call"], time.perf_counter() - started)
                yield payload
            elif mode == "messages":
                chunk, meta = payload
                if (meta or {}).get("langgraph_node") != "answer" or collapsing:
                    continue
                visible = think.feed(L.chunk_text(chunk))
                if not visible:
                    continue
                painted.append(visible)
                if self._is_collapsing(painted):
                    # The answer has started repeating itself and every further
                    # token is more of the same. The graph will notice too and
                    # rerun it — but that check only runs once the generation
                    # *finishes*, which on this hardware is another half minute
                    # of a looped sentence filling the screen. Stop painting now.
                    collapsing = True
                    runlog.collapsing()
                    yield {"type": "collapsing"}
                    continue
                yield {"type": "delta", "text": visible, "node": "answer"}

        result = self._final(final or {}, time.perf_counter() - started)
        runlog.finished({**result, "soru": question})
        yield result

    #: Deltas between degeneracy checks. The check walks the text produced so
    #: far, so running it on every token would make a long answer quadratic;
    #: every 24th is still within a second or two of the loop starting.
    _COLLAPSE_CHECK_EVERY = 24

    @classmethod
    def _is_collapsing(cls, painted: list[str]) -> bool:
        if len(painted) % cls._COLLAPSE_CHECK_EVERY:
            return False
        return degeneracy("".join(painted)) is not None

    def answer(self, question: str) -> dict:
        """Blocking variant — the eval harness and any non-UI caller use this."""
        started = time.perf_counter()
        runlog.question(question)
        if not (question or "").strip():
            return list(self._empty_question())[-1]
        final = self.graph.invoke(initial_state(question))
        result = self._final(final, time.perf_counter() - started)
        runlog.finished({**result, "soru": question})
        return result

    def _empty_question(self) -> Iterator[dict]:
        text = "Bir soru yazın; belgelerde arayıp kaynağıyla birlikte cevaplayayım."
        yield {"type": "delta", "text": text, "node": "answer"}
        yield {
            "type": "final", "answer": text, "sources": [],
            "trace": {"tool_calls": [], "rounds": 0, "mode": "genel", "elapsed": 0.0,
                      "verification": {"verdict": "skipped", "note": "Soru boş."}},
        }

    @staticmethod
    def _final(state: AgentState, elapsed: float) -> dict:
        answer = state.get("answer", "")
        return {
            "type": "final",
            "answer": answer,
            "sources": [] if is_refusal(answer) else sources_of(state.get("chunks") or []),
            "trace": {
                "tool_calls": state.get("tool_calls") or [],
                "rounds": state.get("rounds", 0),
                "mode": state.get("mode", "belge"),
                "fallback": bool(state.get("fallback")),
                "recovered": bool(state.get("recovered")),
                "repaired": bool(state.get("repaired")),
                "collapsed": bool(state.get("collapsed")),
                "quoted": bool(state.get("quoted")),
                "verification": state.get("verification")
                or {"verdict": "skipped", "note": ""},
                "elapsed": elapsed,
            },
        }
