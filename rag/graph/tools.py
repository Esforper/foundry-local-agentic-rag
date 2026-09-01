"""The three tools the agent chooses between, as LangChain tools.

The split is the point of this design
-------------------------------------
Searching the regulations and answering without them are *different jobs*, so
they are different tools and the model picks one:

    belge_ara     — hybrid retrieval over the uploaded regulations (the RAG path)
    madde_getir   — direct article lookup, for a question that names one
    genel_cevap   — no documents involved: greetings, "what can you do", scope

Which tool ran decides how the answer is then written. A `belge_ara` result is
answered under the grounded prompt, cited, and checked against its passages; a
`genel_cevap` result is answered as ordinary conversation, with no citations and
no grounding verdict — because there is no document claim to verify. Routing on
the *tool the model chose* rather than on a keyword rule is what makes this
agentic instead of a branch statement.

Every tool returns `(text, artifact)`: the text is what the model reads, the
artifact is what the graph keeps. That is a LangChain feature doing real work
here — the passages reach the citation panel as objects, instead of being
re-parsed out of the string the model was shown.

Tool results are trimmed to `TOOL_RESULT_CHARS` because whatever they return is
appended to the conversation and re-read on the next round, and prefill is the
dominant cost on CPU (see `rag.config`).
"""
from __future__ import annotations

from langchain_core.tools import tool

from .. import store
from ..config import TOOL_RESULT_CHARS
from ..retrieve import get_top_chunks

#: Everything the graph needs about a retrieved passage. The embedding is
#: deliberately dropped: it is ~20 KB of JSON per chunk, it would be copied into
#: every streamed state snapshot, and nothing downstream reads it.
_KEEP = ("id", "doc_id", "text", "section", "source_name", "score")


def _trim(chunk: dict) -> dict:
    return {key: chunk.get(key) for key in _KEEP}


def _render(chunks: list[dict], budget: int = TOOL_RESULT_CHARS) -> str:
    """Format passages as a tool result, capped so the next round stays affordable."""
    if not chunks:
        return "Sonuç bulunamadı."
    parts: list[str] = []
    used = 0
    for chunk in chunks:
        label = chunk["source_name"]
        if section := chunk.get("section"):
            label = f"{label} · {section}"
        body = chunk["text"]
        remaining = budget - used
        if parts and remaining < 200:
            break
        if len(body) > remaining:
            body = body[: max(remaining, 0)].rsplit(" ", 1)[0] + "…"
        entry = f"[{label}]\n{body}"
        parts.append(entry)
        used += len(entry)
    return "\n\n".join(parts)


def _rag_artifact(chunks: list[dict]) -> dict:
    return {"kind": "belge", "chunks": [_trim(c) for c in chunks]}


def build_tools(foundry_client) -> list:
    """The tool set, closed over the client the search tool needs for embeddings.

    Built per client rather than imported as module-level objects so nothing
    reaches for a global runtime — the eval harness and the app can each hold
    their own agent, and a test can build one over a fake client.
    """

    @tool(response_format="content_and_artifact", parse_docstring=True)
    def belge_ara(sorgu: str, adet: int = 3) -> tuple[str, dict]:
        """Yüklü yönetmelik, yönerge ve kılavuz belgelerinde arama yapar.

        Ders, sınav, not, kayıt, mezuniyet, burs, disiplin, ceza, etik gibi okul
        kurallarıyla ilgili HER soruda bu aracı kullan.

        Args:
            sorgu: Aranacak konu ya da sorunun kendisi, Türkçe.
            adet: Kaç belge parçası döndürülsün (1-4).
        """
        chunks = get_top_chunks(sorgu, foundry_client, k=max(1, min(int(adet or 3), 4)))
        return _render(chunks), _rag_artifact(chunks)

    @tool(response_format="content_and_artifact", parse_docstring=True)
    def madde_getir(madde: str) -> tuple[str, dict]:
        """Belirli bir maddeyi numarasıyla getirir, aramadan.

        Soruda "madde 54" gibi bir madde numarası geçiyorsa bunu kullan.

        Args:
            madde: Madde numarası, ör. "MADDE 54".
        """
        rows = store.get_chunks_by_section(madde, limit=3)
        if not rows:
            return (
                f"'{madde}' başlıklı bir bölüm bulunamadı. "
                "belge_ara aracıyla konu bazlı aramayı dene."
            ), {"kind": "belge", "chunks": []}
        # A section lookup carries no similarity score. Marking it None rather
        # than 0.0 keeps the citation panel from drawing a "irrelevant" bar next
        # to a passage that was fetched by name and is exactly the right one.
        chunks = [{**row, "score": None} for row in rows]
        return _render(chunks), _rag_artifact(chunks)

    @tool(response_format="content_and_artifact", parse_docstring=True)
    def genel_cevap(konu: str) -> tuple[str, dict]:  # noqa: ARG001 - the model's own label
        """Belge araması gerektirmeyen sorular için kullanılır.

        Selamlaşma, teşekkür, "sen nesin", "neler yapabilirsin" gibi sohbet
        soruları ve asistanın kapsamıyla ilgili sorular buraya girer. Okul
        kurallarına dair bir soru için bunu KULLANMA.

        Args:
            konu: Sorunun ne hakkında olduğu, birkaç kelimeyle.
        """
        return scope_note(), {"kind": "genel", "chunks": []}

    return [belge_ara, madde_getir, genel_cevap]


def scope_note() -> str:
    """What the assistant covers and what it has read, as labelled data.

    Deliberately contains no instruction to the model. This text reaches the
    conversational prompt, and a sentence like "kullanıcıya kapsamını söyle"
    placed here comes back verbatim as the answer — this model continues any
    template it is shown (see `rag.graph.agent.GENERAL_SYSTEM_PROMPT`).
    """
    docs = store.list_documents()
    shelf = (
        "\n".join(f"- {d['source_name']}" for d in docs[:8])
        if docs else "- (henüz belge yüklenmemiş)"
    )
    return (
        "KAPSAM: üniversitenin yönetmelik ve yönergeleri — eğitim-öğretim ve sınav, "
        "öğrenci disiplin, burs, etik ilkeler.\n"
        f"YÜKLÜ BELGELER:\n{shelf}"
    )


#: The tool the graph falls back to when the model emits no call at all. Named
#: here so the fallback and the tool it invents cannot drift apart.
FALLBACK_TOOL = "belge_ara"
