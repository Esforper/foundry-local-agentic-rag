"""Answer a user question using retrieved context (the 'G' in RAG)."""
from __future__ import annotations

from .config import MAX_CONTEXT_CHARS, MIN_RELEVANCE, TOP_K
from .retrieve import best_score, get_top_chunks

#: Role and rules. The retrieved passages are appended to this (see
#: `build_system_prompt`) so that the *user* turn is nothing but the question.
#:
#: Why the split: a 1.7B model continues whatever structure it is shown. Given a
#: user turn built from labels and delimiters — "Soru: … İlgili belge parçaları:
#: <<< … >>>" — it answered by reproducing that scaffolding verbatim, question
#: and passages included. With the context in the system message the last thing
#: the model sees is a bare question, and the only natural continuation is an
#: answer.
_ROLE_AND_RULES = """Sen bir üniversitenin yönetmelik ve yönergeleri konusunda yardımcı olan bir asistansın.
Kapsamın: eğitim-öğretim ve sınav yönetmelikleri, öğrenci disiplin süreçleri, burs yönergesi,
etik ilkeler ve sınav gözetim kuralları.

Kurallar:
- YALNIZCA aşağıdaki KAYNAK METİNLERE dayanarak cevap ver. Asla bilgi uydurma.
- Kaynaklarda cevap yoksa yalnızca şunu yaz: "Bu konuda elimdeki belgelerde yeterli bilgi bulunmuyor."
- Doğrudan cevabı yaz. Soruyu ya da kaynak metinleri TEKRARLAMA.
- Aynı maddeyi ya da cümleyi birden fazla kez yazma. Her madde farklı bir bilgi vermeli.
- ÇOK kısa tut: en fazla 3 cümle. Tek bir cevap yaz, seçenek sıralama.
- Sorunun cevabını İLK cümlede ver.
- Türkçe ve açık yaz. Hangi belgeye/maddeye dayandığını belirt.
- En sona şu notu ekle: "Not: Bu bilgilendirme amaçlıdır, resmî bir görüş değildir."
"""

#: Kept as a module-level name because the plan-conformance test and the ReAct
#: agent both refer to "the answer prompt"; it is the rules half of it.
SYSTEM_PROMPT = _ROLE_AND_RULES


# --- Shared refusal messages (the orchestrator returns these too) ----------
NO_DOCS = (
    "Henüz yüklenmiş bir belge yok ya da ilgili bilgi bulunamadı. "
    "Lütfen önce 'Belgeler' sekmesinden belge yükleyin."
)

# Chunks were retrieved but none is similar enough to be trusted as context —
# refuse instead of answering an out-of-domain question from weakly related text.
NO_RELEVANT = "Bu konuda elimdeki belgelerde yeterli bilgi bulunmuyor."


def build_context(chunks: list[dict], budget: int = MAX_CONTEXT_CHARS) -> str:
    """Render retrieved chunks as prompt context, capped at `budget` characters.

    The cap is a latency control, not a formatting detail: prefill dominates
    response time on CPU, so the number of characters here is roughly
    proportional to how long the user waits (see `rag.config`). Chunks are taken
    in rank order and the first one that would overflow ends the context, so the
    budget never truncates a passage mid-sentence.
    """
    parts: list[str] = []
    used = 0
    for chunk in chunks:
        label = chunk["source_name"]
        if section := chunk.get("section"):
            label = f"{label} · {section}"
        item = f"[Kaynak: {label}]\n{chunk['text']}"
        if parts and used + len(item) > budget:
            break
        parts.append(item)
        used += len(item)
    return "\n\n---\n\n".join(parts)


def build_system_prompt(chunks: list[dict], budget: int = MAX_CONTEXT_CHARS) -> str:
    """Rules plus the retrieved passages — everything except the question."""
    return prompt_with_context(build_context(chunks, budget))


def prompt_with_context(context: str) -> str:
    """Rules plus context the caller has already chosen.

    `rag.focus` uses this to hand the model two or three *sentences* rather than
    two or three passages: the same prompt over a fraction of the material.
    """
    return f"{_ROLE_AND_RULES}\nKAYNAK METİNLER:\n{context}"


def _sources_of(chunks: list[dict]) -> list[dict]:
    return [
        {
            "source_name": c["source_name"],
            "section": c.get("section"),
            "score": c["score"],
            "text": c["text"],
        }
        for c in chunks
    ]


def _prompt_pair(question: str, chunks: list[dict]) -> tuple[str, str]:
    """(system, user) for a grounded answer. The user turn is only the question."""
    return build_system_prompt(chunks), question.strip()


def _refusal(chunks: list[dict]) -> dict | None:
    """The gate: no documents at all, or nothing similar enough to trust."""
    if not chunks:
        return {"answer": NO_DOCS, "sources": []}
    if best_score(chunks) < MIN_RELEVANCE:
        return {"answer": NO_RELEVANT, "sources": []}
    return None


def answer_query(question: str, foundry_client, k: int = TOP_K) -> dict:
    """Retrieve context and generate a grounded answer.

    Returns {"answer": str, "sources": list[dict]}.
    """
    chunks = get_top_chunks(question, foundry_client, k=k)
    if refusal := _refusal(chunks):
        return refusal

    answer = foundry_client.chat(*_prompt_pair(question, chunks))
    return {"answer": answer, "sources": _sources_of(chunks)}


def answer_query_stream(question: str, foundry_client, k: int = TOP_K):
    """Streaming variant for the UI.

    Returns (token_iterator, sources). The iterator yields answer text deltas
    (feed it to st.write_stream); sources are returned up front so the caller
    can render citations after the stream completes.
    """
    chunks = get_top_chunks(question, foundry_client, k=k)
    if refusal := _refusal(chunks):
        return iter([refusal["answer"]]), []

    gen = foundry_client.chat_stream(*_prompt_pair(question, chunks))
    return gen, _sources_of(chunks)
