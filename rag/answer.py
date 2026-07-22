"""Answer a user question using retrieved context (the 'G' in RAG)."""
from __future__ import annotations

from .config import TOP_K
from .retrieve import get_top_chunks

SYSTEM_PROMPT = """Sen bir üniversitenin öğrenci disiplin süreçleri konusunda yardımcı olan bir asistansın.

Kurallar:
- YALNIZCA sana verilen "BAĞLAM" bölümündeki bilgilere dayanarak cevap ver.
- Bağlamda cevap yoksa "Bu konuda elimdeki belgelerde yeterli bilgi bulunmuyor." de. Asla bilgi uydurma.
- Cevabını Türkçe, açık ve anlaşılır ver.
- Hangi belgeye/maddeye dayandığını cevabın içinde belirt.
- Cevabının en sonuna şu notu ekle: "Not: Bu bilgilendirme amaçlıdır, resmî bir görüş değildir."
"""

_CONTEXT_ITEM = "[Kaynak: {source}]\n{text}"


def _build_context(chunks: list[dict]) -> str:
    return "\n\n---\n\n".join(
        _CONTEXT_ITEM.format(source=c["source_name"], text=c["text"]) for c in chunks
    )


def answer_query(question: str, foundry_client, k: int = TOP_K) -> dict:
    """Retrieve context and generate a grounded answer.

    Returns {"answer": str, "sources": list[dict]}.
    """
    chunks = get_top_chunks(question, foundry_client, k=k)
    if not chunks:
        return {
            "answer": (
                "Henüz yüklenmiş bir belge yok ya da ilgili bilgi bulunamadı. "
                "Lütfen önce 'Belgeler' sekmesinden belge yükleyin."
            ),
            "sources": [],
        }

    context = _build_context(chunks)
    user_prompt = f"BAĞLAM:\n{context}\n\nSORU: {question}\n\nCevap:"
    answer = foundry_client.chat(SYSTEM_PROMPT, user_prompt)

    sources = [
        {"source_name": c["source_name"], "score": c["score"], "text": c["text"]}
        for c in chunks
    ]
    return {"answer": answer, "sources": sources}
