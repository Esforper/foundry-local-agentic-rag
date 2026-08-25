"""Router agent: decides *how* a question should be answered, before any model runs.

Why a router
------------
The previous pipeline ran the same four LLM calls for every question. On CPU
inference that is the difference between a 30-second answer and a five-minute
one — and for "Kopya cezası nedir?" the extra three calls buy nothing.

This agent is the piece that makes the system genuinely adaptive rather than a
fixed workflow: it inspects the question and the retrieval result and picks one
of four routes. It is also the cheapest agent in the system — it makes **no LLM
call at all**. Its only cost is one embedding of the query, which every route
needs anyway, so the routing decision is effectively free and its result is
handed to the chosen route instead of being recomputed.

Routes
------
``reddet``  : empty input, or nothing retrieved clears the relevance gate.
``basit``   : one focused question, context from one or two documents.
``derin``   : a compound question, or evidence spread across several documents.
``arac``    : the question names a specific article the agent should look up.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from ..config import MIN_RELEVANCE, TOP_K
from ..retrieve import best_score, get_top_chunks

# "madde 54", "54. madde", "md. 7" — a question that cites an article wants that
# article, not whatever happens to be nearest in embedding space.
_ARTICLE_REF = re.compile(r"\b(?:madde|md\.?)\s*(\d{1,3})\b|\b(\d{1,3})\s*[.']?\s*madde\b", re.I)

# Signals that a question carries more than one information need.
_CONJUNCTIONS = ("ve ", " ile ", "hem ", "ayrıca", "bunun yanında", "ek olarak")
_COMPARISONS = ("fark", "karşılaştır", "arasında", "hangisi", "yerine")

# Matched on word boundaries: "mi" as a bare substring also fires inside
# "verilmiş" and "kimin", which would make almost every question look compound.
_INTERROGATIVE = re.compile(
    r"\b(?:ne|nedir|nelerdir|nasıl|neden|niçin|kaç|hangi|kim|nerede|"
    r"mı|mi|mu|mü)\b",
    re.IGNORECASE,
)

#: A question this long is almost always compound in this domain.
_LONG_QUESTION_WORDS = 14
#: Evidence drawn from at least this many documents means the answer must merge
#: them. It only fires when every retrieved passage comes from a different file,
#: which at top-k 3 means all three — deliberately strict, because two passages
#: from one document and one from another is the normal shape of a question the
#: simple route already answers in a single pass.
_MULTI_DOC_THRESHOLD = 3


@dataclass
class Route:
    """The routing decision, plus the retrieval work already done for it."""

    mode: str                       # "reddet" | "basit" | "derin" | "arac"
    reason: str                     # human-readable, shown in the UI trace
    chunks: list[dict] = field(default_factory=list)
    article_ref: str | None = None  # e.g. "MADDE 54" when the question cites one
    signals: dict = field(default_factory=dict)  # what drove the decision


def _interrogative_count(question: str) -> int:
    """How many distinct question words appear — a proxy for information needs."""
    return len({m.group(0).lower() for m in _INTERROGATIVE.finditer(question)})


def _compound_signals(question: str) -> dict:
    """Cheap syntactic evidence that the question has several parts."""
    low = f" {question.lower()} "
    words = question.split()
    return {
        "kelime_sayisi": len(words),
        "baglac": sum(1 for c in _CONJUNCTIONS if c in low),
        "karsilastirma": sum(1 for c in _COMPARISONS if c in low),
        "soru_kelimesi": _interrogative_count(question),
        "soru_isareti": question.count("?"),
    }


class RouterAgent:
    """Picks the answering strategy. Makes no LLM call — only one embedding."""

    name = "Yönlendirici"

    def __init__(self, foundry_client):
        self.fc = foundry_client

    def route(self, question: str, k: int = TOP_K) -> Route:
        if not question or not question.strip():
            return Route(mode="reddet", reason="Soru boş.")

        signals = _compound_signals(question)

        # One embedding, reused by whichever route runs next.
        chunks = get_top_chunks(question, self.fc, k=k)
        if not chunks:
            return Route(mode="reddet", reason="Dizinde hiç belge yok.", signals=signals)

        top = best_score(chunks)
        signals["en_iyi_benzerlik"] = round(top, 3)
        if top < MIN_RELEVANCE:
            return Route(
                mode="reddet",
                reason=f"En iyi benzerlik {top:.2f} < eşik {MIN_RELEVANCE:.2f} — alan dışı.",
                chunks=chunks,
                signals=signals,
            )

        documents = {c["source_name"] for c in chunks}
        signals["belge_sayisi"] = len(documents)

        # An explicit article reference is the one case where lookup beats search.
        if match := _ARTICLE_REF.search(question):
            number = match.group(1) or match.group(2)
            return Route(
                mode="arac",
                reason=f"Soru doğrudan MADDE {number}'e atıf yapıyor — araçla getirilecek.",
                chunks=chunks,
                article_ref=f"MADDE {number}",
                signals=signals,
            )

        if reason := self._needs_depth(signals):
            return Route(mode="derin", reason=reason, chunks=chunks, signals=signals)

        return Route(
            mode="basit",
            reason=f"Tek odaklı soru, benzerlik {top:.2f} — tek adımda cevaplanabilir.",
            chunks=chunks,
            signals=signals,
        )

    @staticmethod
    def _needs_depth(signals: dict) -> str | None:
        """Return why the question needs decomposition, or None if it doesn't."""
        if signals["karsilastirma"]:
            return "Soru bir karşılaştırma içeriyor — parçalara ayrılacak."
        if signals["soru_isareti"] > 1 or signals["soru_kelimesi"] > 2:
            return "Soru birden fazla bilgi talebi içeriyor — parçalara ayrılacak."
        if signals["baglac"] and signals["soru_kelimesi"] >= 2:
            # "... hangi ceza verilir VE savunma NASIL yapılır" is two questions
            # sharing one sentence; answering it in one retrieval loses half.
            return "Bağlaçla birleşmiş iki soru kelimesi — parçalara ayrılacak."
        if signals["baglac"] and signals["kelime_sayisi"] >= _LONG_QUESTION_WORDS:
            return "Uzun ve bağlaçlı soru — parçalara ayrılacak."
        # Scattered evidence on its own is not a reason to decompose: the simple
        # route already retrieves across every document, so a single focused
        # question gets all of it in one pass. Only when a *long* question also
        # draws on many documents is it likely to be several questions in one.
        if (signals["belge_sayisi"] >= _MULTI_DOC_THRESHOLD
                and signals["kelime_sayisi"] >= _LONG_QUESTION_WORDS):
            return (
                f"Uzun soru + kanıt {signals['belge_sayisi']} farklı belgeye yayılmış — "
                "parçalara ayrılacak."
            )
        return None
