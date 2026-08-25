"""Planner agent: breaks a user question into answerable sub-questions."""
from __future__ import annotations

from ..config import MAX_SUBQUESTIONS, PLANNER_MAX_TOKENS
from .base import Agent, extract_json_array


class PlannerAgent(Agent):
    name = "Planlayıcı"
    system_prompt = (
        "Sen bir üniversite öğrenci disiplin süreçleri asistanının PLANLAYICI ajanısın. "
        "Karmaşık bir soruyu, cevaplamak için gereken daha küçük ve net alt-sorulara bölersin. "
        "Yalnızca istenen formatta çıktı verirsin; fazladan açıklama yazmazsın."
    )

    def plan(self, question: str) -> list[str]:
        user = (
            f'Kullanıcının sorusu:\n"{question}"\n\n'
            f"Bu soruyu cevaplamak için gereken alt-soruları çıkar. Soru zaten basitse tek bir "
            f"alt-soru yeterlidir. En fazla {MAX_SUBQUESTIONS} alt-soru üret.\n"
            f'SADECE bir JSON dizisi döndür, örn: ["alt-soru 1", "alt-soru 2"].'
        )
        subs = [
            s.strip()
            for s in extract_json_array(self._chat(user, max_tokens=PLANNER_MAX_TOKENS))
            if isinstance(s, str) and s.strip()
        ]
        return subs[:MAX_SUBQUESTIONS] if subs else [question]
