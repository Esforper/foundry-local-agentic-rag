"""Synthesizer agent: writes the final grounded answer from per-sub-question context."""
from __future__ import annotations

from ..config import MAX_CONTEXT_CHARS
from .base import Agent


class SynthesizerAgent(Agent):
    name = "Sentezleyici"
    system_prompt = (
        "Sen bir üniversite öğrenci disiplin süreçleri asistanısın. "
        "Bir soru, o sorunun parçalarına ait alt-sorular ve her biri için bulunmuş "
        "belge parçaları verilecek. Görevin bunları tek, bütünlüklü bir cevaba dönüştürmek.\n"
        "Kurallar:\n"
        "- YALNIZCA verilen belge parçalarını kullan; olmayan bilgiyi uydurma.\n"
        "- Karşılığı bulunmayan kısımlar için bilgi bulunmadığını açıkça belirt.\n"
        "- Doğrudan cevabı yaz. Soruyu, alt-soruları, belge parçalarını ya da "
        "başlıkları TEKRARLAMA; sana verilen düzeni çıktı şablonu olarak kullanma.\n"
        "- Türkçe, açık ve öz yaz; gerekirse maddeler hâlinde.\n"
        "- Hangi belgeye/maddeye dayandığını belirt.\n"
        '- En sona şu notu ekle: "Not: Bu bilgilendirme amaçlıdır, resmî bir görüş değildir."'
    )

    def _context(self, per_sub: list[dict], budget: int) -> str:
        """Group retrieved passages under their sub-question, within `budget` chars.

        The budget is shared across sub-questions rather than applied per group,
        so one sub-question with long passages cannot push the total past the
        latency ceiling — see `rag.config` on why characters are the currency here.
        """
        seen: set[int] = set()
        blocks: list[str] = []
        used = 0
        for item in per_sub:
            # Plain "- " labels rather than markdown headings: a small model
            # shown "### Alt-soru:" answers with "### ALT-SORU:" of its own.
            lines = [f"- Alt-soru: {item['sub_question']}"]
            body_added = False
            for chunk in item["chunks"]:
                # The same passage often answers two sub-questions; sending it
                # twice would pay its prefill cost twice for no extra evidence.
                if chunk["id"] in seen:
                    continue
                label = chunk["source_name"]
                if section := chunk.get("section"):
                    label = f"{label} · {section}"
                entry = f"[Kaynak: {label}] {chunk['text']}"
                if used + len(entry) > budget and blocks:
                    break
                seen.add(chunk["id"])
                lines.append(entry)
                used += len(entry)
                body_added = True
            if not body_added:
                lines.append("(Bu alt-soru için yeni bir içerik bulunamadı.)")
            blocks.append("\n".join(lines))
        return "\n\n".join(blocks)

    def _user_prompt(self, question: str, per_sub: list[dict], budget: int) -> str:
        return (
            f"Soru: {question}\n\n"
            f"Alt-sorulara göre bulunan belge parçaları:\n"
            f"<<<\n{self._context(per_sub, budget)}\n>>>\n\n"
            f"Bu parçalara dayanarak soruyu tek bir bütünlüklü cevapla yanıtla."
        )

    def synthesize(self, question: str, per_sub: list[dict],
                   budget: int = MAX_CONTEXT_CHARS) -> str:
        return self._chat(self._user_prompt(question, per_sub, budget))

    def synthesize_stream(self, question: str, per_sub: list[dict],
                          budget: int = MAX_CONTEXT_CHARS):
        """Token-by-token variant. Same prompt, same decoding — only the delivery
        differs, which matters when the answer takes tens of seconds to write."""
        return self.fc.chat_stream(
            self.system_prompt, self._user_prompt(question, per_sub, budget)
        )
