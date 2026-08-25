"""Tools the agent may call, in OpenAI function-calling form.

This is what separates *agentic* RAG from a fixed pipeline. In the pipeline the
program decides what to retrieve and the model only writes prose. Here the model
decides: it can search in its own words, notice that the result cites `MADDE 54`,
and fetch that article by name in the next round.

Three tools, deliberately few. Every extra tool lengthens the system prompt, and
on CPU inference the prompt is paid for on every single round (see `rag.config`).

Each tool returns text that is already trimmed to `TOOL_RESULT_CHARS`, because
whatever a tool returns is appended to the conversation and re-read by the model
on the next round — an unbounded tool result is an unbounded latency bill.
"""
from __future__ import annotations

import json

from .. import store
from ..config import TOOL_RESULT_CHARS
from ..retrieve import get_top_chunks

#: Tool schemas advertised to the model. Descriptions are in Turkish because the
#: whole conversation is, and a small model follows same-language instructions
#: noticeably more reliably.
TOOL_SCHEMAS = [
    {
        "type": "function",
        "function": {
            "name": "belge_ara",
            "description": (
                "Yüklü yönetmelik/kılavuz belgelerinde anlamsal arama yapar ve en "
                "ilgili metin parçalarını döndürür. Bir konu hakkında bilgi bulmak "
                "için bunu kullan."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "sorgu": {
                        "type": "string",
                        "description": "Aranacak konu ya da soru, Türkçe.",
                    },
                    "adet": {
                        "type": "integer",
                        "description": "Kaç parça döndürülsün (1-4). Varsayılan 3.",
                    },
                },
                "required": ["sorgu"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "madde_getir",
            "description": (
                "Belirli bir maddeyi numarasıyla getirir (ör. 'MADDE 54'). Bir "
                "maddenin tam metnini görmen gerektiğinde aramak yerine bunu kullan."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "madde": {
                        "type": "string",
                        "description": "Madde numarası ya da başlığı, ör. 'MADDE 54'.",
                    }
                },
                "required": ["madde"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "belgeleri_listele",
            "description": (
                "Sistemde yüklü belgelerin adlarını listeler. Hangi konuların "
                "kapsandığını anlamak için kullan."
            ),
            "parameters": {"type": "object", "properties": {}},
        },
    },
]


def _render(chunks: list[dict], budget: int = TOOL_RESULT_CHARS) -> str:
    """Format chunks as a tool result, capped so the next round stays affordable."""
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


class ToolBox:
    """Executes tool calls and records them so the UI can show what the agent did."""

    def __init__(self, foundry_client):
        self.fc = foundry_client
        self.calls: list[dict] = []   # {name, args, summary, chunks}
        self.chunks_seen: dict[int, dict] = {}   # chunk id -> chunk, for citations

    # --- individual tools ---
    def belge_ara(self, sorgu: str, adet: int = 3) -> str:
        chunks = get_top_chunks(sorgu, self.fc, k=max(1, min(int(adet or 3), 4)))
        self._remember(chunks)
        return _render(chunks)

    def madde_getir(self, madde: str) -> str:
        rows = store.get_chunks_by_section(madde, limit=3)
        if not rows:
            return (
                f"'{madde}' başlıklı bir bölüm bulunamadı. "
                "belge_ara aracıyla konu bazlı aramayı dene."
            )
        # Section lookups carry no similarity score; mark them so the citation
        # panel does not render a meaningless 0.00 relevance bar.
        chunks = [{**r, "score": None} for r in rows]
        self._remember(chunks)
        return _render(chunks)

    def belgeleri_listele(self) -> str:
        docs = store.list_documents()
        if not docs:
            return "Yüklü belge yok."
        return "\n".join(f"- {d['source_name']} ({d['chunk_count']} parça)" for d in docs)

    # --- dispatch ---
    def run(self, name: str, arguments: str) -> str:
        """Execute one tool call. Never raises — the model must see the failure."""
        try:
            args = json.loads(arguments) if arguments else {}
        except json.JSONDecodeError:
            args = {}

        handler = {
            "belge_ara": self.belge_ara,
            "madde_getir": self.madde_getir,
            "belgeleri_listele": self.belgeleri_listele,
        }.get(name)

        if handler is None:
            result = f"Bilinmeyen araç: {name}"
        else:
            try:
                result = handler(**args)
            except TypeError as exc:
                # Wrong/missing arguments from the model: tell it, don't crash.
                result = f"Araç çağrısı hatalı ({exc}). Parametreleri kontrol et."
            except Exception as exc:  # noqa: BLE001 - surfaced to the model as text
                result = f"Araç çalıştırılamadı: {type(exc).__name__}: {exc}"

        self.calls.append({"name": name, "args": args, "result": result})
        return result

    def _remember(self, chunks: list[dict]) -> None:
        for chunk in chunks:
            self.chunks_seen.setdefault(chunk["id"], chunk)

    def citations(self) -> list[dict]:
        """Everything the agent actually looked at, best-scoring first."""
        return sorted(
            (
                {
                    "source_name": c["source_name"],
                    "section": c.get("section"),
                    "score": c.get("score"),
                    "text": c["text"],
                }
                for c in self.chunks_seen.values()
            ),
            key=lambda c: (c["score"] is not None, c["score"] or 0),
            reverse=True,
        )
