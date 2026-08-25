"""Tool-using agent: the model decides what to look up, then answers from it.

How this differs from the pipeline
----------------------------------
`Orchestrator`'s deep route decomposes a question *for* the model and hands it
the results. Here the model drives: it is given three tools (see `tools.py`) and
chooses which to call, with what query, and whether one round of evidence was
enough. That is the ReAct loop — reason, act, observe, repeat.

The cost model shapes the design
--------------------------------
Every round re-sends the entire conversation so far, and prefill is the dominant
cost on CPU (measured at ~63 characters/second for qwen3-1.7b). So a round is not
a free retry: it is a linear latency multiplier. `MAX_TOOL_ROUNDS` is therefore a
hard budget; when it runs out the loop ends and the answer is written separately.

Two turns, two prompts
----------------------
Selecting a tool and writing prose are different jobs, and giving one prompt both
of them broke here: asked to answer while still holding the tool instructions, a
1.7B model replied with the instruction list itself. So the loop's prompt only
picks tools, and `_compose` writes the final answer under `rag.answer`'s prompt —
the same one the simple route uses, and the one the grounding check is tuned for.

Grounding is enforced outside the loop, not requested inside it: whatever the
agent writes is checked against the passages it actually retrieved
(`rag.agents.verifier`), so a model that ignores its tools cannot pass silently.
"""
from __future__ import annotations

import json
import re

from ..answer import _prompt_pair as answer_prompt_pair
from ..config import MAX_TOOL_ROUNDS
from .tools import TOOL_SCHEMAS, ToolBox

# This prompt has exactly one job: pick the next tool call. It says nothing about
# how to write an answer, because this turn never writes one — `_compose` does,
# under the plain answer prompt. Keeping it this short matters twice over: prefill
# is paid on every round, and there is almost nothing here for a small model to
# echo back as prose.
SYSTEM_PROMPT = """Yönetmelik belgelerinde arama yapan bir asistansın.

Görevin: kullanıcının sorusuna karşılık gelen aramayı yapmak. Kendi bilginle
cevaplama — her zaman bir araç çağır.

- Soruda madde numarası geçiyorsa (ör. "madde 54") → `madde_getir`
- Diğer her durumda → `belge_ara`

Gelen sonuç soruyu karşılamıyorsa farklı bir sorguyla bir kez daha ara.
"""

#: The tool-selection turn only has to emit a function call, so it gets a small
#: budget. When the model ignores the tools and starts writing prose instead,
#: this is what stops it burning a full answer's worth of decoding time.
_TOOL_TURN_MAX_TOKENS = 200

_NO_ANSWER = "Bu konuda elimdeki belgelerde yeterli bilgi bulunmuyor."

#: A tool call the model wrote as prose instead of emitting structurally.
_TEXT_TOOL_CALL = re.compile(r'\{\s*"name"\s*:\s*"(\w+)"\s*,\s*"arguments"\s*:\s*(\{.*?\})\s*\}', re.S)


def _tool_call_in_text(content: str | None) -> tuple[str, str] | None:
    """Recover a (name, arguments-json) pair the model printed as text.

    qwen3-1.7b intermittently answers with the literal JSON of the call it meant
    to make. Without this the loop reads "no tool call" and the raw JSON becomes
    the user-facing answer — which is exactly what happened before this existed.
    """
    if not content:
        return None
    match = _TEXT_TOOL_CALL.search(content)
    if not match:
        return None
    name, arguments = match.group(1), match.group(2)
    try:
        json.loads(arguments)
    except json.JSONDecodeError:
        return None
    return name, arguments


class ReactAgent:
    """Runs the tool-calling loop and returns the answer plus a trace of the calls."""

    name = "Araç Kullanan Ajan"

    def __init__(self, foundry_client, max_rounds: int = MAX_TOOL_ROUNDS):
        self.fc = foundry_client
        self.max_rounds = max_rounds

    def answer(self, question: str, on_step=None, hint: str | None = None) -> dict:
        """Answer `question` by calling tools. `on_step(name)` reports progress."""
        def step(name: str) -> None:
            if on_step is not None:
                on_step(name)

        box = ToolBox(self.fc)
        user = question if not hint else f"{question}\n\n(İpucu: {hint})"
        messages: list[dict] = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user},
        ]

        rounds_used = 0
        for _ in range(self.max_rounds):
            step("tool")
            message = self.fc.chat_with_tools(
                messages, tools=TOOL_SCHEMAS, max_tokens=_TOOL_TURN_MAX_TOKENS
            )
            tool_calls = getattr(message, "tool_calls", None) or []
            if not tool_calls:
                # Small models sometimes *print* the call instead of emitting it
                # in the tool_calls field. Recovering it here is the difference
                # between another round of evidence and handing the user raw JSON.
                if recovered := _tool_call_in_text(message.content):
                    box.run(*recovered)
                    rounds_used += 1
                break

            rounds_used += 1
            # The assistant turn must be echoed back verbatim before its results,
            # otherwise the tool messages have no call to attach to.
            messages.append({
                "role": "assistant",
                "content": message.content or "",
                "tool_calls": [
                    {
                        "id": call.id,
                        "type": "function",
                        "function": {
                            "name": call.function.name,
                            "arguments": call.function.arguments,
                        },
                    }
                    for call in tool_calls
                ],
            })
            step("observe")
            for call in tool_calls:
                messages.append({
                    "role": "tool",
                    "tool_call_id": call.id,
                    "content": box.run(call.function.name, call.function.arguments),
                })

        # Tool budget spent. Write the answer in a *separate* turn, from the plain
        # grounded-answer prompt rather than the tool-selection one.
        #
        # This is not tidiness. Asked to produce prose while still holding the
        # tool prompt — "KURAL 1 — … Araç sonucu geldikten sonra: - Bilgi
        # yeterliyse cevabı yaz." — a 1.7B model answered with the rule list
        # itself. Separating "decide what to fetch" from "write the answer" gives
        # each turn one job and one prompt shaped for it.
        step("answer")
        return self._compose(question, box, rounds_used)

    def _compose(self, question: str, box: ToolBox, rounds: int) -> dict:
        """Final answer from whatever the tools retrieved."""
        chunks = list(box.chunks_seen.values())
        if not chunks:
            return {"answer": _NO_ANSWER, "sources": [], "tool_calls": box.calls,
                    "rounds": rounds}
        answer = self.fc.chat(*answer_prompt_pair(question, chunks))
        return {
            "answer": answer.strip() or _NO_ANSWER,
            "sources": box.citations(),
            "tool_calls": box.calls,
            "rounds": rounds,
        }
