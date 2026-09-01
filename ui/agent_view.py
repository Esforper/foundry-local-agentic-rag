"""What the agent did: the live ledger, and the tool calls it made.

Two things are shown and nothing else. The **ledger** is the graph's nodes,
lighting up as each one starts — on CPU inference the answer node alone can run
for half a minute, so a progress indicator is not decoration, it is the
difference between "working" and "frozen". The **tool calls** are the agent's
own record: which tool it reached for, with which query, what came back and what
that cost.

There is deliberately no route diagram and no strategy picker. Every question
now takes the same path; the only decision left is which tool the model calls,
and that is exactly what the tool log shows.
"""
from __future__ import annotations

import html

import streamlit as st

#: Graph node -> what it is doing, in the interface's voice.
_LABELS = {
    "select": "Araç seçiliyor",
    "tools": "Belgelerde aranıyor",
    "answer": "Cevap yazılıyor",
    "repair": "Yeniden üretiliyor",
    "verify": "Dayanak kontrolü",
}

#: The path a question normally takes. `repair` is not here because it only runs
#: when a generation collapses — it is inserted into the ledger if it happens.
STEPS = ["select", "tools", "answer", "verify"]

#: How a tool call is introduced in the log. The verb matters more than the
#: function name for someone reading this for the first time.
_TOOL_VERB = {
    "belge_ara": "belgelerde arama",
    "madde_getir": "madde çağrısı",
    "genel_cevap": "belgesiz cevap",
}


def _esc(text) -> str:
    return html.escape(str(text))


def _ledger_html(steps: list[str], active: str | None, done: set[str]) -> str:
    cells = []
    for i, key in enumerate(steps, 1):
        state = "done" if key in done else ("active" if key == active else "")
        cells.append(
            f'<div class="dp-step {state}"><span class="dp-step-no">{i:02d}</span>'
            f'{_esc(_LABELS.get(key, key))}</div>'
        )
    return f'<div class="dp-ledger">{"".join(cells)}</div>'


class LiveAgentSteps:
    """Drives an st.status container + the ledger from the agent's node events."""

    def __init__(self) -> None:
        # The ledger lives outside the status, not inside it. Streamlit marks an
        # expander's body `inert` while the script that owns it is still running,
        # and an inert body is exactly the moment this thing exists to fill: the
        # ledger rendered, correctly, and stayed invisible for the whole wait.
        self._slot = st.empty()
        self._status = st.status("Ajan çalışıyor…", expanded=True)
        self._steps = list(STEPS)
        self._done: set[str] = set()
        self._active: str | None = None
        self._tools: list[dict] = []
        self._render()

    def begin(self, node: str) -> None:
        if node not in _LABELS:
            return
        if node not in self._steps:
            # `repair` only appears when a generation collapsed. Showing it in
            # the ledger is how the user finds out that happened.
            self._steps.insert(max(len(self._steps) - 1, 0), node)
        self._active = node
        self._status.update(label=f"{_LABELS[node]}…")
        self._render()

    def done(self, node: str) -> None:
        if node not in _LABELS:
            return
        self._done.add(node)
        if self._active == node:
            self._active = None
        self._render()

    def finish(self, elapsed: float | None = None) -> None:
        # Cleared rather than left standing: the ledger answers "is it working",
        # and once the answer is on the page that question is gone. A replayed
        # conversation shows no ledger either, so this keeps the two identical.
        self._slot.empty()
        label = "Tamamlandı" if elapsed is None else f"Tamamlandı · {elapsed:.1f} sn"
        self._status.update(label=label, state="complete", expanded=False)

    def tool(self, call: dict) -> None:
        """Show a tool call the moment it returns.

        A search that took half a second and found three passages is the most
        reassuring thing that can appear while the model is still thinking — so
        it goes in the live panel, next to the step that produced it.
        """
        self._tools.append(call)
        self._render()

    def fail(self, message: str) -> None:
        self._slot.empty()
        self._status.update(label=message, state="error", expanded=True)

    def _render(self) -> None:
        lines = "".join(_live_tool_html(call) for call in self._tools)
        self._slot.markdown(
            _ledger_html(self._steps, self._active, self._done) + lines,
            unsafe_allow_html=True,
        )


def _live_tool_html(call: dict) -> str:
    """One tool call, as it appears in the live panel."""
    kind = "genel" if call.get("kind") == "genel" else "belge"
    hits = call.get("hits")
    found = f" · {hits} parça" if kind == "belge" and hits is not None else ""
    seconds = call.get("seconds")
    cost = f" · {seconds:.2f} sn" if isinstance(seconds, (int, float)) else ""
    return (
        f'<div class="dp-toolstrip">'
        f'<span class="dp-chip {kind}">{_esc(call["name"])}</span>'
        f'<span>{_esc(_args_text(call.get("args")))}{_esc(found)}{_esc(cost)}</span>'
        f"</div>"
    )


def _args_text(args: dict) -> str:
    return ", ".join(f"{key}={value!r}" for key, value in (args or {}).items()) or "—"


def tool_strip(tool_calls: list[dict]) -> None:
    """One line under the answer naming what the agent reached for.

    Always visible, unlike the full log: which tool ran is the single most
    useful fact about how an answer was produced, and burying it one click deep
    would make the agent look like a black box again.
    """
    if not tool_calls:
        return
    chips = []
    for call in tool_calls:
        kind = "genel" if call.get("kind") == "genel" else "belge"
        hits = call.get("hits")
        found = f" → {hits} parça" if kind == "belge" and hits is not None else ""
        label = call.get("note") or _TOOL_VERB.get(call["name"], "")
        chips.append(
            f'<span class="dp-chip {kind}">{_esc(call["name"])}</span>'
            f'<span>{_esc(label)}{_esc(found)}</span>'
        )
    st.markdown(f'<div class="dp-toolstrip">{"".join(chips)}</div>', unsafe_allow_html=True)


def render_tool_calls(tool_calls: list[dict]) -> None:
    """The full log: arguments, timing, and what each tool handed back."""
    if not tool_calls:
        return
    with st.expander(f"Araç çağrıları · {len(tool_calls)}"):
        st.caption(
            "Modelin kendi kararı: hangi aracı, hangi sorguyla çağırdı ve ne aldı. "
            "Araçlar LangChain, akış LangGraph üzerinde yürütülür."
        )
        for i, call in enumerate(tool_calls, 1):
            seconds = call.get("seconds")
            cost = f"{seconds:.2f} sn" if isinstance(seconds, (int, float)) else ""
            note = call.get("note")
            note_html = f'<div class="dp-tool-note">{_esc(note)}</div>' if note else ""
            st.markdown(
                f'<div class="dp-tool">'
                f'<div class="dp-tool-head">'
                f'<span>{i:02d}</span>'
                f'<span class="dp-tool-name">{_esc(call["name"])}</span>'
                f'<span class="dp-tool-args">({_esc(_args_text(call.get("args")))})</span>'
                f'<span class="dp-tool-cost">{_esc(cost)}</span>'
                f"</div>"
                f"{note_html}"
                f'<div class="dp-tool-result">{_esc(call.get("preview", ""))}</div>'
                f"</div>",
                unsafe_allow_html=True,
            )
