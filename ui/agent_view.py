"""Agent visualization: the pipeline stepper, route card and tool trace.

The stepper is the signature element, and it is route-aware: the whole point of
the router is that different questions run different pipelines, so drawing a
fixed four-step diagram would misrepresent what actually happened. Each route
declares its own steps and only those are drawn.

It is driven live via the orchestrator's `on_step` callback and re-rendered
statically when chat history is replayed.
"""
from __future__ import annotations

import html

import streamlit as st

# Steps a route can go through, in display order.
_LABELS = {
    "route": ("🧭", "Yönlendir"),
    "plan": ("🗂️", "Planla"),
    "retrieve": ("🔍", "Getir"),
    "synthesize": ("✍️", "Sentezle"),
    "tool": ("🛠️", "Araç Seç"),
    "observe": ("👁️", "Gözlemle"),
    "answer": ("💬", "Cevapla"),
    "verify": ("✅", "Doğrula"),
}

#: Which steps each route draws. The router always runs; the rest depends on it.
ROUTE_STEPS = {
    "reddet": ["route"],
    "basit": ["route", "answer", "verify"],
    "derin": ["route", "plan", "retrieve", "synthesize", "verify"],
    "arac": ["route", "tool", "observe", "answer", "verify"],
}

ROUTE_META = {
    "reddet": ("🚫", "Reddet", "Alan dışı ya da boş soru — modele hiç gidilmedi."),
    "basit": ("⚡", "Basit RAG", "Tek adımda getir-cevapla."),
    "derin": ("🧠", "Derin (çok ajanlı)", "Alt-sorulara böl, ayrı ayrı ara, sentezle."),
    "arac": ("🛠️", "Araç kullanan ajan", "Model kendi aramasını yapar."),
}


def _esc(text) -> str:
    return html.escape(str(text))


def _stepper_html(steps: list[str], active: str | None, completed: set[str]) -> str:
    cells: list[str] = []
    for i, key in enumerate(steps):
        if i > 0:
            rail_done = "done" if steps[i - 1] in completed else ""
            cells.append(f'<div class="dp-rail {rail_done}"></div>')
        icon, label = _LABELS.get(key, ("•", key))
        cls = "done" if key in completed else ("active" if key == active else "")
        cells.append(
            f'<div class="dp-node {cls}"><div class="dp-dot">{icon}</div>'
            f'<div class="dp-label">{label}</div></div>'
        )
    return '<div class="dp-steps">' + "".join(cells) + "</div>"


def render_stepper_static(mode: str = "basit") -> None:
    """The route's pipeline with every step complete (used when replaying history)."""
    steps = ROUTE_STEPS.get(mode, ROUTE_STEPS["basit"])
    st.markdown(_stepper_html(steps, None, set(steps)), unsafe_allow_html=True)


class LiveAgentSteps:
    """Drives an st.status container + live stepper from orchestrator callbacks.

    The route is unknown until the router has run, so the stepper starts with
    every possible step greyed out and narrows to the chosen route's steps as
    soon as `set_route` is called.
    """

    def __init__(self) -> None:
        self._status = st.status("Ajanlar çalışıyor…", expanded=True)
        self._placeholder = self._status.empty()
        self._steps = ["route", "answer", "verify"]
        self._completed: set[str] = set()
        self._active: str | None = None
        self._render()

    def set_route(self, mode: str) -> None:
        self._steps = ROUTE_STEPS.get(mode, self._steps)
        self._render()

    def start(self, key: str) -> None:
        if key not in _LABELS:
            return
        if key not in self._steps:
            self._steps.insert(max(len(self._steps) - 1, 0), key)
        if self._active:
            self._completed.add(self._active)
        self._active = key
        icon, label = _LABELS[key]
        self._status.update(label=f"{icon} {label}…")
        self._render()

    def finish(self, elapsed: float | None = None) -> None:
        if self._active:
            self._completed.add(self._active)
            self._active = None
        self._render()
        label = "Tamamlandı" if elapsed is None else f"Tamamlandı · {elapsed:.1f} sn"
        self._status.update(label=label, state="complete", expanded=False)

    def _render(self) -> None:
        self._placeholder.markdown(
            _stepper_html(self._steps, self._active, self._completed), unsafe_allow_html=True
        )


def render_route_card(route: dict | None) -> None:
    """Why this question took the pipeline it took — the router made a decision,
    so it owes the user an explanation."""
    if not route:
        return
    mode = route.get("mode", "basit")
    icon, title, subtitle = ROUTE_META.get(mode, ("•", mode, ""))
    reason = _esc(route.get("reason", "")) or subtitle
    signals = route.get("signals") or {}
    chips = "".join(
        f'<span class="dp-pill neutral">{_esc(k)}: {_esc(v)}</span>'
        for k, v in signals.items()
    )
    st.markdown(
        f"""<div class="dp-route">
              <div class="dp-route-head">
                <span class="dp-route-icon">{icon}</span>
                <span class="dp-route-title">Yönlendirici ajan → {_esc(title)}</span>
              </div>
              <div class="dp-route-reason">{reason}</div>
              <div class="dp-route-signals">{chips}</div>
            </div>""",
        unsafe_allow_html=True,
    )


def render_tool_calls(tool_calls: list[dict]) -> None:
    """What the agent chose to look up, and what came back."""
    if not tool_calls:
        return
    with st.expander(f"🛠️ Ajanın yaptığı araç çağrıları ({len(tool_calls)})"):
        for i, call in enumerate(tool_calls, 1):
            args = call.get("args") or {}
            pretty = ", ".join(f"{k}={v!r}" for k, v in args.items()) or "—"
            st.markdown(
                f'<div class="dp-tool">'
                f'<div class="dp-tool-name">{i}. <code>{_esc(call["name"])}</code>'
                f'<span class="dp-tool-args">({_esc(pretty)})</span></div>'
                f'<div class="dp-tool-result">{_esc(call.get("preview", ""))}</div>'
                f"</div>",
                unsafe_allow_html=True,
            )


def render_agent_trace(trace: dict) -> None:
    """Sub-questions and the sources found per sub-question (deep route only)."""
    if not trace or not trace.get("sub_questions"):
        return
    with st.expander("🧠 Ajan adımları (alt-sorular ve kaynaklar)"):
        st.markdown("**Planlayıcı ajan — alt-sorular**")
        for i, sub in enumerate(trace.get("sub_questions", []), 1):
            st.markdown(f"{i}. {_esc(sub)}")
        st.markdown("**Getirici ajan — alt-soru başına kaynaklar**")
        for item in trace.get("per_sub", []):
            sources = ", ".join(
                f"{_esc(s['source_name'])} ({s['score']:.2f})" for s in item["sources"]
            ) or "—"
            st.markdown(
                f'<div class="dp-subq"><div class="dp-subq-q">{_esc(item["sub_question"])}</div>'
                f'<div class="dp-subq-src">→ {sources}</div></div>',
                unsafe_allow_html=True,
            )
