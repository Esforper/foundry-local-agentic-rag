"""Chat history state + replay. Message schema:

    {"role": "user", "content": str}
    {"role": "assistant", "content": str, "question": str,
     "sources": list[dict], "trace": dict}

The trace is stored with the message rather than recomputed, so replaying the
history re-renders the exact tool calls and timing that produced each answer
instead of a generic summary.
"""
from __future__ import annotations

import streamlit as st

from rag.config import CHAT_MODEL_ALIAS

from . import components as C
from .agent_view import render_tool_calls, tool_strip

_KEY = "messages"


def ensure_history() -> None:
    st.session_state.setdefault(_KEY, [])


def history() -> list[dict]:
    return st.session_state.get(_KEY, [])


def clear() -> None:
    st.session_state[_KEY] = []


def add_user(text: str) -> None:
    st.session_state[_KEY].append({"role": "user", "content": text})


def add_assistant(content: str, sources: list[dict], trace: dict, question: str) -> None:
    st.session_state[_KEY].append({
        "role": "assistant", "content": content,
        "question": question, "sources": sources, "trace": trace,
    })


def render_assistant_extras(msg: dict) -> None:
    """Everything that hangs below an answer, in one order used everywhere.

    Live and replayed answers go through this same function, so a reloaded
    conversation cannot quietly show less than the one you just watched arrive.
    """
    trace = msg.get("trace") or {}
    tool_strip(trace.get("tool_calls", []))
    C.answer_meta(trace, CHAT_MODEL_ALIAS)
    C.verdict_card(trace.get("verification"))
    render_tool_calls(trace.get("tool_calls", []))
    C.render_sources(msg.get("sources", []), msg.get("question", ""))


def render_history() -> None:
    for i, msg in enumerate(history()):
        with st.chat_message(msg["role"]):
            if msg["role"] == "assistant":
                C.answer_card(msg["content"], key=f"gecmis{i}")
                render_assistant_extras(msg)
            else:
                st.markdown(msg["content"])
