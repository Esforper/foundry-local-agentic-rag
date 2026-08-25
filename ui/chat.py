"""Chat history state + replay. Message schema:

    {"role": "user", "content": str}
    {"role": "assistant", "content": str, "question": str,
     "sources": list[dict], "trace": dict}

The trace is stored with the message rather than recomputed, so replaying the
history re-renders the exact route, timing and tool calls that produced each
answer instead of a generic diagram.
"""
from __future__ import annotations

import streamlit as st

from rag.config import CHAT_MODEL_ALIAS

from . import components as C
from .agent_view import render_agent_trace, render_route_card, render_tool_calls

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
    """Route card / verdict / tool calls / sources below an assistant answer."""
    trace = msg.get("trace") or {}
    render_route_card(trace.get("route"))
    C.answer_meta(trace, CHAT_MODEL_ALIAS)
    C.verdict_card(trace.get("verification"))
    render_tool_calls(trace.get("tool_calls", []))
    render_agent_trace(trace)
    C.render_sources(msg.get("sources", []), msg.get("question", ""))


def render_history() -> None:
    for msg in history():
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg["role"] == "assistant":
                render_assistant_extras(msg)
