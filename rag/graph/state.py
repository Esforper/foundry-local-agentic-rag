"""The graph's state, and the reducers that decide how nodes combine into it.

A reducer is the only place in LangGraph where "what happens when two nodes
write the same key" is decided, so the two interesting rules live here rather
than inside a node: evidence accumulates across tool rounds instead of the
second search erasing the first, and the tool log only ever grows.
"""
from __future__ import annotations

import operator
from typing import Annotated, Any, TypedDict

from langchain_core.messages import AnyMessage
from langgraph.graph.message import add_messages


def merge_chunks(existing: list[dict], new: list[dict]) -> list[dict]:
    """Union of retrieved passages, keyed by chunk id, best score kept.

    Two rounds of search overlap far more often than not — the same MADDE
    answers "kopya cezası" and "sınavda kopya". Appending would pay that
    passage's prefill cost twice and show the reader the same citation twice;
    replacing would throw away round one's evidence when round two searched for
    something narrower.
    """
    merged: dict[Any, dict] = {chunk["id"]: chunk for chunk in existing or []}
    for chunk in new or []:
        current = merged.get(chunk["id"])
        if current is None or (chunk.get("score") or 0) > (current.get("score") or 0):
            merged[chunk["id"]] = chunk
    return list(merged.values())


class AgentState(TypedDict, total=False):
    """What flows through the graph.

    `messages` is the model's own view of the conversation (system turn, tool
    calls, tool results); everything else is what the interface and the eval
    harness need to show what happened.
    """

    question: str
    messages: Annotated[list[AnyMessage], add_messages]
    #: Retrieved passages, without their embeddings — see `rag.graph.tools`.
    chunks: Annotated[list[dict], merge_chunks]
    #: One entry per executed tool call: {name, args, preview, kind, seconds}.
    tool_calls: Annotated[list[dict], operator.add]
    #: Tool rounds spent. The budget is a latency ceiling, not a retry count.
    rounds: int
    #: "belge" (answer from the documents) or "genel" (answer as conversation).
    mode: str
    #: True when the model emitted no tool call and the graph invented one.
    fallback: bool
    #: True when the model wrote its tool call as text and the graph parsed it
    #: back — which on this runtime is the usual case, not the exception.
    recovered: bool
    answer: str
    repaired: bool
    #: Both the answer and its retry collapsed.
    collapsed: bool
    #: …and the regulation was quoted verbatim in place of a summary.
    quoted: bool
    #: The sentences `rag.focus` picked out of the retrieved passages: what the
    #: model was actually shown, and what gets quoted if it cannot summarise it.
    focused: list[dict]
    verification: dict


def initial_state(question: str) -> AgentState:
    return {
        "question": question,
        "messages": [],
        "chunks": [],
        "tool_calls": [],
        "rounds": 0,
        "mode": "belge",
        "fallback": False,
        "recovered": False,
        "answer": "",
        "repaired": False,
        "verification": {"verdict": "skipped", "note": ""},
    }
