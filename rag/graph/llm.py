"""LangChain chat models pointed at the local Foundry Local runtime.

Foundry Local speaks the OpenAI protocol, so `ChatOpenAI` attaches to it with
nothing more than a base URL — no network, no key, no cloud provider. That is
the whole reason LangChain can be used here without giving up the project's
premise: the graph is standard LangChain/LangGraph, the model underneath it is
the same local SLM the app has always run.

Two models, not one
-------------------
`tool_model` selects tools; `answer_model` writes prose. They differ in more
than prompt: the tool turn has a small token budget (it only has to emit a
function call) and streaming is switched off on it, because LangGraph would
otherwise ask this runtime to stream tool-call deltas — a path that is far less
exercised than plain streaming, on a build that already has quirks. The answer
turn does stream, since on CPU the first token can be half a minute away.

Thinking mode
-------------
Qwen3 wraps a chain-of-thought in `<think>…</think>`. For grounded Turkish Q&A
it spends the token budget on English reasoning that then gets truncated, so
`/no_think` is appended to the last user turn and any block that still appears
is stripped — from complete responses here, and from the token stream by
`ThinkFilter`, which the UI feeds every delta through.
"""
from __future__ import annotations

import re

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI

from ..config import (
    DISABLE_THINKING,
    FREQUENCY_PENALTY,
    MAX_OUTPUT_TOKENS,
    TEMPERATURE,
    TOOL_TURN_MAX_TOKENS,
    TOP_P,
)

_THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL)

#: Sent instead of a real key: the local service ignores it, the OpenAI client
#: refuses to start without one.
_LOCAL_KEY = "foundry-local"


def strip_think(text: str) -> str:
    return _THINK_RE.sub("", text or "").strip()


def make_chat_model(
    client,
    *,
    max_tokens: int | None = None,
    temperature: float | None = None,
    streaming: bool = True,
) -> ChatOpenAI:
    """A `ChatOpenAI` bound to this machine's Foundry Local service.

    Decoding is the same everywhere in the app and deliberately not greedy:
    measured on this corpus, temperature 0.1 collapsed the 1.7B model into a
    34-times-repeated phrase. `frequency_penalty` is the textbook fix and is the
    one parameter that must not be sent — on this runtime (0.10.2) merely
    including the field returns an empty completion. See `rag.config`.
    """
    if FREQUENCY_PENALTY:  # pragma: no cover - guarded by test_decoding_avoids_greedy_collapse
        raise ValueError("FREQUENCY_PENALTY must stay 0 on this runtime; see rag.config")
    return ChatOpenAI(
        model=client.chat_model.id,
        base_url=client.base_url,
        api_key=_LOCAL_KEY,
        temperature=TEMPERATURE if temperature is None else temperature,
        top_p=TOP_P,
        max_tokens=max_tokens or MAX_OUTPUT_TOKENS,
        # `False` here would only mean "do not stream by default"; LangGraph's
        # token streaming would still switch it on through its callback handler.
        # The tool turn needs it off unconditionally, which is what this does.
        disable_streaming=not streaming,
        timeout=None,
        max_retries=0,  # a local runtime that failed will fail the same way again
    )


def tool_model(client, tools) -> ChatOpenAI:
    """The tool-selection turn: no streaming, small budget, tools bound."""
    model = make_chat_model(client, max_tokens=TOOL_TURN_MAX_TOKENS, streaming=False)
    # `tool_choice="required"` is not honoured by this runtime — the model answers
    # in prose and emits no call at all — so the graph handles a missing call
    # itself (see `rag.graph.agent._fallback_call`) rather than demanding one.
    return model.bind_tools(tools)


def answer_model(client, *, temperature: float | None = None) -> ChatOpenAI:
    """The prose turn: full answer budget, streaming on."""
    return make_chat_model(client, temperature=temperature, streaming=True)


def prompt(system: str, user: str) -> list[BaseMessage]:
    """A (system, user) pair with the no-think hint attached to the user turn."""
    text = f"{user}\n\n/no_think" if DISABLE_THINKING else user
    return [SystemMessage(system), HumanMessage(text)]


def with_no_think(messages: list[BaseMessage]) -> list[BaseMessage]:
    """Append the no-think hint to the last human turn, without mutating input."""
    if not DISABLE_THINKING:
        return messages
    for i in range(len(messages) - 1, -1, -1):
        message = messages[i]
        if isinstance(message, HumanMessage) and isinstance(message.content, str):
            if "/no_think" in message.content:
                return messages
            patched = list(messages)
            patched[i] = HumanMessage(f"{message.content}\n\n/no_think")
            return patched
    return messages


def flatten(message: AIMessage | BaseMessage) -> str:
    """The message's text, exactly as it arrived.

    Content is a plain string or a list of content blocks depending on the
    server; both shapes are flattened here so callers never have to care which
    one this build produced. Whitespace is left alone — see `chunk_text`.
    """
    content = getattr(message, "content", "")
    if isinstance(content, list):
        return "".join(
            part.get("text", "") if isinstance(part, dict) else str(part)
            for part in content
        )
    return content or ""


def text_of(message: AIMessage | BaseMessage) -> str:
    """A complete message's text, trimmed and with any thinking block removed."""
    return strip_think(flatten(message))


def chunk_text(chunk) -> str:
    """One streamed delta, with its whitespace intact.

    Emphatically not `text_of`: that strips, and a token stream is mostly
    whitespace at its edges. Stripping each delta deletes every space between
    words, and the answer arrives as "Sınavdakopyaçekenöğrenci" — which is
    exactly what it did until this existed.
    """
    return flatten(chunk)


class ThinkFilter:
    """Removes a leading `<think>…</think>` block from a live token stream.

    A stream cannot be regex-cleaned after the fact — the tokens are already on
    screen. So deltas are held back until the block closes (or until enough text
    has arrived to prove there is no block), and only then released.
    """

    #: Enough characters to be sure a `<think>` opener is not still arriving one
    #: token at a time.
    _LOOKAHEAD = 24

    def __init__(self) -> None:
        self._buffer = ""
        self._open = False

    def feed(self, delta: str) -> str:
        """Return the part of `delta` that is safe to display (possibly empty)."""
        if not delta:
            return ""
        if self._open:
            return delta
        self._buffer += delta
        if "</think>" in self._buffer:
            self._open = True
            return self._buffer.split("</think>", 1)[1].lstrip("\n ")
        if "<think>" not in self._buffer and len(self._buffer) > self._LOOKAHEAD:
            self._open = True
            return self._buffer
        return ""

    def flush(self) -> str:
        """Whatever is still held back once the stream ends."""
        if self._open or not self._buffer:
            return ""
        self._open = True
        return strip_think(self._buffer)
