"""Thin wrapper around Foundry Local.

Loads a chat model and an embedding model, starts the local OpenAI-compatible
web service, and exposes simple `chat()` / `embed()` helpers. Based on the
official pattern from Microsoft Learn (Foundry Local + OpenAI SDK).
"""
from __future__ import annotations

import json
import re
import subprocess
import sys
import time
from collections.abc import Iterator
from types import SimpleNamespace

import openai
from foundry_local_sdk import Configuration, FoundryLocalManager
from foundry_local_sdk.logging_helper import LogLevel

from .config import (
    APP_NAME,
    FOUNDRY_BASE_URL,
    CHAT_MODEL_ALIAS,
    DISABLE_THINKING,
    EMBED_BATCH_SIZE,
    EMBED_MODEL_ALIAS,
    FREQUENCY_PENALTY,
    MAX_OUTPUT_TOKENS,
    TEMPERATURE,
    TOP_P,
)

# Qwen3 wraps its chain-of-thought in <think>...</think>. Strip it defensively
# even when /no_think is used (the block still appears, just empty).
_THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL)

# Model families whose Foundry Local catalog entry lists tool-calling support.
# Checked against the resolved model id (e.g. "qwen3-4b-generic-cpu").
_TOOL_CAPABLE_FAMILIES = ("qwen3", "qwen2.5", "phi-4-mini", "mistral-nemo", "ministral")


#: How long to give the Foundry CLI to answer. It is a local status query; if it
#: has not answered by now something is wrong and booting our own runtime is the
#: better move than blocking the app's startup any longer.
_DISCOVERY_TIMEOUT = 8.0


def discover_service_url() -> str | None:
    """Where the already-running Foundry Local service listens, or None.

    Asks the CLI rather than guessing a port: `foundry status -o json` reports
    `service.webUrls`, which is the same address the SDK would eventually hand
    us — but without paying for the SDK's execution-provider registration first.

    This is the difference between `streamlit run app.py` being usable and not.
    Booting a second runtime when one is already Ready is not merely wasteful:
    measured on this machine it sat at 10% of a CUDA execution-provider download
    twelve minutes in, behind a spinner, while the running service answered in
    milliseconds the whole time.
    """
    try:
        proc = subprocess.run(
            ["foundry", "status", "-o", "json"],
            capture_output=True, text=True, timeout=_DISCOVERY_TIMEOUT,
        )
    except (OSError, subprocess.SubprocessError):
        return None  # CLI not installed or not on PATH — nothing to discover
    if proc.returncode != 0:
        return None
    try:
        service = json.loads(proc.stdout).get("service") or {}
    except json.JSONDecodeError:
        return None
    urls = service.get("webUrls") or []
    if not service.get("ready") or not urls:
        return None
    return f"{urls[0].rstrip('/')}/v1"


def _pick_variant(ids: list[str], alias: str) -> str:
    """The model id to use for `alias`, preferring an accelerated build.

    Foundry Local publishes the same model in several execution-provider
    variants — `qwen3-1.7b-cuda-gpu`, `qwen3-1.7b-generic-cpu` — and when the
    app attaches to a service someone else started, whichever one happens to be
    listed first is not necessarily the fast one. Measured on this machine and
    the same question: the CUDA build answered in 30 seconds, the CPU build in
    141. Worth one line of sorting.
    """
    matches = [model_id for model_id in ids if alias in model_id]
    if not matches:
        return alias
    return sorted(matches, key=lambda model_id: ("cpu" in model_id, model_id))[0]


def _strip_think(text: str) -> str:
    return _THINK_RE.sub("", text or "").strip()


def _decoding(max_tokens: int | None, temperature: float | None = None) -> dict:
    """Sampling parameters shared by every completion this app makes.

    Kept in one place so a chat, a stream and a tool call cannot drift apart —
    a repetition guard that protects only two of the three paths is no guard.
    `temperature` overrides the default for a retry after a collapsed generation.

    `frequency_penalty` is omitted unless it is non-zero, and that is not a
    micro-optimisation. On this Foundry Local build merely *sending* the field
    corrupts decoding: with it the same prompt that answers correctly returns
    "e33333333333…", and at non-zero values it returns nothing at all. The bug
    is in passing the parameter, not in its value.
    """
    params = {
        "temperature": TEMPERATURE if temperature is None else temperature,
        "top_p": TOP_P,
        "max_tokens": max_tokens or MAX_OUTPUT_TOKENS,
    }
    if FREQUENCY_PENALTY:
        params["frequency_penalty"] = FREQUENCY_PENALTY
    return params


def _progress_printer(label: str):
    """Build a Foundry Local progress_callback that prints one line per 10%.

    Covers both callback shapes the SDK uses: `(percent)` for model downloads
    and `(ep_name, percent)` for execution-provider downloads — the last
    positional arg is always the percent.
    """
    last_bucket = -1

    def _on_progress(*args) -> None:
        nonlocal last_bucket
        percent = args[-1]
        name = args[0] if len(args) > 1 and args[0] else label
        bucket = int(percent // 10)
        if bucket != last_bucket:
            last_bucket = bucket
            print(f"[foundry-local] {name}: %{percent:.0f}", file=sys.stderr, flush=True)

    return _on_progress


class FoundryClient:
    """Boots Foundry Local once and talks to it over the OpenAI-compatible endpoint.

    Initialization can take a few minutes on first run (it downloads execution
    providers and the models). Cache this object (e.g. Streamlit's cache_resource)
    so it only happens once per app session.
    """

    def __init__(self, chat_alias: str = CHAT_MODEL_ALIAS, embed_alias: str = EMBED_MODEL_ALIAS):
        # 1. Initialize the SDK (singleton manager). Foundry Local's own logger
        #    defaults to WARNING and stays silent through the whole boot, which
        #    makes a slow first-run download look hung behind the Streamlit
        #    spinner — bump it to INFO so status lines print to the terminal.
        config = Configuration(app_name=APP_NAME, log_level=LogLevel.INFORMATION)
        FoundryLocalManager.initialize(config)
        self.manager = FoundryLocalManager.instance

        # 2. Download & register hardware execution providers (CUDA / DirectML / CPU).
        #    Foundry Local picks the best available acceleration for this machine.
        print("[foundry-local] execution provider'lar kontrol ediliyor...", file=sys.stderr, flush=True)
        self.manager.download_and_register_eps(progress_callback=_progress_printer("EP"))

        # 3. Load the chat model.
        print(f"[foundry-local] chat modeli ({chat_alias}) indiriliyor...", file=sys.stderr, flush=True)
        self.chat_model = self.manager.catalog.get_model(chat_alias)
        self.chat_model.download(progress_callback=_progress_printer(f"chat model ({chat_alias})"))
        print(f"[foundry-local] chat modeli ({chat_alias}) belleğe yükleniyor...", file=sys.stderr, flush=True)
        self.chat_model.load()

        # 4. Load the embedding model.
        print(f"[foundry-local] embed modeli ({embed_alias}) indiriliyor...", file=sys.stderr, flush=True)
        self.embed_model = self.manager.catalog.get_model(embed_alias)
        self.embed_model.download(progress_callback=_progress_printer(f"embed model ({embed_alias})"))
        print(f"[foundry-local] embed modeli ({embed_alias}) belleğe yükleniyor...", file=sys.stderr, flush=True)
        self.embed_model.load()

        # 5. Start the OpenAI-compatible local REST service and connect a client.
        self.manager.start_web_service()
        # Kept as an attribute, not a local: `rag.graph.llm` builds LangChain's
        # ChatOpenAI against this exact address, so "which service is this app
        # talking to" has to have one answer both halves can read.
        self.base_url = f"{self.manager.urls[0]}/v1"
        base_url = self.base_url
        self.client = openai.OpenAI(base_url=base_url, api_key="none")  # api key not used locally
        print(f"[foundry-local] hazır — {base_url}", file=sys.stderr, flush=True)

    @classmethod
    def connect(cls, base_url: str | None = None, on_status=None) -> "FoundryClient":
        """Attach to a running Foundry Local service, or boot one if there is none.

        The single entry point the app and the eval harness both use, so "which
        service am I talking to" is answered in one place rather than at every
        call site. Three sources, in order: an explicit URL, `FOUNDRY_BASE_URL`,
        and then the CLI's own answer to where its service is listening.

        The discovery step is what makes `streamlit run app.py` usable. Booting a
        second runtime is correct but not cheap: the SDK's first call downloads
        and registers execution providers, and on this machine that sat at 10% of
        a CUDA download twelve minutes in, behind a spinner, with a perfectly
        good service already running on port 55544 the whole time.

        `on_status(text)` reports progress so a UI can say which path it took.
        """
        def say(text: str) -> None:
            if on_status is not None:
                on_status(text)

        url = (base_url or FOUNDRY_BASE_URL).strip() or discover_service_url()
        if url:
            say(f"Çalışan Foundry servisine bağlanılıyor ({url})…")
            try:
                return cls.attach(url)
            except Exception as exc:  # noqa: BLE001 - fall back to booting our own
                say(f"Bağlanılamadı ({exc}); Foundry Local başlatılıyor…")
        else:
            say("Çalışan Foundry servisi bulunamadı; başlatılıyor "
                "(ilk açılışta birkaç dakika sürebilir)…")
        return cls()

    def warm_up(self, on_status=None) -> dict:
        """Make the first real question fast by loading both models now.

        Foundry Local loads a model on its first request, so without this the
        cost lands on whichever question the user asks first — which, when the
        app has just been opened to be demonstrated, is the worst possible
        moment for it. Returns the seconds each model took.
        """
        def say(text: str) -> None:
            if on_status is not None:
                on_status(text)

        timings: dict[str, float] = {}
        say(f"Embedding modeli hazırlanıyor ({EMBED_MODEL_ALIAS})…")
        start = time.perf_counter()
        self.embed_one("hazırlık")
        timings["embed"] = round(time.perf_counter() - start, 1)

        say(f"Sohbet modeli hazırlanıyor ({self.chat_model.id})…")
        start = time.perf_counter()
        # One token is enough to force the load; generating more would only make
        # the wait longer without making the model any more resident.
        self.chat("Kısa cevap ver.", "hazır mısın", max_tokens=1)
        timings["chat"] = round(time.perf_counter() - start, 1)
        say(f"Hazır · embedding {timings['embed']} sn · sohbet {timings['chat']} sn")
        return timings

    @classmethod
    def attach(cls, base_url: str,
               chat_alias: str = CHAT_MODEL_ALIAS,
               embed_alias: str = EMBED_MODEL_ALIAS) -> "FoundryClient":
        """Connect to an ALREADY-RUNNING Foundry Local service (no boot/load).

        `base_url` must include the /v1 suffix (e.g. http://127.0.0.1:50203/v1).
        Skips the slow download_and_register_eps()/model.load() path — handy for
        the eval harness or any second process when the app already has the models
        loaded. Model ids are resolved from the service's /v1/models list.
        """
        self = cls.__new__(cls)
        self.manager = None
        self.base_url = base_url
        self.client = openai.OpenAI(base_url=base_url, api_key="none")
        ids = [m.id for m in self.client.models.list().data]
        self.chat_model = SimpleNamespace(id=_pick_variant(ids, chat_alias))
        self.embed_model = SimpleNamespace(id=_pick_variant(ids, embed_alias))

        # /v1/models lists everything in the catalog, loaded or not, so a model can
        # be resolvable here and still fail on the first real call. Surface that as
        # an actionable message now rather than an opaque 400 mid-evaluation.
        try:
            self.embed(["hazır mı"])
        except Exception as exc:  # noqa: BLE001 - re-raised with guidance below
            raise RuntimeError(
                f"Foundry servisi {base_url} adresinde yanıt veriyor ama modeller kullanılamıyor "
                f"({exc}).\nÖnce şunları çalıştır:\n"
                f"    foundry model load {embed_alias}\n"
                f"    foundry model load {chat_alias}"
            ) from exc
        return self

    # --- Embeddings ---
    def embed(self, texts: list[str], on_progress=None) -> list[list[float]]:
        """Return one embedding vector per input text.

        Sent in batches: a long document produces ~90 chunks, and asking the
        local service to embed all of them in a single request means one very
        large payload with no progress and a long window in which a timeout
        loses the whole document's work. `on_progress(done, total)` is called
        after each batch so callers can show a bar.
        """
        vectors: list[list[float]] = []
        for start in range(0, len(texts), EMBED_BATCH_SIZE):
            batch = texts[start : start + EMBED_BATCH_SIZE]
            resp = self.client.embeddings.create(model=self.embed_model.id, input=batch)
            vectors.extend(item.embedding for item in resp.data)
            if on_progress is not None:
                on_progress(len(vectors), len(texts))
        return vectors

    def embed_one(self, text: str) -> list[float]:
        return self.embed([text])[0]

    # --- Chat ---
    def _messages(self, system_prompt: str, user_prompt: str) -> list[dict]:
        if DISABLE_THINKING:
            user_prompt = f"{user_prompt}\n\n/no_think"
        return [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]

    def chat(self, system_prompt: str, user_prompt: str, max_tokens: int | None = None,
             temperature: float | None = None) -> str:
        """Single-turn chat completion. Returns the assistant's text.

        `max_tokens` lets a caller cap a short structured reply (the planner's
        JSON array, the verifier's verdict) instead of leaving it the full
        answer budget.
        """
        resp = self.client.chat.completions.create(
            model=self.chat_model.id,
            messages=self._messages(system_prompt, user_prompt),
            **_decoding(max_tokens, temperature),
        )
        return _strip_think(resp.choices[0].message.content)

    def chat_with_tools(self, messages: list[dict], tools: list[dict],
                        max_tokens: int | None = None):
        """One tool-calling turn. Returns the assistant message (content stripped).

        The caller owns the loop — it inspects `.tool_calls`, runs them, appends
        the results and calls back in. Kept unopinionated, and now used only by
        the eval baseline — the graph goes through LangChain instead.

        Two Foundry Local specifics are handled here rather than at every call site:
        `tool_choice="required"` is not honoured (the model answers in prose and
        emits no call at all), so only "auto" is ever sent; and the `/no_think`
        hint has to be re-applied to the latest user turn, otherwise Qwen3 spends
        its budget on an English chain-of-thought that then leaks into the answer.
        """
        # An empty `tools` list is not "no tools" to every server — some reject it
        # outright. Omitting the parameter is the portable way to say the model
        # must answer from what it already has.
        options = {"tools": tools, "tool_choice": "auto"} if tools else {}
        resp = self.client.chat.completions.create(
            model=self.chat_model.id,
            messages=self._with_no_think(messages),
            **_decoding(max_tokens),
            **options,
        )
        message = resp.choices[0].message
        if message.content:
            message.content = _strip_think(message.content)
        return message

    @staticmethod
    def _with_no_think(messages: list[dict]) -> list[dict]:
        """Append the /no_think hint to the last user turn, without mutating input."""
        if not DISABLE_THINKING:
            return messages
        for i in range(len(messages) - 1, -1, -1):
            if messages[i].get("role") == "user":
                content = messages[i].get("content") or ""
                if "/no_think" in content:
                    return messages
                patched = list(messages)
                patched[i] = {**messages[i], "content": f"{content}\n\n/no_think"}
                return patched
        return messages

    def supports_tools(self) -> bool:
        """Whether the loaded chat model advertises tool-calling.

        Foundry Local's catalog marks this per model; a model without it silently
        ignores the `tools` argument and answers from memory, which for a grounded
        assistant is the one failure we cannot allow to pass unnoticed.
        """
        alias = getattr(self.chat_model, "id", "") or ""
        return any(family in alias for family in _TOOL_CAPABLE_FAMILIES)

    def chat_stream(self, system_prompt: str, user_prompt: str) -> Iterator[str]:
        """Streaming variant of chat(): yields text deltas as they arrive.

        Used by the UI (st.write_stream) for a typewriter effect. Behavior is
        otherwise identical to chat() — same model, prompt, and decoding params.
        """
        stream = self.client.chat.completions.create(
            model=self.chat_model.id,
            messages=self._messages(system_prompt, user_prompt),
            **_decoding(None),
            stream=True,
        )
        if not DISABLE_THINKING:
            for chunk in stream:
                if chunk.choices and (delta := chunk.choices[0].delta.content):
                    yield delta
            return

        # Suppress the leading <think>...</think> block from the stream so the UI
        # only shows the real answer (with /no_think the block is essentially empty).
        buffer = ""
        passthrough = False
        for chunk in stream:
            if not chunk.choices:
                continue
            delta = chunk.choices[0].delta.content
            if not delta:
                continue
            if passthrough:
                yield delta
                continue
            buffer += delta
            if "</think>" in buffer:
                tail = buffer.split("</think>", 1)[1].lstrip("\n ")
                passthrough = True
                if tail:
                    yield tail
            elif "<think>" not in buffer and len(buffer) > 24:
                passthrough = True  # model emitted no think block; flush what we have
                yield buffer
        if not passthrough and buffer:
            yield _strip_think(buffer)
