"""Orchestrator: routes a question to the cheapest strategy that can answer it.

    Yönlendirici (0 LLM çağrısı)
        ├── reddet  → refuse, no model call at all
        ├── basit   → retrieve once → answer                     (1 call)
        ├── arac    → tool-calling agent, article lookup first    (2-3 calls)
        └── derin   → planner → per-sub-question retrieval → synthesize (2+ calls)
                                    ↓
                     Doğrulayıcı (lexical grounding check, 0 LLM calls)

All agents run on the same local SLM through Foundry Local. The routing layer is
what makes that viable: on CPU inference every avoided call is tens of seconds,
so choosing *not* to run an agent is as much a design decision as running one.

Every route returns the same shape — answer, sources, trace — so the UI renders
them identically and the eval harness can compare them.
"""
from __future__ import annotations

import time

from ..answer import NO_DOCS, NO_RELEVANT, _prompt_pair
from ..config import ENABLE_VERIFIER, MIN_RELEVANCE, REPAIR_TEMPERATURE, SUBQ_TOP_K
from ..retrieve import best_score, get_top_chunks
from .planner import PlannerAgent
from .react import ReactAgent
from .router import RouterAgent
from .synthesizer import SynthesizerAgent
from .verifier import VerifierAgent, degeneracy


def _sources(chunks) -> list[dict]:
    return [
        {
            "source_name": c["source_name"],
            "section": c.get("section"),
            "score": c.get("score"),
            "text": c["text"],
        }
        for c in chunks
    ]


class Orchestrator:
    """Runs the route → answer → verify flow and returns a trace of what happened."""

    def __init__(self, foundry_client):
        self.fc = foundry_client
        self.router = RouterAgent(foundry_client)
        self.planner = PlannerAgent(foundry_client)
        self.synthesizer = SynthesizerAgent(foundry_client)
        self.verifier = VerifierAgent(foundry_client)
        self.react = ReactAgent(foundry_client)

    def _repair(self, question: str, answer: str, sources: list[dict], route, trace: dict) -> str:
        """Regenerate once if the answer collapsed. Returns the answer to use.

        Small models on this runtime occasionally produce a degenerate answer —
        a looped phrase, or a run of one character — and neither the grounding
        check nor the model itself flags it. Detecting the collapse and simply
        asking again (at a higher temperature, which is what breaks the loop) is
        cheaper than shipping the garbage and far cheaper than a second agent.

        The retry changes two things, not one. A higher temperature breaks the
        sampling loop; a *shorter* context removes what primed it. These
        documents repeat their own phrasing heavily ("kopya çeken öğrencinin
        sınav notu…"), and feeding three such passages to a 1.7B model is what
        makes it start echoing them. Retrying on the single best passage is both
        less likely to loop and faster, since prefill dominates latency here.

        Only one attempt: on CPU a retry costs another full answer's latency, so
        this is a safety net, not a loop.
        """
        if not sources or not degeneracy(answer):
            return answer

        chunks = route.chunks or []
        if not chunks:
            return answer

        trace["repaired"] = True
        retried = self.fc.chat(
            *_prompt_pair(question, chunks[:1]), temperature=REPAIR_TEMPERATURE
        )
        return retried if self._retry_is_better(retried) else answer

    @staticmethod
    def _retry_is_better(retried: str) -> bool:
        """Whether a repair attempt may replace the answer that collapsed.

        Two ways it may not. A second collapse is obvious. The subtle one is a
        *refusal*: the retry only sees the single best passage, so it can
        truthfully report that its context says nothing while the evidence sat
        in the passages it was not given. Measured on the eval set, that turned
        one question into "Bu konuda elimdeki belgelerde yeterli bilgi
        bulunmuyor." — a confident false negative, which is worse than the
        broken answer, because the broken answer is flagged and this is not.
        """
        text = (retried or "").strip()
        if not text or degeneracy(text):
            return False
        return NO_RELEVANT.rstrip(".").lower() not in text.lower()

    def _resolve_mode(self, route) -> None:
        """Downgrade a route the loaded model cannot actually run.

        `arac` needs tool-calling. A model without it ignores the `tools`
        argument and answers from memory — a silently ungrounded answer, which
        is the one failure this assistant must not produce quietly.
        """
        if route.mode != "arac":
            return
        supports = getattr(self.fc, "supports_tools", None)
        if supports is not None and not supports():
            route.mode = "basit"
            route.reason = (
                f"{route.reason} (Yüklü model araç çağrısı desteklemiyor — "
                "basit rotaya düşüldü.)"
            )

    def answer(self, question: str, on_step=None, force_mode: str | None = None) -> dict:
        """Answer `question`. `on_step(name)` is called at each stage for live UI feedback.

        `force_mode` overrides the router ("basit" | "derin" | "arac") — the UI
        exposes it so the routes can be compared on the same question.
        """
        def step(name: str) -> None:
            if on_step is not None:
                on_step(name)

        started = time.perf_counter()
        step("route")
        route = self.router.route(question)
        if force_mode and route.mode != "reddet":
            route.mode = force_mode
            route.reason = f"Mod kullanıcı tarafından seçildi: {force_mode}."
        self._resolve_mode(route)

        trace = {
            "route": {
                "mode": route.mode,
                "reason": route.reason,
                "signals": route.signals,
                "article_ref": route.article_ref,
            },
            "sub_questions": [],
            "per_sub": [],
            "tool_calls": [],
            "verification": {"verdict": "skipped", "note": ""},
        }

        if route.mode == "reddet":
            trace["verification"] = {"verdict": "skipped", "note": "Cevap üretilmedi."}
            trace["elapsed"] = time.perf_counter() - started
            return {
                "answer": NO_DOCS if not route.chunks else NO_RELEVANT,
                "sources": [],
                "trace": trace,
            }

        handler = {
            "arac": self._answer_with_tools,
            "derin": self._answer_deep,
        }.get(route.mode, self._answer_simple)
        result = handler(question, route, step, trace)
        result["answer"] = self._repair(
            question, result["answer"], result["sources"], route, trace
        )

        if ENABLE_VERIFIER and result["sources"]:
            step("verify")
            trace["verification"] = self.verifier.verify(
                question, result["answer"], result["sources"]
            )
        trace["elapsed"] = time.perf_counter() - started
        return {"answer": result["answer"], "sources": result["sources"], "trace": trace}

    def answer_stream(self, question: str, on_step=None, force_mode: str | None = None):
        """Generator variant: emits the route, then answer deltas, then the result.

        Events are dicts tagged by ``type``:
            {"type": "route",  "route": {...}}   — as soon as routing is decided
            {"type": "delta",  "text": "..."}    — answer text as it is generated
            {"type": "final",  "answer", "sources", "trace"}

        Worth the extra API surface because the first token can be half a minute
        away on CPU: streaming turns a blank wait into visible progress. The
        tool route cannot stream (tool calls need the complete response before
        they can be executed), so it emits its answer as a single delta.
        """
        def step(name: str) -> None:
            if on_step is not None:
                on_step(name)

        started = time.perf_counter()
        step("route")
        route = self.router.route(question)
        if force_mode and route.mode != "reddet":
            route.mode = force_mode
            route.reason = f"Mod kullanıcı tarafından seçildi: {force_mode}."
        self._resolve_mode(route)

        trace = {
            "route": {
                "mode": route.mode, "reason": route.reason,
                "signals": route.signals, "article_ref": route.article_ref,
            },
            "sub_questions": [], "per_sub": [], "tool_calls": [],
            "verification": {"verdict": "skipped", "note": ""},
        }
        yield {"type": "route", "route": trace["route"]}

        if route.mode == "reddet":
            answer = NO_DOCS if not route.chunks else NO_RELEVANT
            trace["verification"] = {"verdict": "skipped", "note": "Cevap üretilmedi."}
            trace["elapsed"] = time.perf_counter() - started
            yield {"type": "delta", "text": answer}
            yield {"type": "final", "answer": answer, "sources": [], "trace": trace}
            return

        if route.mode == "derin":
            sources, stream = self._deep_stream(question, route, step, trace)
        elif route.mode == "arac":
            result = self._answer_with_tools(question, route, step, trace)
            sources, stream = result["sources"], iter([result["answer"]])
        else:
            step("answer")
            sources = _sources(route.chunks)
            stream = self.fc.chat_stream(*_prompt_pair(question, route.chunks))

        parts: list[str] = []
        for delta in stream:
            parts.append(delta)
            yield {"type": "delta", "text": delta}
        answer = "".join(parts).strip() or NO_RELEVANT
        repaired = self._repair(question, answer, sources, route, trace)
        if repaired != answer:
            # The streamed text was garbage; hand the caller the replacement so
            # it can overwrite what the user already saw.
            answer = repaired
            yield {"type": "repaired", "text": answer}

        if ENABLE_VERIFIER and sources:
            step("verify")
            trace["verification"] = self.verifier.verify(question, answer, sources)
        trace["elapsed"] = time.perf_counter() - started
        yield {"type": "final", "answer": answer, "sources": sources, "trace": trace}

    def _deep_stream(self, question, route, step, trace):
        """Plan and retrieve eagerly, then hand back a streaming synthesizer."""
        pool, per_sub = self._plan_and_retrieve(question, route, step, trace)
        if not pool or best_score(pool) < MIN_RELEVANCE:
            return [], iter([NO_RELEVANT])
        step("synthesize")
        ordered = sorted(pool, key=lambda c: c["score"], reverse=True)
        return _sources(ordered), self.synthesizer.synthesize_stream(question, per_sub)

    # --- routes -----------------------------------------------------------

    def _answer_simple(self, question: str, route, step, trace: dict) -> dict:
        """One retrieval, one generation. The router already did the retrieval."""
        step("answer")
        answer = self.fc.chat(*_prompt_pair(question, route.chunks))
        return {"answer": answer, "sources": _sources(route.chunks)}

    def _answer_with_tools(self, question: str, route, step, trace: dict) -> dict:
        """Hand control to the model: it searches, reads and answers by itself."""
        # The router already parsed the article number, so the hint states what to
        # do rather than suggesting it — a small model treats "yapabilirsin" as
        # permission to skip.
        hint = (
            f"Bu soru {route.article_ref} maddesine atıf yapıyor. "
            f"İlk araç çağrın madde_getir(madde=\"{route.article_ref}\") olsun."
            if route.article_ref else None
        )
        result = self.react.answer(question, on_step=step, hint=hint)
        trace["tool_calls"] = [
            {"name": c["name"], "args": c["args"], "preview": c["result"][:200]}
            for c in result["tool_calls"]
        ]
        trace["rounds"] = result["rounds"]
        # A tool run that retrieved nothing falls back to the router's own hit —
        # better a grounded answer from the pre-fetched context than none.
        if not result["sources"] and route.chunks:
            return self._answer_simple(question, route, step, trace)
        return {"answer": result["answer"], "sources": result["sources"]}

    def _plan_and_retrieve(self, question: str, route, step, trace: dict):
        """Planner + per-sub-question retrieval. Returns (chunk pool, per_sub)."""
        step("plan")
        sub_questions = self.planner.plan(question)
        trace["sub_questions"] = sub_questions

        step("retrieve")
        per_sub: list[dict] = []
        unique: dict[int, dict] = {}
        for sub in sub_questions:
            chunks = get_top_chunks(sub, self.fc, k=SUBQ_TOP_K)
            per_sub.append({"sub_question": sub, "chunks": chunks})
            for chunk in chunks:
                if chunk["id"] not in unique or chunk["score"] > unique[chunk["id"]]["score"]:
                    unique[chunk["id"]] = chunk

        trace["per_sub"] = [
            {
                "sub_question": item["sub_question"],
                "sources": [
                    {"source_name": c["source_name"], "section": c.get("section"),
                     "score": c["score"]}
                    for c in item["chunks"]
                ],
            }
            for item in per_sub
        ]
        return list(unique.values()) or route.chunks, per_sub

    def _answer_deep(self, question: str, route, step, trace: dict) -> dict:
        """Decompose, retrieve per sub-question, then synthesize one answer."""
        pool, per_sub = self._plan_and_retrieve(question, route, step, trace)
        if not pool or best_score(pool) < MIN_RELEVANCE:
            return {"answer": NO_RELEVANT, "sources": []}

        step("synthesize")
        answer = self.synthesizer.synthesize(question, per_sub)
        ordered = sorted(pool, key=lambda c: c["score"], reverse=True)
        return {"answer": answer, "sources": _sources(ordered)}
