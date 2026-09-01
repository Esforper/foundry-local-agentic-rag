"""Live evaluation harness (Phase 3): run a fixed question set through the real
local model and write a human-readable report (Markdown) plus structured data
(JSON) that the Streamlit "Testler" tab renders.

Mirrors the plan's "Phase 3 - Functional Testing": answerable / unanswerable /
edge questions, capturing outputs and response times, plus lightweight automatic
checks (did it refuse when it should? did it return sources?). Final grading is
meant to be reviewed by a human.

Reusable API (used by both the CLI below and app.py):
    load_cases(path) -> list[dict]
    evaluate(client, cases, mode) -> list[row]   # row is JSON-serializable
    save_results(sections, md_path, json_path)

CLI (from the project root; Foundry Local must be installed):
    python -m eval.run_eval                  # the LangGraph agent picks its own tools
    python -m eval.run_eval --mode simple    # single-step RAG baseline, no agent
    python -m eval.run_eval --mode both      # baseline vs agent, same questions
    python -m eval.run_eval --limit 3        # quick smoke run
"""
from __future__ import annotations

import argparse
import json
import time
from datetime import datetime
from pathlib import Path

from rag import store
from rag.console import use_utf8_stdout
from rag.answer import answer_query
from rag.graph import RegulationAgent
from rag.config import DOCUMENTS_DIR
from rag.ingest import ingest_file

HERE = Path(__file__).resolve().parent
QUESTIONS_PATH = HERE / "questions.json"
RESULTS_MD_PATH = HERE / "results.md"
RESULTS_JSON_PATH = HERE / "results.json"

# Phrases the assistant uses when it cannot answer from the documents.
REFUSAL_MARKERS = (
    "yeterli bilgi bulunmuyor",
    "bilgi bulunamadı",
    "bilgi bulunmuyor",
    "belge yok",
)


def _looks_like_refusal(answer: str) -> bool:
    low = (answer or "").lower()
    return any(marker in low for marker in REFUSAL_MARKERS)


#: One agent per client. Building it compiles the graph and opens two model
#: handles; doing that per question would add setup cost to every measurement.
_AGENTS: dict[int, RegulationAgent] = {}


def agent_for(client) -> RegulationAgent:
    return _AGENTS.setdefault(id(client), RegulationAgent(client))


def load_cases(path=QUESTIONS_PATH) -> list[dict]:
    return json.loads(Path(path).read_text(encoding="utf-8"))["cases"]


def ensure_documents_ingested(client) -> tuple[int, list[dict]]:
    """Ingest any files in data/documents not already in the DB.

    Returns (added, failures). Failures are returned rather than swallowed: a
    document that never made it into the index silently turns every question
    about it into a "not in my documents" answer, which looks like a retrieval
    bug instead of a missing file.
    """
    store.init_db()
    files = sorted(
        p for p in DOCUMENTS_DIR.iterdir()
        if p.is_file() and p.suffix.lower() in (".pdf", ".txt", ".md")
    )
    added, failures = 0, []
    for path in files:
        result = ingest_file(path.name, path.read_bytes(), client, source_name=path.name)
        if result["status"] == "ingested":
            added += 1
        elif result["status"] == "failed":
            failures.append(result)
    return added, failures


def _verdict(case: dict, refused: bool, sources: list, guarded: bool, answer: str) -> tuple[str, str]:
    """Lightweight automatic check. Returns (emoji, short note)."""
    if guarded:
        return "✅", "boş sorgu güvenli şekilde ele alındı"
    if case.get("expect_refusal"):
        return ("✅", "beklenen ret geldi") if refused else ("❌", "ret bekleniyordu, model cevap üretti")
    # answerable
    if refused:
        return "❌", "cevap bekleniyordu, model reddetti"
    if not sources:
        return "⚠️", "cevap verildi ama kaynak getirilemedi"
    keywords = case.get("expect_keywords") or []
    if keywords:
        low = answer.lower()
        hits = [k for k in keywords if k.lower() in low]
        if hits:
            return "✅", f"cevap + kaynak ({len(hits)}/{len(keywords)} anahtar kelime)"
        return "⚠️", "cevap + kaynak ama beklenen anahtar kelime yok"
    return "✅", "cevap + kaynak geldi"


def evaluate_case(case: dict, client, mode: str) -> dict:
    """Run one case and return a structured, JSON-serializable row."""
    question = case["question"]

    # Empty/whitespace input is guarded by the UI and never reaches the model.
    if not question.strip():
        verdict, note = _verdict(case, refused=True, sources=[], guarded=True, answer="")
        return {
            "id": case["id"], "category": case["category"], "question": question, "mode": mode,
            "latency": 0.0, "answer": "(boş sorgu — arayüz korumasıyla modele gönderilmez)",
            "sources": [], "refused": True, "guarded": True, "verification": None,
            "tools": [], "verdict": verdict, "note": note,
        }

    start = time.perf_counter()
    try:
        if mode == "simple":
            # Retrieve once, answer once — no agent, no tools. Kept as the
            # baseline the agent is measured against.
            result = answer_query(question, client)
            verification, tools, repaired = None, [], False
        else:
            result = agent_for(client).answer(question)
            trace = result.get("trace", {})
            verification = trace.get("verification")
            # Which tools the model reached for is itself a result: it is the
            # only decision the agent makes, so a run where it never calls
            # `belge_ara` is a finding, not a detail.
            tools = [call["name"] for call in trace.get("tool_calls", [])]
            repaired = bool(trace.get("repaired"))
    except Exception as exc:  # noqa: BLE001 - one bad case must not kill the run
        # Typically an out-of-memory / KV-cache error from the local runtime on a
        # long prompt. Record it as a failed case and carry on: on slow hardware a
        # crash three hours in would otherwise discard every earlier answer.
        return {
            "id": case["id"], "category": case["category"], "question": question, "mode": mode,
            "latency": time.perf_counter() - start,
            "answer": f"(HATA: {type(exc).__name__}: {exc})",
            "sources": [], "refused": False, "guarded": False, "verification": None,
            "tools": [], "error": f"{type(exc).__name__}: {exc}",
            "verdict": "❌", "note": "çalışma zamanı hatası (bkz. cevap alanı)",
        }
    latency = time.perf_counter() - start

    answer = result["answer"]
    sources = result.get("sources", [])
    refused = _looks_like_refusal(answer)
    verdict, note = _verdict(case, refused=refused, sources=sources, guarded=False, answer=answer)
    return {
        "id": case["id"], "category": case["category"], "question": question, "mode": mode,
        "latency": latency, "answer": answer, "sources": sources, "refused": refused,
        "guarded": False, "verification": verification, "tools": tools,
        # Whether the answer had to be regenerated after a collapsed generation —
        # a run where this is often true is telling you the model is struggling,
        # not that the pipeline is broken.
        "repaired": repaired,
        "verdict": verdict, "note": note,
    }


def evaluate(client, cases: list[dict], mode: str, on_progress=None) -> list[dict]:
    """Evaluate all cases in one mode. `on_progress(i, n, row)` is called per case."""
    rows = []
    for i, case in enumerate(cases, 1):
        row = evaluate_case(case, client, mode)
        rows.append(row)
        if on_progress:
            on_progress(i, len(cases), row)
    return rows


def summarize(rows: list[dict]) -> dict:
    latencies = [r["latency"] for r in rows if not r["guarded"]]
    return {
        "total": len(rows),
        "ok": sum(1 for r in rows if r["verdict"] == "✅"),
        "warn": sum(1 for r in rows if r["verdict"] == "⚠️"),
        "fail": sum(1 for r in rows if r["verdict"] == "❌"),
        "avg_latency": (sum(latencies) / len(latencies)) if latencies else 0.0,
        "model_calls": len(latencies),
    }


def _tool_histogram(rows: list[dict]) -> str:
    """Which tools the agent chose across the run — its only real decision."""
    counts: dict[str, int] = {}
    for row in rows:
        for name in row.get("tools") or []:
            counts[name] = counts.get(name, 0) + 1
    return ", ".join(f"`{name}` × {n}" for name, n in sorted(counts.items())) or "—"


def _blockquote(text: str) -> str:
    return "\n".join("> " + line for line in (text or "").splitlines()) or "> (boş)"


def render_markdown(sections: list[dict]) -> str:
    lines = [
        "# Değerlendirme Raporu (Faz 3)",
        "",
        f"_Oluşturma: {datetime.now().strftime('%Y-%m-%d %H:%M')}_",
        "",
        "Otomatik kontroller sezgiseldir (ret ifadesi / kaynak varlığı / anahtar kelime); "
        "nihai değerlendirme insan incelemesiyle yapılmalıdır.",
        "",
    ]
    for section in sections:
        mode, rows = section["mode"], section["rows"]
        s = summarize(rows)
        lines += [
            f"## Mod: `{mode}`",
            "",
            f"- Toplam: **{s['total']}** · ✅ {s['ok']} · ⚠️ {s['warn']} · ❌ {s['fail']}",
            f"- Ortalama gecikme: **{s['avg_latency']:.1f} sn** (modele giden {s['model_calls']} soru)",
            f"- Araç kullanımı: {_tool_histogram(rows)}",
            "",
            "| # | Kategori | Soru | Araçlar | Sonuç | Gecikme | Not |",
            "|---|---|---|---|---|---|---|",
        ]
        for r in rows:
            q = (r["question"] or "(boş)").replace("|", "\\|")
            tools = ", ".join(r.get("tools") or []) or "—"
            lines.append(
                f"| {r['id']} | {r['category']} | {q[:64]} | `{tools}` | "
                f"{r['verdict']} | {r['latency']:.1f}s | {r['note']} |"
            )
        lines += ["", "<details><summary>Ayrıntılı cevaplar</summary>", ""]
        for r in rows:
            lines += [
                f"### [{r['id']}] {r['question'] or '(boş sorgu)'}",
                f"- Kategori: {r['category']} · Sonuç: {r['verdict']} · Gecikme: {r['latency']:.1f}s",
                "", "**Cevap:**", "", _blockquote(r["answer"]), "",
            ]
            if r["sources"]:
                srcs = ", ".join(
                    f"{s['source_name']}"
                    + (f" ({s['score']:.2f})" if s.get("score") is not None else " (madde)")
                    for s in r["sources"]
                )
                lines.append(f"**Kaynaklar:** {srcs}")
            if r.get("verification"):
                v = r["verification"]
                lines.append(f"**Doğrulayıcı:** {v.get('verdict')} — {v.get('note', '')}")
            lines.append("")
        lines += ["</details>", ""]
    return "\n".join(lines)


def save_results(sections: list[dict], md_path=RESULTS_MD_PATH, json_path=RESULTS_JSON_PATH) -> None:
    Path(md_path).write_text(render_markdown(sections), encoding="utf-8")
    payload = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "sections": [{"mode": s["mode"], "summary": summarize(s["rows"]), "rows": s["rows"]}
                     for s in sections],
    }
    Path(json_path).write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def main() -> None:
    use_utf8_stdout()
    parser = argparse.ArgumentParser(description="Local RAG assistant evaluation harness.")
    parser.add_argument("--mode", choices=["simple", "agent", "both"], default="agent",
                        help="simple=tek adım RAG baseline · agent=LangGraph araç ajanı · "
                             "both=ikisi de, aynı sorular")
    parser.add_argument("--limit", type=int, default=0, help="Only run the first N cases.")
    parser.add_argument("--questions", default=str(QUESTIONS_PATH))
    parser.add_argument("--out", default=str(RESULTS_MD_PATH))
    parser.add_argument("--json-out", default=str(RESULTS_JSON_PATH))
    parser.add_argument("--attach", default=None,
                        help="Attach to a running service URL (e.g. http://127.0.0.1:PORT/v1) "
                             "instead of booting Foundry Local from scratch.")
    parser.add_argument("--resume", action="store_true",
                        help="Keep cases already in the results JSON and only run the missing "
                             "ones (robust to interruptions on slow hardware).")
    args = parser.parse_args()

    cases = load_cases(args.questions)
    if args.limit:
        cases = cases[: args.limit]

    # Imported here so the (model-free) unit tests never need Foundry Local.
    from rag.foundry_client import FoundryClient

    if args.attach:
        print(f"Çalışan Foundry servisine bağlanılıyor: {args.attach}")
        client = FoundryClient.attach(args.attach)
    else:
        print("Foundry Local başlatılıyor (ilk açılış birkaç dakika sürebilir)...")
        client = FoundryClient()
    added, failures = ensure_documents_ingested(client)
    print(f"Belgeler hazır (yeni eklenen: {added}).")
    for failure in failures:
        # A document that never made it into the index turns every question about
        # it into "not in my documents" — that must not look like a retrieval bug.
        print(f"  UYARI: {failure['filename']} işlenemedi — "
              f"{failure.get('detail', failure.get('reason'))}")

    modes = ["simple", "agent"] if args.mode == "both" else [args.mode]

    sections: list[dict] = []
    if args.resume and Path(args.json_out).exists():
        sections = json.loads(Path(args.json_out).read_text(encoding="utf-8"))["sections"]
        done = sum(len(s["rows"]) for s in sections)
        print(f"Resume: mevcut {done} sonuç yüklendi; sadece eksik sorular çalıştırılacak.")

    for mode in modes:
        print(f"\n=== Mod: {mode} ===", flush=True)
        section = next((s for s in sections if s["mode"] == mode), None)
        if section is None:
            section = {"mode": mode, "rows": []}
            sections.append(section)
        done_ids = {r["id"] for r in section["rows"]}
        for case in cases:
            if case["id"] in done_ids:
                continue
            row = evaluate_case(case, client, mode)
            section["rows"].append(row)
            save_results(sections, args.out, args.json_out)  # persist after EVERY case
            print(f"  [{row['id']}] {row['verdict']} ({row['latency']:.1f}s) — {row['note']}", flush=True)

    print(f"\nRapor: {args.out}\nJSON : {args.json_out}")


if __name__ == "__main__":
    main()
