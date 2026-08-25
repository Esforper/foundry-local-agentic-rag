"""Fact-level grading of evaluation output against the source documents.

`run_eval.py` answers the questions; this module judges those answers. The
heuristic in run_eval ("did it refuse? did it return sources? does one keyword
appear?") cannot tell a correct answer from a fluent wrong one, so every case in
`questions_v2.json` additionally carries:

    expect_facts   - the concrete claims a correct answer must contain, each with
                     `any_of` surface forms (a small model phrases "7 gün" as
                     "yedi gün" just as often)
    expect_sources - which documents retrieval had to surface for the answer to
                     be grounded at all

From those we compute three independent scores per case:

    fact coverage      how much of the document-verified answer was actually said
    source recall      did retrieval find the documents the answer needs
    citation soundness do the "madde N" references in the answer exist in the
                       retrieved context, or did the model invent them

Turkish matching is dotted/dotless-i safe: text and needles are both folded to
plain ASCII before comparison, so "YEDİ GÜN", "Yedi gün" and "yedi gun" match.

CLI (from the project root):
    python -m eval.grade                                   # grade results_v2.json
    python -m eval.grade --results eval/results.json --questions eval/questions.json
"""
from __future__ import annotations

import argparse
import json
import re
import unicodedata
from pathlib import Path

from rag.console import use_utf8_stdout

HERE = Path(__file__).resolve().parent
DEFAULT_RESULTS = HERE / "results_v2.json"
DEFAULT_QUESTIONS = HERE / "questions_v2.json"
DEFAULT_OUT = HERE / "grades_v2.md"
DEFAULT_JSON_OUT = HERE / "grades_v2.json"

# Turkish letters that str.lower() either leaves alone or turns into a combining
# sequence ("İ".lower() == "i̇"), which then fails a naive `in` test.
_FOLD = str.maketrans({
    "ı": "i", "İ": "i", "I": "i", "i": "i",
    "ş": "s", "Ş": "s", "ğ": "g", "Ğ": "g",
    "ü": "u", "Ü": "u", "ö": "o", "Ö": "o", "ç": "c", "Ç": "c",
})

# "madde 27", "md. 54/(1)", "MADDE 13 –", "28. madde", "md 54"
_ARTICLE_RE = re.compile(r"\b(?:madde|md\.?)\s*(\d{1,3})\b|\b(\d{1,3})\s*\.?\s*madde\b")


def fold(text: str) -> str:
    """Lowercase + de-accent so Turkish surface forms compare equal."""
    folded = (text or "").translate(_FOLD).lower()
    folded = unicodedata.normalize("NFKD", folded)
    folded = "".join(ch for ch in folded if not unicodedata.combining(ch))
    folded = re.sub(r"%\s+", "%", folded)  # "% 70" and "%70" are the same claim
    return re.sub(r"\s+", " ", folded)


def _mentions(haystack: str, needle: str) -> bool:
    return fold(needle) in haystack


def article_numbers(text: str) -> set[str]:
    """Every article number referenced in `text` ("madde 27" -> {"27"})."""
    return {m.group(1) or m.group(2) for m in _ARTICLE_RE.finditer(fold(text))}


def grade_facts(row: dict, case: dict) -> dict:
    """Which of the document-verified facts the answer actually contains."""
    answer = fold(row.get("answer", ""))
    hits, misses = [], []
    for fact in case.get("expect_facts") or []:
        found = any(_mentions(answer, form) for form in fact["any_of"])
        (hits if found else misses).append(fact)
    total = len(case.get("expect_facts") or [])
    return {
        "hit": [f["key"] for f in hits],
        "miss": [f["key"] for f in misses],
        "miss_desc": [f["desc"] for f in misses],
        "score": len(hits) / total if total else None,
        "total": total,
    }


def grade_sources(row: dict, case: dict) -> dict:
    """Did retrieval surface the documents this answer depends on?"""
    retrieved = {s["source_name"] for s in row.get("sources") or []}
    expected = case.get("expect_sources") or []
    found = [name for name in expected if name in retrieved]
    return {
        "found": found,
        "missing": [name for name in expected if name not in retrieved],
        "extra": sorted(retrieved - set(expected)),
        "score": len(found) / len(expected) if expected else None,
        "total": len(expected),
    }


def grade_citations(row: dict) -> dict:
    """Article numbers cited in the answer that never appear in the context.

    A cited number missing from every retrieved chunk means the model produced it
    from parametric memory rather than the documents — the exact failure mode a
    grounded assistant must not have.
    """
    context = fold("\n".join(s.get("text", "") for s in row.get("sources") or []))
    cited = article_numbers(row.get("answer", ""))
    if not cited:
        return {"cited": [], "unsupported": [], "score": None}
    supported = {n for n in cited if n in article_numbers(context)}
    unsupported = sorted(cited - supported, key=int)
    return {
        "cited": sorted(cited, key=int),
        "unsupported": unsupported,
        "score": len(supported) / len(cited),
    }


def grade_row(row: dict, case: dict) -> dict:
    """Full grade for one answered case."""
    refused = bool(row.get("refused"))
    expect_refusal = bool(case.get("expect_refusal"))
    refusal_ok = refused == expect_refusal

    facts = grade_facts(row, case) if not expect_refusal else {
        "hit": [], "miss": [], "miss_desc": [], "score": None, "total": 0
    }
    sources = grade_sources(row, case) if not expect_refusal else {
        "found": [], "missing": [], "extra": [], "score": None, "total": 0
    }
    citations = grade_citations(row) if not expect_refusal else {
        "cited": [], "unsupported": [], "score": None
    }

    if not refusal_ok:
        verdict = "❌"
    elif expect_refusal:
        verdict = "✅"
    elif (facts["score"] or 0) >= 0.99 and not citations["unsupported"]:
        verdict = "✅"
    elif (facts["score"] or 0) >= 0.5:
        verdict = "🟡"
    else:
        verdict = "❌"

    return {
        "id": row["id"], "mode": row["mode"], "difficulty": case.get("difficulty", ""),
        "hops": case.get("hops", 0), "question": row["question"],
        "latency": row.get("latency", 0.0), "refusal_ok": refusal_ok,
        "expect_refusal": expect_refusal, "refused": refused,
        "facts": facts, "sources": sources, "citations": citations,
        "verdict": verdict,
    }


def _mean(values: list[float]) -> float | None:
    real = [v for v in values if v is not None]
    return sum(real) / len(real) if real else None


def summarize(grades: list[dict]) -> dict:
    return {
        "total": len(grades),
        "ok": sum(1 for g in grades if g["verdict"] == "✅"),
        "partial": sum(1 for g in grades if g["verdict"] == "🟡"),
        "fail": sum(1 for g in grades if g["verdict"] == "❌"),
        "fact_coverage": _mean([g["facts"]["score"] for g in grades]),
        "source_recall": _mean([g["sources"]["score"] for g in grades]),
        "citation_soundness": _mean([g["citations"]["score"] for g in grades]),
        "unsupported_citations": sum(len(g["citations"]["unsupported"]) for g in grades),
        "avg_latency": _mean([g["latency"] for g in grades if g["latency"] > 0]),
    }


def _pct(value: float | None) -> str:
    return "—" if value is None else f"{value * 100:.0f}%"


def render_markdown(sections: list[dict]) -> str:
    lines = [
        "# Olgu Düzeyinde Değerlendirme (grade.py)",
        "",
        "Cevaplar, belgelerden okunarak yazılmış `expect_facts` / `expect_sources` "
        "alanlarıyla karşılaştırılır.",
        "",
        "| Ölçüt | Anlamı |",
        "|---|---|",
        "| **Olgu kapsamı** | Doğru cevabın içermesi gereken somut olguların kaçı söylendi |",
        "| **Kaynak isabeti** | Cevabın dayanması gereken belgelerin kaçı getirildi |",
        "| **Atıf sağlamlığı** | Cevaptaki \"madde N\" atıflarının kaçı getirilen bağlamda gerçekten var |",
        "",
    ]

    lines += ["## Mod karşılaştırması", "",
              "| Mod | ✅ | 🟡 | ❌ | Olgu kapsamı | Kaynak isabeti | Atıf sağlamlığı | Dayanaksız atıf | Ort. gecikme |",
              "|---|---|---|---|---|---|---|---|---|"]
    for section in sections:
        s = summarize(section["grades"])
        latency = "—" if s["avg_latency"] is None else f"{s['avg_latency']:.0f} sn"
        lines.append(
            f"| `{section['mode']}` | {s['ok']} | {s['partial']} | {s['fail']} | "
            f"{_pct(s['fact_coverage'])} | {_pct(s['source_recall'])} | "
            f"{_pct(s['citation_soundness'])} | {s['unsupported_citations']} | {latency} |"
        )
    lines.append("")

    for section in sections:
        lines += [f"## Mod: `{section['mode']}` — soru bazında", "",
                  "| # | Zorluk | Belge | Sonuç | Olgu | Kaynak | Atıf | Gecikme | Eksik olgular |",
                  "|---|---|---|---|---|---|---|---|---|"]
        for g in section["grades"]:
            missing = ", ".join(g["facts"]["miss"]) or "—"
            unsupported = ", ".join(g["citations"]["unsupported"])
            cite = _pct(g["citations"]["score"])
            if unsupported:
                cite += f" ⚠️ md.{unsupported}"
            lines.append(
                f"| {g['id']} | {g['difficulty']} | {g['hops']} | {g['verdict']} | "
                f"{g['facts']['hit'].__len__()}/{g['facts']['total']} | "
                f"{g['sources']['found'].__len__()}/{g['sources']['total']} | {cite} | "
                f"{g['latency']:.0f}s | {missing} |"
            )
        lines += ["", "<details><summary>Eksik olguların açıklaması</summary>", ""]
        for g in section["grades"]:
            if not g["facts"]["miss_desc"] and not g["sources"]["missing"]:
                continue
            lines.append(f"**[{g['id']}]** {g['question'][:90]}")
            for desc in g["facts"]["miss_desc"]:
                lines.append(f"- ❌ söylenmedi: {desc}")
            for src in g["sources"]["missing"]:
                lines.append(f"- 📄 getirilemedi: {src}")
            lines.append("")
        lines += ["</details>", ""]
    return "\n".join(lines)


def grade_all(results: dict, cases: list[dict]) -> list[dict]:
    """Grade every section of a run_eval results payload."""
    by_id = {c["id"]: c for c in cases}
    sections = []
    for section in results["sections"]:
        grades = [grade_row(row, by_id[row["id"]]) for row in section["rows"]
                  if row["id"] in by_id and not row.get("guarded")]
        sections.append({"mode": section["mode"], "grades": grades})
    return sections


def main() -> None:
    use_utf8_stdout()
    parser = argparse.ArgumentParser(description="Grade eval output against document-verified facts.")
    parser.add_argument("--results", default=str(DEFAULT_RESULTS))
    parser.add_argument("--questions", default=str(DEFAULT_QUESTIONS))
    parser.add_argument("--out", default=str(DEFAULT_OUT))
    parser.add_argument("--json-out", default=str(DEFAULT_JSON_OUT))
    args = parser.parse_args()

    results = json.loads(Path(args.results).read_text(encoding="utf-8"))
    cases = json.loads(Path(args.questions).read_text(encoding="utf-8"))["cases"]

    sections = grade_all(results, cases)
    Path(args.out).write_text(render_markdown(sections), encoding="utf-8")
    Path(args.json_out).write_text(
        json.dumps(
            {"sections": [{"mode": s["mode"], "summary": summarize(s["grades"]),
                           "grades": s["grades"]} for s in sections]},
            ensure_ascii=False, indent=2,
        ),
        encoding="utf-8",
    )

    for section in sections:
        s = summarize(section["grades"])
        print(f"[{section['mode']}] ✅{s['ok']} 🟡{s['partial']} ❌{s['fail']} | "
              f"olgu {_pct(s['fact_coverage'])} · kaynak {_pct(s['source_recall'])} · "
              f"atıf {_pct(s['citation_soundness'])} "
              f"(dayanaksız: {s['unsupported_citations']})")
    print(f"\nRapor: {args.out}\nJSON : {args.json_out}")


if __name__ == "__main__":
    main()
