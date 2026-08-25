"""Retrieval-only diagnostic: what does the retriever hand the model, per question?

A wrong answer has two very different causes, and the end-to-end eval cannot tell
them apart:

  * retrieval never surfaced the passage  -> no prompt or agent can fix it
  * retrieval found it, generation lost it -> a prompt/model problem

This probe isolates the first. It only calls the embedding model (seconds, not
minutes — no chat completion), so it can be re-run after every retrieval change
to see the effect immediately.

Per question it reports:
    top-1 score        the value MIN_RELEVANCE gates on
    source recall      how many `expect_sources` documents appear in top-k
    rank of each       where the needed document first shows up (∞ = not in top-k)

CLI (from the project root, Foundry Local running):
    python -m eval.retrieval_probe --attach http://127.0.0.1:PORT/v1
    python -m eval.retrieval_probe --attach ... --k 8      # does a wider net help?
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from rag.console import use_utf8_stdout
from rag.config import MIN_RELEVANCE, TOP_K
from rag.retrieve import get_top_chunks

HERE = Path(__file__).resolve().parent
DEFAULT_QUESTIONS = HERE / "questions_v2.json"
DEFAULT_OUT = HERE / "retrieval_probe.md"


def probe_case(case: dict, client, k: int) -> dict:
    """Run retrieval for one question and locate the expected documents in the ranking."""
    chunks = get_top_chunks(case["question"], client, k=k)
    ranked_sources = [c["source_name"] for c in chunks]

    ranks = {}
    for name in case.get("expect_sources") or []:
        ranks[name] = ranked_sources.index(name) + 1 if name in ranked_sources else None

    top_score = chunks[0]["score"] if chunks else 0.0
    expected = case.get("expect_sources") or []
    found = [n for n, r in ranks.items() if r is not None]
    return {
        "id": case["id"],
        "difficulty": case.get("difficulty", ""),
        "question": case["question"],
        "expect_refusal": bool(case.get("expect_refusal")),
        "top_score": top_score,
        "passes_gate": top_score >= MIN_RELEVANCE,
        "ranks": ranks,
        "recall": len(found) / len(expected) if expected else None,
        "hits": [
            {"source": c["source_name"], "score": round(c["score"], 3),
             "preview": c["text"][:120].replace("\n", " ")}
            for c in chunks
        ],
    }


def render_markdown(rows: list[dict], k: int) -> str:
    lines = [
        "# Getirme (Retrieval) Teşhisi",
        "",
        f"`TOP_K={k}` · `MIN_RELEVANCE={MIN_RELEVANCE}` · yalnızca embedding çağrısı yapılır.",
        "",
        "Bir cevabın yanlış olmasının iki farklı sebebi vardır: (a) doğru parça hiç "
        "getirilmedi, (b) getirildi ama model kullanamadı. Bu tablo (a)'yı ölçer — "
        "**beklenen belge getirilmediyse hiçbir prompt/ajan iyileştirmesi o soruyu kurtaramaz.**",
        "",
        "| # | Zorluk | En iyi skor | Eşiği geçti | Kaynak isabeti | Beklenen belgelerin sırası |",
        "|---|---|---|---|---|---|",
    ]
    for r in rows:
        gate = "✅" if r["passes_gate"] else "🚫 ret"
        if r["expect_refusal"]:
            gate = "✅ (ret bekleniyor)" if not r["passes_gate"] else "❌ (ret bekleniyordu)"
        recall = "—" if r["recall"] is None else f"{r['recall'] * 100:.0f}%"
        ranks = ", ".join(
            f"{name[:34]}: {'#' + str(rank) if rank else '**yok**'}"
            for name, rank in r["ranks"].items()
        ) or "—"
        lines.append(
            f"| {r['id']} | {r['difficulty']} | {r['top_score']:.3f} | {gate} | {recall} | {ranks} |"
        )

    lines += ["", "<details><summary>Getirilen parçalar (sıralı)</summary>", ""]
    for r in rows:
        lines.append(f"**[{r['id']}]** {r['question'][:100]}")
        for i, hit in enumerate(r["hits"], 1):
            lines.append(f"{i}. `{hit['score']}` **{hit['source']}** — {hit['preview']}…")
        lines.append("")
    lines.append("</details>")
    return "\n".join(lines)


def main() -> None:
    use_utf8_stdout()
    parser = argparse.ArgumentParser(description="Retrieval-only diagnostic.")
    parser.add_argument("--questions", default=str(DEFAULT_QUESTIONS))
    parser.add_argument("--out", default=str(DEFAULT_OUT))
    parser.add_argument("--k", type=int, default=TOP_K)
    parser.add_argument("--attach", default=None,
                        help="Attach to a running Foundry service (http://127.0.0.1:PORT/v1).")
    args = parser.parse_args()

    from rag.foundry_client import FoundryClient
    client = FoundryClient.attach(args.attach) if args.attach else FoundryClient()

    cases = json.loads(Path(args.questions).read_text(encoding="utf-8"))["cases"]
    rows = [probe_case(c, client, args.k) for c in cases if c["question"].strip()]

    Path(args.out).write_text(render_markdown(rows, args.k), encoding="utf-8")
    for r in rows:
        recall = "—" if r["recall"] is None else f"{r['recall'] * 100:.0f}%"
        print(f"[{r['id']}] top={r['top_score']:.3f} recall={recall} "
              f"{'geçti' if r['passes_gate'] else 'REDDEDİLDİ'}")
    print(f"\nRapor: {args.out}")


if __name__ == "__main__":
    main()
