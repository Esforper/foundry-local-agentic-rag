"""Grounding check: is the answer actually supported by the passages it cites?

Two strategies, and why the default changed
-------------------------------------------
The original verifier asked the model: here is the question, the answer and the
context — is the answer supported? That costs a second full pass over the same
context. Measured on this project's CPU-only reference machine that is roughly
40 extra seconds per question, to ask a 1.7B model to grade itself.

The default is now a **lexical grounding check**: split the answer into
sentences, and for each one measure how much of its content vocabulary actually
appears in the retrieved passages. A sentence asserting facts that share almost
no vocabulary with the sources is the signature of a fabricated claim. This
costs nothing, runs in milliseconds, and — unlike self-grading — cannot itself
hallucinate.

It is a heuristic, and it says so: it detects *unsupported vocabulary*, not
false statements. A paraphrase that is entirely correct can score low, which is
why "partial" is reported as a prompt to check the sources rather than a verdict
that the answer is wrong. The LLM verifier remains available via
`verify_with_model` for a side-by-side comparison — the Testler tab runs both so
the trade-off is visible rather than asserted.

Deliberately framework-free. This module is the graph's `verify` node, but it
imports nothing from LangChain or LangGraph: a check that cannot itself fail is
worth more than one that shares a dependency with the thing it is checking.
"""
from __future__ import annotations

import re

import json

from .config import VERIFIER_MAX_TOKENS
from .retrieve import tokenize

_ALLOWED = {"grounded", "partial", "ungrounded"}

_SENTENCE = re.compile(r"(?<=[.!?])\s+|\n+")

#: Boilerplate the assistant is instructed to emit; it is not a factual claim,
#: so grading it against the sources would only add noise.
#: Matched without the "Not:" prefix on purpose. The model wraps the disclaimer
#: in markdown — "### **NOT:**" on one line, "*Bu bilgilendirme amaçlıdır…*" on
#: the next — and the prefixed form then failed to match, so the sentence the
#: prompt *requires* was graded as an unsupported claim and pulled a correct
#: answer down to "1/2 cümle örtüşüyor".
_BOILERPLATE = (
    "bilgilendirme amaçlıdır",
    "resmî bir görüş değildir",
    "yeterli bilgi bulunmuyor",
    "belgelerde yeterli bilgi",
)

#: A sentence with fewer content tokens than this is too short to judge
#: ("Evet.", "Ayrıca:") — skipped rather than counted as unsupported.
_MIN_SENTENCE_TOKENS = 4

#: Share of a sentence's vocabulary that must appear in the context.
_SUPPORTED_AT = 0.60
#: Share of judged sentences that must be supported for a "grounded" verdict.
_GROUNDED_AT = 0.85
_PARTIAL_AT = 0.55


#: A 5-gram repeated this many times is a decoding loop, not emphasis.
#:
#: Three, and counted on *normalised* words — measured. The answer to "Disiplin
#: cezası kaç yıl içinde verilmezse zamanaşımına uğrar?" was the clause
#: "disiplin cezası verme yetkisi zamanaşımına uğrar" three times over, joined
#: by "Yani," and "Bu durumda,", and it reached the user with a green badge:
#: the raw text repeated nothing exactly, because the model bolded the clause
#: and moved a comma, and at 23 tokens with 0.48 diversity it cleared the
#: circling check too. Stripping punctuation and emphasis first makes the three
#: copies identical. Against ten answers known to be good — including a
#: four-item list and two two-sentence answers — the most any of them repeats a
#: 5-gram is once, so the separation is clean.
_REPEAT_LIMIT = 3
_NGRAM = 5
_PUNCTUATION = re.compile(r"[^\w\s]", re.UNICODE)


#: Below this share of distinct characters, a long answer is a character-level
#: collapse ("e3333333333…") rather than prose. Deliberately strict: real prose
#: that merely repeats itself sits around 0.05, and calling that "gibberish"
#: gives the user a note describing the wrong failure.
_MIN_CHAR_DIVERSITY = 0.03
_DIVERSITY_MIN_LEN = 120

#: Below this share of *distinct* content words, a long answer is circling: it
#: keeps rephrasing the question instead of saying anything. Measured over every
#: answer this project has on record — the collapsed ones sit at 0.15-0.32, the
#: healthy ones at 0.50-0.87, so 0.35 separates them with room on both sides.
#:
#: This is the check that catches what the others cannot. The shape that got
#: through: "Devamsızlık, bir öğrencinin bir dersin devamsızlığına ilişkin, bir
#: dersin devamsızlığına göre belirlenir" and four more sentences saying the
#: same thing in a different order. No paragraph repeats exactly (so the block
#: check misses it), the top 5-gram appears exactly three times (so the loop
#: check misses it by one), and every word comes from the retrieved passages —
#: so the grounding check called it 5/5 supported and stamped it green.
_MIN_CONTENT_DIVERSITY = 0.35
#: Short answers are naturally low-diversity; this only judges answers long
#: enough that eight distinct words cannot be prose.
_DIVERSITY_MIN_TOKENS = 40

#: A passage this long, appearing twice, is a duplicated block — the model
#: answered the same thing under two headings rather than looping word by word.
_BLOCK_LEN = 80
_PARAGRAPH_SPLIT = re.compile(r"\n\s*\n")
#: Markdown emphasis and quoting, so the same passage re-quoted compares equal.
_MARKUP = re.compile(r"[\s*>#_-]+")


#: A sentence this long, written twice, is not emphasis. Observed: "Bütünleme
#: sınavına girebilirsiniz. Bu sınav, derslerin tamamlandığı, yarıyıl/yıl sonu
#: sınavlarına girebilirsiniz. Bütünleme sınavına girebilirsiniz." — three
#: sentences, two of them the same, and short enough that neither the block
#: check (paragraphs) nor the diversity check (40+ content words) applies.
_SENTENCE_MIN_LEN = 25


def _repeated_sentence(text: str) -> str | None:
    """A whole sentence the answer says more than once, or None."""
    seen: set[str] = set()
    for sentence in _SENTENCE.split(text):
        normalized = _MARKUP.sub(" ", sentence).strip().lower()
        if len(normalized) < _SENTENCE_MIN_LEN:
            continue
        if normalized in seen:
            return sentence.strip()
        seen.add(normalized)
    return None


def _repeated_block(text: str) -> str | None:
    """A substantial passage that appears more than once, or None.

    Compares paragraphs after collapsing whitespace and markdown emphasis, so
    "> **(5) Savunma hakkı**" and the same line re-quoted count as one block.
    """
    seen: set[str] = set()
    for para in _PARAGRAPH_SPLIT.split(text):
        normalized = _MARKUP.sub(" ", para).strip().lower()
        if len(normalized) < _BLOCK_LEN:
            continue
        if normalized in seen:
            return para.strip()
        seen.add(normalized)
    return None


def degeneracy(answer: str) -> tuple[str, str] | None:
    """Detect a collapsed generation. Returns (kind, evidence) or None if healthy.

    Small models collapse in three shapes, all observed on this corpus:

    * a phrase loop     — "kopya çeken öğrencinin sınav notu, " ×34
    * a character run   — "e33333333333333…"
    * a duplicated block — the same quoted passage repeated under "1." "2." "3."

    None is visible to the grounding check. The loop and the duplicate are built
    entirely from context words, so they score as flawlessly grounded; the
    character run contains no judgeable sentence at all, so it scores as
    "nothing to check". All three need catching here, or a broken answer reaches
    the user wearing a green badge.
    """
    text = (answer or "").strip()
    if not text:
        return None

    # Duplicated block: checked before the others because a model that answers a
    # two-part question by pasting one passage twice is not looping word by word,
    # and saying so gets the user a note that matches what they can see.
    if repeated := _repeated_block(text):
        return "yineleme", repeated[:60]

    # A single sentence said twice. Checked here rather than folded into the
    # block check because a block is a paragraph and this is one line inside one.
    if repeated := _repeated_sentence(text):
        return "yineleme", repeated[:60]

    # Phrase loop first: a long repeated phrase also has low character diversity,
    # so checking diversity first would report every loop as a character run and
    # the note shown to the user would name the wrong failure.
    words = _PUNCTUATION.sub(" ", text.lower()).split()
    if len(words) >= _NGRAM * 2:
        counts: dict[str, int] = {}
        for i in range(len(words) - _NGRAM + 1):
            gram = " ".join(words[i : i + _NGRAM])
            counts[gram] = counts.get(gram, 0) + 1
        phrase, count = max(counts.items(), key=lambda kv: kv[1])
        if count >= _REPEAT_LIMIT:
            return "tekrar", f"{phrase[:60]}… ({count} kez)"

    # Character-level collapse: long, but almost no distinct characters.
    if len(text) >= _DIVERSITY_MIN_LEN and len(set(text)) / len(text) < _MIN_CHAR_DIVERSITY:
        return "karakter", text[:40]

    # Circling: fluent sentences built from a handful of words, rearranged.
    # Checked last because it is the broadest of the four, and the other three
    # name the failure more precisely when they apply.
    tokens = tokenize(text)
    if len(tokens) >= _DIVERSITY_MIN_TOKENS:
        diversity = len(set(tokens)) / len(tokens)
        if diversity < _MIN_CONTENT_DIVERSITY:
            return "dönüşlü", f"{len(set(tokens))} farklı kelime / {len(tokens)}"
    return None


def _judgeable(sentence: str) -> bool:
    low = sentence.lower()
    if any(marker in low for marker in _BOILERPLATE):
        return False
    return len(tokenize(sentence)) >= _MIN_SENTENCE_TOKENS


def check_grounding(answer: str, chunks: list[dict]) -> dict:
    """Lexical grounding check. Returns {verdict, note, supported, judged, unsupported}."""
    if not answer or not chunks:
        return {"verdict": "unknown", "note": "Değerlendirilecek içerik yok.",
                "supported": 0, "judged": 0, "unsupported": []}

    # Checked before grounding: a collapsed generation slips through the lexical
    # check either as "flawlessly grounded" or as "nothing to check".
    if collapse := degeneracy(answer):
        kind, evidence = collapse
        detail = {
            "tekrar": "kendini tekrarlıyor",
            "yineleme": "aynı bölümü birden fazla kez yazmış",
            "karakter": "anlamsız karakter dizisine dönüşmüş",
            "dönüşlü": "aynı birkaç kelimeyi döndürüp duruyor, yeni bir şey söylemiyor",
        }[kind]
        return {
            "verdict": "ungrounded",
            "note": (f'Cevap {detail} ("{evidence}") — model üretimi bozulmuş, '
                     "cevabı kullanmayın. Soruyu tekrar sorun."),
            "supported": 0, "judged": 0, "unsupported": [],
            "method": f"degeneracy:{kind}",
        }

    context_vocab = set()
    for chunk in chunks:
        context_vocab.update(tokenize(chunk.get("text", "")))

    supported = 0
    judged = 0
    unsupported: list[str] = []
    for sentence in _SENTENCE.split(answer):
        sentence = sentence.strip()
        if not sentence or not _judgeable(sentence):
            continue
        judged += 1
        tokens = tokenize(sentence)
        overlap = sum(1 for t in tokens if t in context_vocab) / len(tokens)
        if overlap >= _SUPPORTED_AT:
            supported += 1
        else:
            unsupported.append(sentence[:160])

    if not judged:
        # One short sentence is still an answer. "En az 7 gün süre verilir."
        # carries three content words and was shrugged at as unjudgeable — so
        # the best answers this assistant produces were the ones that got no
        # verdict at all. Grade the whole thing as a single claim instead.
        tokens = tokenize(answer)
        boilerplate = any(marker in answer.lower() for marker in _BOILERPLATE)
        if len(tokens) >= 2 and not boilerplate:
            overlap = sum(1 for t in tokens if t in context_vocab) / len(tokens)
            supported = int(overlap >= _SUPPORTED_AT)
            return {
                "verdict": "grounded" if supported else "ungrounded",
                "note": ("Tek cümlelik cevap; kaynak metinlerdeki ifadelerle örtüşüyor."
                         if supported else
                         "Tek cümlelik cevap ve kaynaklarla örtüşmüyor — kontrol edin."),
                "supported": supported, "judged": 1, "unsupported": [] if supported else [answer[:160]],
                "method": "lexical:tek-cümle",
            }
        return {"verdict": "unknown", "note": "Cevapta denetlenecek iddia yok.",
                "supported": 0, "judged": 0, "unsupported": []}

    ratio = supported / judged
    if ratio >= _GROUNDED_AT:
        verdict = "grounded"
        note = f"{supported}/{judged} cümlenin tamamı kaynak metinlerdeki ifadelerle örtüşüyor."
    elif ratio >= _PARTIAL_AT:
        verdict = "partial"
        note = (f"{supported}/{judged} cümle kaynaklarla örtüşüyor; "
                f"kalanı için kaynakları kontrol edin.")
    else:
        verdict = "ungrounded"
        note = (f"Yalnızca {supported}/{judged} cümle kaynaklarla örtüşüyor — "
                f"cevap büyük ölçüde kaynak dışı olabilir.")
    return {
        "verdict": verdict,
        "note": note,
        "supported": supported,
        "judged": judged,
        "unsupported": unsupported[:3],
        "method": "lexical",
    }

# --- The LLM verifier, kept for comparison --------------------------------
_LLM_SYSTEM_PROMPT = (
    "Sen bir DOĞRULAYICI ajansın. Sana bir SORU, bir CEVAP ve cevabın dayanması gereken "
    "BAĞLAM verilir. Görevin, cevaptaki önemli iddiaların bağlam tarafından desteklenip "
    "desteklenmediğini denetlemek.\n"
    'SADECE şu formatta bir JSON döndür: '
    '{"verdict": "grounded|partial|ungrounded", "note": "kısa Türkçe açıklama"}.\n'
    "grounded = tüm önemli iddialar bağlamda mevcut; "
    "partial = bir kısmı bağlamda yok; "
    "ungrounded = cevap büyük ölçüde bağlam dışı."
)


def _json_object(text: str) -> dict:
    """Best-effort extraction of a JSON object from a model response."""
    start, end = (text or "").find("{"), (text or "").rfind("}")
    if 0 <= start < end:
        try:
            data = json.loads(text[start : end + 1])
            if isinstance(data, dict):
                return data
        except json.JSONDecodeError:
            pass
    return {}


def verify_with_model(chat, question: str, answer: str, chunks: list[dict]) -> dict:
    """Ask the model to grade the answer. Costs a second pass over the context.

    `chat(system_prompt, user_prompt, max_tokens=...) -> str` — any callable of
    that shape, so this stays usable from the graph, from a bare FoundryClient
    and from a test double without either of them knowing about the others.
    """
    context = "\n\n".join(f"[Kaynak: {c['source_name']}] {c['text']}" for c in chunks)
    user = (
        f"SORU: {question}\n\nCEVAP:\n{answer}\n\nBAĞLAM:\n{context}\n\n"
        f"Cevabı bağlama göre değerlendir ve istenen JSON'u döndür."
    )
    obj = _json_object(chat(_LLM_SYSTEM_PROMPT, user, max_tokens=VERIFIER_MAX_TOKENS))
    verdict = str(obj.get("verdict", "unknown")).lower().strip()
    if verdict not in _ALLOWED:
        verdict = "unknown"
    return {"verdict": verdict, "note": str(obj.get("note", "")).strip(), "method": "llm"}
