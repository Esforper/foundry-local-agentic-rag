"""Pick the sentences that answer the question, out of the passages retrieved.

Why this exists
---------------
Retrieval is the strong component here and generation is the weak one, and the
old shape of the prompt had them the wrong way round: it handed a 1.7B model
~1800 characters of regulation — most of it procedure, definitions and filler —
and asked it to write the answer. Legal Turkish repeats its own phrasing
heavily, and a small model given a page of it starts echoing the phrasing
instead of answering. That is the loop, and it was reached through the *bulk* of
the context, not through its absence.

So this module does the part retrieval already made possible: from the passages
that came back, keep the two or three **sentences** that actually bear on the
question, and drop the rest. No model call, no embedding — the same tokenizer
the retriever indexes with, so "does this sentence answer this question" is
asked in exactly the vocabulary that found the passage.

Two things fall out of it:

* the answer prompt shrinks from ~1800 characters to ~500, which is both less
  prefill and far less material to echo;
* there is now always something correct to show. When generation collapses, the
  interface can print these sentences verbatim (see `as_quote`) — the
  regulation's own words, with the article they came from. A quoted article is a
  worse answer than a good summary and a much better one than "cevap
  üretilemedi".
"""
from __future__ import annotations

import re

from .retrieve import tokenize

#: Sentence boundaries. Turkish legal text numbers its clauses ("1)", "a)"), so
#: those are split points too — an item in a list of offences is a sentence for
#: this purpose, and usually *the* one worth keeping.
_SPLIT = re.compile(r"(?<=[.!?:])\s+|\n+|(?=\s(?:\d{1,2}|[a-zçğıöşü])\)\s)")

#: The breadcrumb `chunking` writes into the head of every chunk. It is a label,
#: not a sentence, and it is already shown beside the answer.
_BREADCRUMB = re.compile(r"^\s*\[[^\]]{0,200}\]\s*")

#: A chapter title the PDF extractor left welded to the front of the first
#: article under it: "Burs Başvurusu, Kesilmesi ve Son Hükümler MADDE 15- (1)
#: Burs veya indirim talep eden…". Seventeen chunks in this corpus start that
#: way, and the damage is not cosmetic — a title is a comma-separated list of
#: topics, so a small model reads one as a list of rules. Asked why a
#: scholarship is cancelled, it answered "1. Burs Başvurusu 2. Burs Kesilmesi
#: 3. Son Hükümler", which is the chapter's table of contents dressed as
#: regulation. The title is dropped; the breadcrumb already carries it.
#:
#: Only a title, never a sentence: the prefix must not end in punctuation that
#: closes a clause, because "j) AGNO: …ifade eder. MADDE 4-" is two sentences
#: and the first one is content.
_GLUED_HEADING = re.compile(r"^(?![Mm][Aa][Dd][Dd][Ee])[^.:;!?]{3,120}?\s(?=MADDE\s*\d+\s*[-–])")

#: A clause item: "a) ...", "3) ...". These are the *content* of a list-shaped
#: rule and they rarely repeat the question's words, so they are found through
#: the line that introduces them rather than on their own.
#: The parentheses matter: "(2)" is a *fıkra*, a self-contained rule that must
#: not be dragged in behind an unrelated list, while "a)" and "3)" are clauses
#: belonging to the sentence above them.
_LIST_ITEM = re.compile(r"^(?:\d{1,2}|[a-zçğıöşü])\)\s")

#: A line that promises a list and does not contain it: "...şu durumlarda sona
#: erer:". On its own it is the emptiest sentence in the article, and it is
#: exactly the one that scores highest, because the question's words are all in
#: it. Selecting it and dropping the items under it was the bug this guards.
_ANNOUNCES_LIST = re.compile(r":\s*$")

#: A sentence needs enough words to state something; below that it is a label
#: the layout left behind ("(2)", "MADDE 16-").
#:
#: This used to be a pair of character limits, 40 to 320, and both were guesses
#: rather than measurements. The floor is what dropped "c) Adli ceza almış
#: olmak," — 26 characters and a fifth of the answer to why a scholarship is
#: cancelled — out of the passage entirely. The ceiling was redundant: `budget`
#: already bounds how much text reaches the model, so all a length ceiling could
#: do was refuse to consider a long sentence that happened to be the answer.
#: Length is not evidence. Word count only rules out fragments that cannot be a
#: sentence at all, and the score decides the rest.
_MIN_WORDS = 4

#: A question that asks for a quantity. Sentences carrying a number answer these
#: and sentences without one almost never do, which is worth more than a small
#: vocabulary overlap.
_ASKS_NUMBER = re.compile(
    r"\b(kaç|yüzde|oran|süre|gün|hafta|ay|yarıyıl|puan|not|en az|en çok|en geç)\b",
    re.IGNORECASE,
)
#: A number that answers something, as opposed to one that labels something.
#: "MADDE 24- (1)" is two digits and no information; "%70" and "yedi gün" are
#: the answer. Matching bare digits scored the article heading above the rule —
#: measured, and it is why this pattern insists on a unit or a percent sign.
_NUMBER_WORD = (r"bir|iki|üç|dört|beş|altı|yedi|sekiz|dokuz|on|on beş|onbeş|yirmi|otuz|"
                r"kırk|elli|altmış|yetmiş|seksen|doksan|yüz")
_UNIT = (r"gün|iş günü|hafta|ay|yıl|yarıyıl|saat|puan|kredi|defa|kez|öğrenci|"
         r"hafta|dönem|derece")
_HAS_NUMBER = re.compile(
    rf"%\s?\d{{1,3}}"
    rf"|\byüzde\s+(?:\d{{1,3}}|{_NUMBER_WORD})\b"
    rf"|\b\d{{1,3}}\s*(?:{_UNIT})\b"
    rf"|\b(?:{_NUMBER_WORD})\s+(?:{_UNIT})\b",
    re.IGNORECASE,
)
#: How much a number is worth when the question asked for one. Deliberately
#: smaller than a full vocabulary match: it breaks ties, it does not override
#: a sentence that is plainly on topic.
_NUMBER_BONUS = 0.25

#: How weak a passage may be, relative to the best one, and still be shown.
#:
#: The scores separate cleanly and the second passage is usually not a weaker
#: answer but a *neighbouring rule*, which for a 1.7B model is worse than
#: nothing: asked whether a cancelled scholarship can be regained, it was given
#: "geri dönemezler" (0.83) followed by the list of cancellation grounds (0.17)
#: and answered "Evet". Measured across the battery, 0.6 keeps every passage
#: that carried an answer and drops the ones that only shared a topic.
_RELATIVE_FLOOR = 0.6

#: For a quantity question, a passage may not introduce a *second* number.
#:
#: Measured, twenty runs of "Disiplin soruşturması en geç kaç gün içinde
#: sonuçlandırılır?": 17 correct, and all three failures answered "on gün".
#: Retrieval and focus were not at fault — "soruşturma en geç otuz gün içinde
#: sonuçlandırılır" was passage one at 1.083. Passage three was a *different*
#: rule that shares almost every word of the question and carries a different
#: number ("...soruşturmanın tamamlandığı günden itibaren on gün"), scoring
#: 0.917. Given both, a 1.7B model sometimes reports the second.
#:
#: Cutting to a single passage fixed that question at 20/20 and cost two others:
#: given one short passage and nothing else, the model took the prompt's "cevap
#: yoksa şunu yaz" escape hatch about half the time — on "Disiplin cezasına kaç
#: gün içinde itiraz edilebilir?" it refused on 18 of 20 runs over a sentence
#: that answers it outright. The hazard was never the second passage; it was the
#: second *number*. So the passages stay and the contradicting figures go.
_DROP_CONFLICTING_NUMBERS = True

#: How much two passages must overlap to count as the same rule twice.
#:
#: Compared whole, and by word, because comparing their opening was both too
#: strict and too loose. The corpus carries the same rule in more than one
#: document — the disciplinary guide restates the regulation almost verbatim —
#: and two copies spend two slots to say one thing; worse, the model refuses
#: outright when shown a rule twice (6/6, measured). But two passages can share
#: an opening and diverge where it matters: the two savunma passages agree for
#: 150 characters and then one adds how the deadline is counted while the other
#: adds how the notice may be sent. Measured over the pairs this corpus actually
#: produces, restatements land at 0.94 and complementary pairs at 0.43 and 0.29.
_SAME_RULE_AT = 0.8
#: Compared without punctuation: the guide bullets a rule the regulation letters
#: ("• Disiplin soruşturmasına…" and "a) Disiplin soruşturmasına…").
_PUNCTUATION = re.compile(r"[^\w\s]", re.UNICODE)


def sentences_of(chunk: dict) -> list[str]:
    """The chunk's text as sentences, in order, without its breadcrumb label.

    Everything is kept, short clauses included. Length is a rule about what may
    be *picked* (see `is_anchor`), not about what exists: "c) Adli ceza almış
    olmak," is 26 characters and it is one fifth of the answer to "burs hangi
    durumlarda kesilir".
    """
    body = _BREADCRUMB.sub("", chunk.get("text") or "")
    out = []
    for raw in _SPLIT.split(body):
        sentence = _GLUED_HEADING.sub("", " ".join((raw or "").split()))
        if len(sentence) >= 3:
            out.append(sentence)
    return out


def is_anchor(sentence: str) -> bool:
    """Whether a sentence may be selected on its own merits."""
    return len(sentence.split()) >= _MIN_WORDS


def run_from(sentences: list[str], index: int, budget: int) -> tuple[int, list[str]]:
    """`sentences[index]` with the clauses it cannot be read without, and where it starts.

    A rule written as a list is split across sentences by the regulation itself:
    one line states the condition and the lines under it are the condition. The
    stated line carries all of the question's vocabulary and therefore all of the
    score, so selecting sentences independently reliably keeps the announcement
    and throws away the answer. This walks the list back together.
    """
    start = index
    if _LIST_ITEM.match(sentences[index]):
        # A clause was picked; the sentence that gives it meaning is above it.
        while start > 0 and _LIST_ITEM.match(sentences[start]):
            start -= 1
        if not _ANNOUNCES_LIST.search(sentences[start]):
            start = index  # nothing introduces it — it stands alone after all
    end = start
    if _ANNOUNCES_LIST.search(sentences[start]):
        while end + 1 < len(sentences) and _LIST_ITEM.match(sentences[end + 1]):
            end += 1

    run: list[str] = []
    used = 0
    for sentence in sentences[start:end + 1]:
        if run and used + len(sentence) > budget:
            break
        run.append(sentence)
        used += len(sentence)
    return start, run


def score_sentence(question_tokens: set[str], sentence: str, wants_number: bool) -> float:
    """Share of the question's vocabulary the sentence carries, plus a number bonus."""
    if not question_tokens:
        return 0.0
    tokens = set(tokenize(sentence))
    overlap = len(question_tokens & tokens) / len(question_tokens)
    if wants_number and _HAS_NUMBER.search(sentence):
        overlap += _NUMBER_BONUS
    return overlap


def focus(question: str, chunks: list[dict], limit: int = 3, budget: int = 900) -> list[dict]:
    """The `limit` passages from `chunks` that best answer `question`.

    A passage is one sentence, or a sentence plus the clauses hanging off it —
    see `run_from`. Returns items shaped like the chunks they came from —
    `text`, `source_name`, `section` — so callers can render them as evidence
    without a second lookup. Falls back to the head of the best chunk when
    nothing scores, because an empty context turns a weak answer into no answer.
    """
    question_tokens = set(tokenize(question))
    wants_number = bool(_ASKS_NUMBER.search(question or ""))

    bodies = [sentences_of(chunk) for chunk in (chunks or [])]
    scored: list[tuple[float, int, int, int]] = []
    for rank, sentences in enumerate(bodies):
        for index, sentence in enumerate(sentences):
            if not is_anchor(sentence):
                continue
            score = score_sentence(question_tokens, sentence, wants_number)
            if score > 0:
                scored.append((score, -rank, rank, index))
    scored.sort(key=lambda item: (item[0], item[1]), reverse=True)
    floor = scored[0][0] * _RELATIVE_FLOOR if scored else 0.0

    picked = _collect([(rank, index) for score, _o, rank, index in scored if score >= floor],
                      chunks, bodies, limit, budget)
    if picked:
        if _DROP_CONFLICTING_NUMBERS and wants_number:
            picked = _agreeing(picked)
        return picked
    # Nothing matched the question's words — keep the best passage's opening so
    # the model still has the retrieved evidence rather than nothing at all.
    # Still passage by passage: a list broken up here reads no better than one
    # broken up above.
    #
    # Marked, because "the retriever's best guess" and "the sentence that
    # answers this" are different things and a caller may need to tell them
    # apart: quoting the first as if it were the second put a form's signature
    # line on screen as the answer to "Merhaba".
    head = [(0, index) for index, s in enumerate(bodies[0] if bodies else [])
            if is_anchor(s)]
    return [item | {"unmatched": True}
            for item in _collect(head, chunks, bodies, limit, budget)]


def asks_number(question: str) -> bool:
    """Whether the question is asking how many, how long, or what share."""
    return bool(_ASKS_NUMBER.search(question or ""))


def figures(text: str) -> list[str]:
    """The quantities a text states, in the order they appear, without repeats.

    Public because the interface wants the same reading of "what number is this
    answer giving" that the selection uses — see `ui.components.answer_card`.
    A reader scanning for the figure should find the one the answer is built on,
    not a different regex's opinion of it.
    """
    seen: list[str] = []
    for match in _HAS_NUMBER.findall(text or ""):
        cleaned = " ".join(match.split())
        if cleaned.lower() not in {s.lower() for s in seen}:
            seen.append(cleaned)
    return seen


def _figures(text: str) -> set[str]:
    """The quantities a passage states, normalised for comparison."""
    return {" ".join(match.lower().split()) for match in _HAS_NUMBER.findall(text or "")}


def _agreeing(picked: list[dict]) -> list[dict]:
    """The best passage, plus those that do not contradict its figure.

    A passage with no quantity in it cannot mislead about the quantity, and one
    that repeats the same figure only corroborates. What gets dropped is the
    neighbouring rule that answers a *different* question with a different
    number — which is the one shape a small model reliably confuses with the
    answer. See `_DROP_CONFLICTING_NUMBERS`.
    """
    stated = _figures(picked[0]["text"])
    if not stated:
        return picked
    return [picked[0]] + [item for item in picked[1:]
                          if _figures(item["text"]) <= stated]


def _key(text: str) -> str:
    """A passage as the set of words that decide whether it restates another.

    Headings and markers are dropped first. The same rule reaches this function
    dressed three ways — bulleted in the guide, lettered in the regulation, and
    lettered *under its subsection heading* — and comparing the raw text lets
    all three through as if they were three rules.

    Letting two through is not a cosmetic waste. Measured, six generations each:
    given the "otuz gün" rule twice, once bulleted and once under "(4)
    Soruşturmanın süresi ve zamanaşımı:", the model refused 6/6; given it once,
    0/6. The heading is not what does it — removing the heading and keeping both
    copies still refuses 6/6. It is the repetition.
    """
    lines = [ln for ln in (text or "").split("\n") if not ln.rstrip().endswith(":")]
    words = _PUNCTUATION.sub(" ", "\n".join(lines).lower()).split()
    if words and len(words[0]) <= 2 and (words[0].isdigit() or words[0].isalpha()):
        words = words[1:]
    return set(words)


def _same_rule(one: set[str], other: set[str]) -> bool:
    """Whether two passages are one rule, restated."""
    if not one or not other:
        return False
    return len(one & other) / len(one | other) >= _SAME_RULE_AT


def _collect(candidates: list[tuple[int, int]], chunks: list[dict],
             bodies: list[list[str]], limit: int, budget: int) -> list[dict]:
    """Grow each candidate sentence into its passage, in the order given."""
    picked: list[dict] = []
    used = 0
    covered: set[tuple[int, int]] = set()
    seen: list[set[str]] = []
    for rank, index in candidates:
        if len(picked) >= limit or used >= budget:
            break
        if (rank, index) in covered:
            continue
        start, run = run_from(bodies[rank], index, budget - used)
        text = "\n".join(run)
        if picked and len(text) > budget - used:
            continue
        same = _key(text)
        if any(_same_rule(same, earlier) for earlier in seen):
            # The same rule, restated in another document. It adds nothing and
            # costs a slot that an unrelated rule then takes.
            covered.update((rank, start + offset) for offset in range(len(run)))
            continue
        seen.append(same)
        covered.update((rank, start + offset) for offset in range(len(run)))
        chunk = chunks[rank]
        picked.append({
            "text": text,
            "source_name": chunk.get("source_name"),
            "section": chunk.get("section"),
            "score": chunk.get("score"),
        })
        used += len(text)
    return picked


def as_context(picked: list[dict], *, labels: bool = True) -> str:
    """The focused sentences as prompt context, each under its article path.

    `labels=False` drops the article paths. They are worth their space when the
    model has several passages to keep apart, and they are a liability when it
    has one: an article's *title* is not a rule, and a model that has run out of
    rope will write from it. Measured — a retry given the single passage under
    "[Kaynak: Burs Yönergesi (1).pdf · MADDE 15 (Burs Başvurusu)]" answered that
    a scholarship is cancelled when "Burs Başvuru Formu tamamlanmadığında",
    which is the heading rearranged into a rule that does not exist. The
    citation shown to the reader comes from the sources list either way.
    """
    parts = []
    for item in picked:
        if not labels:
            parts.append(item["text"])
            continue
        label = item.get("source_name") or ""
        if section := item.get("section"):
            label = f"{label} · {section}"
        parts.append(f"[Kaynak: {label}]\n{item['text']}")
    return "\n\n".join(parts)


#: How a quoted answer introduces itself. Two openings, because two different
#: things happen upstream and the reader is owed the true one. After a collapse
#: the summary genuinely failed and saying so is the honest report. After a
#: refusal it did not: the passage answers the question and the model declined
#: to write it up, so announcing "modelden düzgün bir özet alınamadı" over a
#: perfectly good article reads as breakage where there is none — and on some
#: questions that path is taken half the time.
_QUOTE_OPENING = {
    "collapse": "Modelden düzgün bir özet alınamadı; yönetmeliğin kendi ifadesini aktarıyorum:",
    "refusal": "Yönetmeliğin ilgili maddesi şöyle diyor:",
}


def as_quote(picked: list[dict], *, reason: str = "collapse") -> str:
    """The focused sentences as an answer in their own right.

    Used when generation does not produce a usable answer. It is the regulation
    quoted, so it cannot be wrong about the regulation — and it says which of
    the two things happened rather than pretending to be a summary.
    """
    if not picked:
        return ""
    lines = [_QUOTE_OPENING.get(reason, _QUOTE_OPENING["collapse"]), ""]
    for item in picked:
        label = item.get("section") or item.get("source_name") or "kaynak"
        # A passage may be a rule plus its clauses; each clause keeps its own
        # line, because a list read as a paragraph stops being a list.
        for line in item["text"].split("\n"):
            lines.append(f"> {line}")
        lines.append(f"> — *{label}*")
        lines.append("")
    lines.append("Not: Bu bilgilendirme amaçlıdır, resmî bir görüş değildir.")
    return "\n".join(lines).strip()
