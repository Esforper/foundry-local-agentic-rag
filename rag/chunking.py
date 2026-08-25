"""Structure-aware chunking for Turkish regulation / procedure documents.

Why this exists
---------------
The first version split text every N characters. On a *yönetmelik* corpus that
loses the one thing a reader needs to interpret a list — the heading it belongs
to. A chunk that reads

    1) Öğrenme ve öğretme hürriyetini engelleyici ... eylemlerde bulunmak,
    2) Disiplin soruşturmalarının ... engellemek,

is unusable on its own: those items are the *bir haftadan bir aya kadar
uzaklaştırma* offences, but nothing in the chunk says so. Retrieved next to the
*kınama* list, the model cannot tell the two apart and will happily attribute
the wrong penalty.

So we parse the document's own structure first (BÖLÜM → MADDE → a)/b) items),
carry the heading path down into every chunk, and only then pack text up to the
size budget. Each chunk therefore starts with a breadcrumb like

    [MADDE 54 › b) Yükseköğretim kurumundan bir haftadan bir aya kadar uzaklaştırma]

which is embedded together with the body, so the heading also participates in
the similarity search.

Falls back gracefully: a document with no recognizable structure (a flat FAQ, a
plain .txt) is packed by paragraph, still never splitting mid-word.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

from .config import CHUNK_OVERLAP, CHUNK_SIZE

# --- Structural markers ---------------------------------------------------

# "1 / 30", "Sayfa 1 / 1" — pypdf keeps page furniture; it pollutes embeddings.
_PAGE_MARK = re.compile(r"^\s*(?:sayfa\s*)?\d{1,4}\s*/\s*\d{1,4}\s*$", re.IGNORECASE)

# "BİRİNCİ BÖLÜM", "İkinci Kısım"
_PART = re.compile(
    r"^\s*((?:BİRİNCİ|İKİNCİ|ÜÇÜNCÜ|DÖRDÜNCÜ|BEŞİNCİ|ALTINCI|YEDİNCİ|SEKİZİNCİ|"
    r"DOKUZUNCU|ONUNCU|ON\s+\w+)\s+(?:BÖLÜM|KISIM))\b",
    re.IGNORECASE,
)

# "MADDE 54-", "MADDE 1 – (1)", "Madde 28-(1)"
_ARTICLE = re.compile(r"^\s*[\"“]?(MADDE\s+\d{1,3})\s*[-–—]?", re.IGNORECASE)

# "(2) Disiplin suçunun tekerrürü:" — a numbered paragraph of an article.
#
# These matter more than they look. In the disciplinary guide, MADDE 54's
# lettered penalties (a…d) are followed by paragraphs (2)…(10) covering
# procedure, defence rights and appeals. Without this rule the last penalty
# heading, "d) Yükseköğretim kurumundan çıkarma", stayed on the stack and
# labelled 21 further chunks — so a passage about the right to a defence was
# cited as if it were the expulsion clause.
_PARAGRAPH = re.compile(r"^\s*\((\d{1,2})\)\s+(.{2,80}?):")

# "a) Kınama: ..." / "ç) Dekan: ..." — a lettered item that *defines* something.
# The colon is what makes it a heading rather than a list entry.
_LETTER_HEADING = re.compile(r"^\s*([a-zçğıöşü]{1,2})\)\s+(.{2,90}?):\s")

# List entries we must never split in the middle of: "1)", "12.", "a)", "-", "•"
_ITEM_START = re.compile(r"^\s*(?:\(?\d{1,2}[.)]|[a-zçğıöşü]{1,2}\)|[-–—•*])\s")

# Sentence end used as a secondary split point inside an oversized block.
_SENTENCE_END = re.compile(r"(?<=[.!?:;])\s+")

_BREADCRUMB = " › "
_MAX_TITLE_LEN = 70
#: A block shorter than this is a stub (a heading with almost no body of its own).
_STUB_LEN = 120
#: Chunks with less body than this carry no answerable content — drop them.
_MIN_CHUNK_BODY = 40
#: A breadcrumb is trimmed until at least this many characters remain for text.
_MIN_BODY_BUDGET = 300


@dataclass(frozen=True)
class Chunk:
    """One retrievable passage. `text` is what gets embedded (breadcrumb included)."""

    text: str
    section: str | None
    ordinal: int


# --- Normalization --------------------------------------------------------

def normalize(raw: str) -> list[str]:
    """Clean PDF extraction noise and return meaningful lines.

    Drops page markers and blank lines, repairs words hyphenated across a line
    break, and collapses the runs of spaces that justified PDF text leaves
    behind. Line *structure* is preserved — the parser below needs it.
    """
    # "yükseköğre-\ntim" -> "yükseköğretim"
    text = re.sub(r"(\w)-\s*\n\s*(\w)", r"\1\2", raw or "")
    lines: list[str] = []
    for line in text.splitlines():
        line = re.sub(r"[ \t ]+", " ", line).strip()
        if not line or _PAGE_MARK.match(line):
            continue
        lines.append(line)
    return lines


def _is_caps_title(line: str) -> bool:
    """A short, mostly-uppercase line with no closing punctuation — a document title."""
    if len(line) > _MAX_TITLE_LEN or line.endswith((".", ",", ";")):
        return False
    letters = [c for c in line if c.isalpha()]
    if len(letters) < 4:
        return False
    return sum(1 for c in letters if c.isupper()) / len(letters) > 0.85


#: Heading levels, outermost first. The document title is its own level so it
#: can be dropped from the breadcrumb — `source_name` already carries it.
_L_TITLE, _L_PART, _L_ARTICLE, _L_PARAGRAPH, _L_ITEM = 1, 2, 3, 4, 5


def _heading_at(line: str) -> tuple[int, str] | None:
    """Classify `line` as a heading: (level, label). None when it is body text."""
    if m := _PART.match(line):
        return _L_PART, m.group(1).upper()
    if m := _ARTICLE.match(line):
        return _L_ARTICLE, m.group(1).upper()
    if m := _PARAGRAPH.match(line):
        return _L_PARAGRAPH, f"({m.group(1)}) {m.group(2).strip()}"
    if m := _LETTER_HEADING.match(line):
        return _L_ITEM, f"{m.group(1)}) {m.group(2).strip()}"
    if _is_caps_title(line):
        return _L_TITLE, line
    return None


def _breadcrumb(path: list[tuple[int, str]]) -> str | None:
    """Render a heading path for display and for the chunk prefix.

    Leading *document titles* are dropped once a real section exists: they
    duplicate the citation's `source_name` and would otherwise eat ~90
    characters of every chunk's context budget. The check is on the heading's
    level, not its position — dropping whatever happens to be first would strip
    the article number from a document that has no cover title.
    """
    parts = [label for level, label in path if level != _L_TITLE]
    if not parts:
        parts = [label for _, label in path]
    return _BREADCRUMB.join(parts) if parts else None


# --- Parsing into structural blocks --------------------------------------

@dataclass
class _Block:
    path: list[tuple[int, str]]   # (level, label), outermost first
    lines: list[str]

    @property
    def section(self) -> str | None:
        return _breadcrumb(self.path)

    @property
    def body(self) -> str:
        return _join_wrapped(self.lines)


def _join_wrapped(lines: list[str]) -> str:
    """Re-join lines that PDF extraction wrapped mid-sentence.

    A line continues the previous one unless it starts a new list item — that
    keeps enumerations readable while turning wrapped prose back into paragraphs.
    """
    out: list[str] = []
    for line in lines:
        if out and not _ITEM_START.match(line):
            out[-1] = f"{out[-1]} {line}"
        else:
            out.append(line)
    return "\n".join(out)


def parse_blocks(lines: list[str]) -> list[_Block]:
    """Split normalized lines into blocks, each tagged with its heading path.

    A `MADDE` is often preceded by its own one-line title ("Amaç" above
    "MADDE 1 – ..."); we fold that title into the article label so the
    breadcrumb reads `MADDE 1 (Amaç)` instead of a bare number.
    """
    blocks: list[_Block] = []
    # (level, label) pairs. The level must travel with the label: heading levels
    # are sparse (a document with no BÖLÜM jumps 1 → 3), so a heading's depth in
    # this list is not its level, and truncating by list position would nest
    # sibling items under each other.
    stack: list[tuple[int, str]] = []
    current: list[str] = []
    pending_title: str | None = None

    def path() -> list[tuple[int, str]]:
        return list(stack)

    def flush() -> None:
        if current:
            blocks.append(_Block(path=path(), lines=list(current)))
            current.clear()

    for line in lines:
        heading = _heading_at(line)

        # A short, title-cased line right before a MADDE is that article's title.
        if heading is None:
            if len(line) <= _MAX_TITLE_LEN and not line.endswith((".", ",", ";", ":")):
                pending_title = line
            else:
                pending_title = None
            current.append(line)
            continue

        level, label = heading

        # A cover page is a run of consecutive caps lines ("İSTANBUL SAĞLIK VE
        # TEKNOLOJİ" / "ÜNİVERSİTESİ" / "KILAVUZU"). Treat them as one title
        # rather than three sections, each with an empty body.
        if level == _L_TITLE and stack and not current and stack[-1][0] == _L_TITLE:
            stack[-1] = (_L_TITLE, f"{stack[-1][1]} {label}")
            continue

        if level == _L_ARTICLE and pending_title:
            # The title line was appended to the previous block; take it back.
            if current and current[-1] == pending_title:
                current.pop()
            label = f"{label} ({pending_title})"
        pending_title = None

        flush()
        # A heading closes itself and everything nested below it.
        while stack and stack[-1][0] >= level:
            stack.pop()
        stack.append((level, label))
        # The label already leads the chunk as a breadcrumb; repeating the bare
        # heading line in the body would just waste context. Article lines carry
        # text after the label, so only drop a line that *is* the heading.
        if line.strip() != label:
            current.append(line)

    flush()
    return _merge_stubs(b for b in blocks if b.body.strip())


def _merge_stubs(blocks) -> list[_Block]:
    """Fold heading-only blocks into the next block that has real content.

    Without this, a section heading whose body is one short line becomes its own
    near-empty chunk that matches everything weakly and nothing well. The merged
    block is labelled with the two paths' common ancestor — claiming either
    sibling's own heading would attribute half the text to the wrong section.
    """
    out: list[_Block] = []
    for block in blocks:
        if out and len(out[-1].body) < _STUB_LEN:
            previous = out[-1]
            if (path := _merged_path(previous.path, block.path)) is not None:
                out[-1] = _Block(path=path, lines=previous.lines + block.lines)
                continue
        out.append(block)
    return out


def _merged_path(stub: list[tuple[int, str]],
                 following: list[tuple[int, str]]) -> list[tuple[int, str]] | None:
    """Heading path for a stub merged into the block after it, or None to keep both.

    A stub that merely *introduces* the section below it ("MADDE 54-(1) Disiplin
    cezaları şunlardır:" ahead of "a) Kınama") takes the deeper label, because
    that is what the merged text is actually about. Two siblings fall back to
    their shared ancestor — claiming either one's heading would misattribute the
    other's half.
    """
    if not stub:
        return following          # unlabelled preamble ("T.C.", a gazette line)
    if stub == following[: len(stub)]:
        return following          # parent stub introducing its own child
    if following == stub[: len(following)]:
        return stub               # child stub closing under its parent
    return _common_prefix(stub, following) or None


def _common_prefix(a: list[tuple[int, str]], b: list[tuple[int, str]]) -> list[tuple[int, str]]:
    shared: list[tuple[int, str]] = []
    for left, right in zip(a, b):
        if left != right:
            break
        shared.append(left)
    return shared


# --- Packing blocks into size-bounded chunks ------------------------------

def _split_oversized(body: str, limit: int, overlap: int) -> list[str]:
    """Break a single block that exceeds `limit`, preferring natural seams.

    Tries list-item boundaries first, then sentence ends, and only falls back to
    a word boundary — never a mid-word cut.
    """
    units = _units(body, limit)
    pieces: list[str] = []
    current = ""
    for unit in units:
        candidate = f"{current}\n{unit}".strip() if current else unit
        if len(candidate) <= limit:
            current = candidate
            continue
        if current:
            pieces.append(current)
            tail = _tail_words(current, overlap)
            # The overlap is a nicety, not a guarantee: dropping it is better
            # than letting it push the next piece past the size limit.
            if tail and len(tail) + len(unit) + 1 > limit:
                tail = ""
            current = f"{tail}\n{unit}".strip() if tail else unit
        else:
            current = unit
    if current.strip():
        pieces.append(current.strip())
    return pieces


def _units(body: str, limit: int) -> list[str]:
    """Smallest safely-splittable pieces of `body`, each at most `limit` long."""
    units: list[str] = []
    for line in body.split("\n"):
        if len(line) <= limit:
            units.append(line)
            continue
        for sentence in _SENTENCE_END.split(line):
            if len(sentence) <= limit:
                units.append(sentence)
            else:
                units.extend(_hard_wrap(sentence, limit))
    return [u for u in units if u.strip()]


def _hard_wrap(text: str, limit: int) -> list[str]:
    """Last resort: wrap at the last space before `limit` so words stay intact."""
    out: list[str] = []
    while len(text) > limit:
        cut = text.rfind(" ", 0, limit)
        if cut <= 0:
            cut = limit  # a single unbroken token longer than the limit
        out.append(text[:cut].strip())
        text = text[cut:].strip()
    if text:
        out.append(text)
    return out


def _tail_words(text: str, overlap: int) -> str:
    """Last ~`overlap` characters of `text`, starting at a word boundary."""
    if overlap <= 0 or len(text) <= overlap:
        return ""
    tail = text[-overlap:]
    cut = tail.find(" ")
    return tail[cut + 1:].strip() if cut != -1 else tail.strip()


#: A chunk this share of whose lines are bare "Label :" entries is a blank form.
_FORM_LABEL_RATIO = 0.5
#: A form's non-label text is negligible; a definitions article's is not.
_FORM_PROSE_RATIO = 0.4
#: Placeholder runs ("**/**/20**", "***** Fakültesi") mark a template, not content.
_PLACEHOLDER_RATIO = 0.05
_FORM_LABEL = re.compile(r"^[^:]{1,40}:\s*$")
_PLACEHOLDER = re.compile(r"[*_]{2,}|\.{4,}")


def is_boilerplate(text: str) -> bool:
    """True for blank form templates — annex pages, not answerable content.

    The disciplinary guide ends with ~15 pages of forms: "İmza : / Tarih / Saat :
    / Adı Soyadı :", "**/**/20**", "***** Fakültesi". Indexing them costs three
    ways. They answer nothing, they crowd out real passages in the top-k, and —
    the one that actually broke things — a passage made of repeated label pairs
    is a worked example of repetition sitting in the model's context. A 1.7B
    model handed one starts echoing, and the answer collapses into a loop.
    """
    body = text.split("\n", 1)[-1] if text.startswith("[") else text
    lines = [ln.strip() for ln in body.split("\n") if ln.strip()]
    if not lines:
        return True

    # Label-heavy *and* nearly empty of anything else. Both halves are needed:
    # a "Tanımlar" article is also a list of "ANO :" labels, but each one is
    # followed by a real definition, so its non-label text is substantial.
    label_lines = [ln for ln in lines if _FORM_LABEL.match(ln)]
    if len(lines) >= 4 and len(label_lines) / len(lines) >= _FORM_LABEL_RATIO:
        prose = sum(len(ln) for ln in lines if not _FORM_LABEL.match(ln))
        if prose / max(len(body), 1) < _FORM_PROSE_RATIO:
            return True

    placeholder_chars = sum(len(m.group(0)) for m in _PLACEHOLDER.finditer(body))
    return bool(body) and placeholder_chars / len(body) >= _PLACEHOLDER_RATIO


def _prefix(section: str | None, limit: int) -> str:
    """Breadcrumb line placed at the top of a chunk, trimmed to fit its budget.

    A deep path ("… › MADDE 4 (Tanımlar) › b) Bölüm başkanı") can be long enough
    to crowd out the text it is meant to label, so it sheds outer levels until
    it leaves at least `_MIN_BODY_BUDGET` characters for the body.
    """
    if not section:
        return ""
    parts = section.split(_BREADCRUMB)
    while len(parts) > 1 and limit - len(_BREADCRUMB.join(parts)) - 3 < _MIN_BODY_BUDGET:
        parts.pop(0)
    label = _BREADCRUMB.join(parts)
    if limit - len(label) - 3 < _MIN_BODY_BUDGET:
        label = label[: max(limit - _MIN_BODY_BUDGET - 3, 20)].rstrip()
    return f"[{label}]\n"


def chunk_document(raw: str, limit: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> list[Chunk]:
    """Turn a document's raw text into structure-aware, size-bounded chunks.

    Two blocks are merged only when they share the same heading path, so a chunk
    never mixes two articles. Every chunk carries its breadcrumb in the text.
    """
    blocks = parse_blocks(normalize(raw))
    chunks: list[Chunk] = []

    pending: _Block | None = None

    def emit(block: _Block) -> None:
        prefix = _prefix(block.section, limit)
        for piece in _split_oversized(block.body, limit - len(prefix), overlap):
            # Fragments too short to answer anything ("T.C.", a stray date line)
            # and blank form templates only add noise to the index.
            if len(piece.strip()) < _MIN_CHUNK_BODY or is_boilerplate(piece):
                continue
            chunks.append(
                Chunk(text=prefix + piece, section=block.section, ordinal=len(chunks))
            )

    for block in blocks:
        if pending is None:
            pending = block
            continue
        merged_len = len(pending.body) + len(block.body) + 1
        if pending.path == block.path and merged_len + len(_prefix(block.section, limit)) <= limit:
            pending = _Block(path=pending.path, lines=pending.lines + block.lines)
            continue
        emit(pending)
        pending = block

    if pending is not None:
        emit(pending)

    # A document shorter than the noise floor (a one-line note, a tiny .txt)
    # would otherwise be indexed as nothing at all — silently unanswerable.
    if not chunks and blocks:
        whole = "\n".join(b.body for b in blocks).strip()
        if whole:
            chunks.append(Chunk(text=whole, section=blocks[0].section, ordinal=0))
    return chunks
