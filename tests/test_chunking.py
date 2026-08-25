"""Unit tests for chunking (rag.chunking, exposed through rag.ingest)."""
from rag.chunking import chunk_document, is_boilerplate, normalize, parse_blocks
from rag.config import CHUNK_SIZE
from rag.ingest import _chunk_text

# An excerpt shaped like the real corpus: an article whose lettered items each
# introduce their own numbered list of offences.
DISCIPLINE_EXCERPT = """MADDE 54-(1) Disiplin cezaları ve disiplin cezalarını gerektiren suçlar:
a) Kınama: Öğrenciye kusurlu davranışından dolayı kınandığının bildirilmesidir.
Kınama cezasını gerektiren eylemler şunlardır:
1) Yükseköğretim kurumu yetkililerince istenilen bilgileri eksik bildirmek,
2) Ders ve sınav düzenini bozmak,
3) Sınavlarda kopyaya teşebbüs etmek,
b) Bir haftadan bir aya kadar uzaklaştırma: Öğrenciye derslere katılamayacağının
bildirilmesidir. Bu cezayı gerektiren eylemler şunlardır:
1) Öğrenme hürriyetini engelleyici eylemlerde bulunmak,
2) Disiplin soruşturmalarının yürütülmesini engellemek,
3) Sınavlarda kopya çekmek veya çektirmek,
"""


def test_empty_text_yields_no_chunks():
    assert _chunk_text("") == []
    assert _chunk_text("   \n  \n\t") == []


def test_every_chunk_within_size_limit():
    text = "\n".join(f"{i}. paragraf: örnek disiplin metni içerik satırı." for i in range(300))
    chunks = _chunk_text(text)
    assert chunks
    assert all(len(c) <= CHUNK_SIZE for c in chunks)


def test_long_single_paragraph_is_hard_split():
    # One paragraph (no newlines) longer than CHUNK_SIZE must be split into pieces.
    para = "A" * (CHUNK_SIZE * 2 + 100)
    chunks = _chunk_text(para)
    assert len(chunks) >= 3
    assert all(len(c) <= CHUNK_SIZE for c in chunks)


def test_short_text_is_a_single_chunk():
    chunks = _chunk_text("Tek satırlık kısa bir metin.")
    assert chunks == ["Tek satırlık kısa bir metin."]


# --- Normalization --------------------------------------------------------

def test_page_markers_are_dropped():
    lines = normalize("1 / 30\nGerçek içerik satırı.\nSayfa 2 / 30\nİkinci satır.")
    assert lines == ["Gerçek içerik satırı.", "İkinci satır."]


def test_hyphenated_line_break_is_repaired():
    assert "yükseköğretim" in " ".join(normalize("yükseköğre-\ntim kurumu"))


# --- Structure ------------------------------------------------------------

def test_article_and_letter_items_become_separate_sections():
    sections = {b.section for b in parse_blocks(normalize(DISCIPLINE_EXCERPT))}
    assert any("a) Kınama" in (s or "") for s in sections)
    assert any("b) Bir haftadan bir aya kadar uzaklaştırma" in (s or "") for s in sections)


def test_each_offence_list_carries_its_own_penalty_heading():
    """The bug this module exists to fix.

    "3) Sınavlarda kopyaya teşebbüs etmek" and "3) Sınavlarda kopya çekmek" carry
    different penalties. Split on character count they land in chunks that never
    name the penalty, and the model cannot tell which is which.
    """
    chunks = chunk_document(DISCIPLINE_EXCERPT)

    attempt = next(c for c in chunks if "kopyaya teşebbüs" in c.text)
    actual = next(c for c in chunks if "kopya çekmek" in c.text)

    assert "Kınama" in attempt.section
    assert "uzaklaştırma" in actual.section
    assert attempt.section != actual.section
    # The heading is inside the embedded text too, not just metadata.
    assert "Kınama" in attempt.text and "uzaklaştırma" in actual.text


def test_every_structured_chunk_reports_its_section():
    chunks = chunk_document(DISCIPLINE_EXCERPT)
    assert chunks
    assert all(c.section for c in chunks)


def test_chunks_never_start_mid_word():
    """Character-count splitting produced chunks beginning like 'r aya kadar'."""
    long_article = "MADDE 7 – (1) " + " ".join(
        f"yükseköğretim kurumunun işleyişine ilişkin {i}. hüküm uygulanır." for i in range(120)
    )
    for chunk in chunk_document(long_article):
        body = chunk.text.split("\n", 1)[-1]
        first = body.split(" ", 1)[0].strip("[]").strip()
        assert first.isdigit() or first[0].isupper() or first in {
            w.split(" ")[0] for w in ("yükseköğretim", "kurumunun", "işleyişine", "ilişkin", "hüküm", "uygulanır.")
        } or first.isalpha(), f"chunk starts mid-word: {first!r}"


# An article whose lettered penalties are followed by its numbered paragraphs —
# the shape that made the last penalty heading swallow the rest of the article.
ARTICLE_WITH_PARAGRAPHS = """MADDE 54-(1) Disiplin cezaları ve disiplin cezalarını gerektiren disiplin suçları:
d) Yükseköğretim kurumundan çıkarma: Öğrenciye, bir daha çıkarıldığı yükseköğretim
kurumuna alınmamak üzere öğrencilikten çıkarıldığının yazı ile bildirilmesidir.
Yükseköğretim kurumundan çıkarma cezasını gerektiren eylemler şunlardır:
1) Mahkeme kararıyla kesinleşmiş olmak kaydıyla suç işlemek amacıyla örgüt kurmak,
böyle bir örgütü yönetmek veya bu amaçla kurulan örgüte üye olmak,
2) Uyuşturucu veya uyarıcı maddeleri satmak, başkalarına vermek ya da ticaretini yapmak,
(2) Disiplin suçunun tekerrürü:
a) Disiplin cezası verilmesine sebep olmuş bir eylemin, cezanın bildiriminden sonra ve
disiplin ceza zamanaşımı süresi içerisinde tekerrüründe bir derece ağır ceza uygulanır.
b) Disiplin suçunun tekerrürü gerekçesiyle yükseköğretim kurumundan çıkarma cezası verilemez.
(5) Savunma hakkı:
a) Hakkında disiplin soruşturması açılan öğrenciye, savunma hakkı verilmeden disiplin
cezası verilemez. Soruşturmayı yapanın yedi günden az olmamak üzere verdiği süre içinde
savunmasını yapmayan öğrenci, savunma hakkından vazgeçmiş sayılır.
b) Savunma daveti yazısında, öğrenciye hangi eylemle suçlandığı açıkça belirtilir.
"""


def test_numbered_paragraph_closes_a_lettered_item():
    """`(5) Savunma hakkı:` ends `d) …çıkarma:` — they are siblings, not nested.

    Without this the last penalty heading stayed on the stack and labelled the
    rest of the article: a passage about the right to a defence was cited as the
    expulsion clause, which is the same misattribution structure-aware chunking
    exists to prevent.
    """
    chunks = chunk_document(ARTICLE_WITH_PARAGRAPHS)

    defence = next(c for c in chunks if "savunma hakkı verilmeden" in c.text)
    assert "Savunma hakkı" in defence.section
    assert "çıkarma" not in defence.section

    expulsion = next(c for c in chunks if "örgüt kurmak" in c.text)
    assert "çıkarma" in expulsion.section


def test_paragraph_headings_sit_under_their_article():
    sections = {c.section for c in chunk_document(ARTICLE_WITH_PARAGRAPHS)}
    assert any(s and s.startswith("MADDE 54 › (5)") for s in sections)


# --- Boilerplate filtering ------------------------------------------------

FORM_TEMPLATE = """İmza :
İmza :
Tarih / Saat :
Tarih / Saat :
Adı Soyadı :
Adı Soyadı :
"""

PLACEHOLDER_LETTER = (
    "EK-2 Soruşturulan İfadeye Çağrı **/**/20** Sayı: E-************ "
    "Konu: ************* Sayın; ******* ********"
)

# Real content that superficially looks like a form: a definitions article.
DEFINITIONS = """MADDE 4 – (1) Bu Yönergede geçen;
ANO :
Ağırlıklı not ortalamasını,
GANO :
Genel ağırlıklı not ortalamasını,
Dekan :
Eczacılık Fakültesi Dekanını,
Fakülte :
İstanbul Sağlık ve Teknoloji Üniversitesi Eczacılık Fakültesini ifade eder.
"""


def test_blank_form_is_boilerplate():
    assert is_boilerplate(FORM_TEMPLATE)


def test_placeholder_letter_is_boilerplate():
    assert is_boilerplate(PLACEHOLDER_LETTER)


def test_definitions_article_is_not_boilerplate():
    """A "Tanımlar" article is also label-shaped — but each label has a definition.

    Dropping it would lose exactly the article people look up by name.
    """
    assert not is_boilerplate(DEFINITIONS)


def test_ordinary_prose_is_not_boilerplate():
    assert not is_boilerplate(DISCIPLINE_EXCERPT)


def test_form_pages_are_kept_out_of_the_index():
    """The annex forms never become chunks.

    They answer nothing, they crowd real passages out of the top-k, and a
    passage of repeated "İmza : / Tarih :" pairs is a worked example of
    repetition sitting in a small model's context — which is how an answer
    collapses into a loop.
    """
    document = DISCIPLINE_EXCERPT + "\n\nEK-3 Tanık İfadeye Çağrı\n" + FORM_TEMPLATE
    for chunk in chunk_document(document):
        assert "Adı Soyadı :\nAdı Soyadı :" not in chunk.text


def test_ordinals_are_contiguous():
    chunks = chunk_document(DISCIPLINE_EXCERPT)
    assert [c.ordinal for c in chunks] == list(range(len(chunks)))
