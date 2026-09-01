"""Display logic for the article path and the passage highlight.

Both are small, both are the design's load-bearing detail, and both have
already been wrong once: the highlight lost its regex backreference and
rendered every matched word as a control character, and the path was trimmed
from the wrong end, throwing away the article number that identifies the rule.
"""
from __future__ import annotations

from ui.components import _highlight, _query_terms, short_path, spine_row, tr_upper


# --- Turkish casing --------------------------------------------------------

def test_dotted_and_dotless_i_uppercase_correctly():
    """CSS text-transform and str.upper() both get this wrong."""
    assert tr_upper("her biri") == "HER BİRİ"
    assert tr_upper("sınav") == "SINAV"
    assert "BIRI" not in tr_upper("her biri farklı")


# --- Article path ----------------------------------------------------------

def test_a_short_path_is_left_alone():
    assert short_path("MADDE 54 › a) Kınama") == "MADDE 54 › a) Kınama"


def test_only_the_two_most_specific_levels_are_kept():
    """The document title above them repeats the file name shown underneath."""
    path = "İSTANBUL ÜNİVERSİTESİ › DÖRDÜNCÜ BÖLÜM › MADDE 27 (Kopya)"
    assert short_path(path) == "DÖRDÜNCÜ BÖLÜM › MADDE 27 (Kopya)"


def test_a_long_path_keeps_the_article_number():
    """Trimming from the front would drop the one part that identifies the rule."""
    path = "MADDE 54 › b) Yükseköğretim kurumundan bir haftadan bir aya kadar uzaklaştırma"
    short = short_path(path)
    assert short.startswith("MADDE 54 › b)")
    assert short.endswith("…")
    assert len(short) <= 64


def test_a_chunk_without_a_path_says_so_rather_than_showing_nothing():
    row = spine_row(None, "gövde")
    assert "madde yolu yok" in row
    assert "dp-unpathed" in row


def test_the_document_name_is_dropped_when_it_would_repeat_itself():
    """Inside one document's outline every row would carry the same file name."""
    assert "dp-spine-doc" not in spine_row("MADDE 5", "gövde")
    assert "dp-spine-doc" in spine_row("MADDE 5", "gövde", "Yönetmelik.pdf")


# --- Passage highlight -----------------------------------------------------

def test_matched_terms_are_wrapped_not_replaced():
    """The bug this test exists for: the match came back as chr(1)."""
    out = _highlight("Sınav kuralları", ["sınav"])
    assert '<mark class="dp-hit">Sınav</mark> kuralları' == out
    assert "\x01" not in out


def test_matching_ignores_turkish_case():
    out = _highlight("SINAVLARDA ÖĞRENCİLERİN", _query_terms("öğrenciler sınav"))
    assert '<mark class="dp-hit">SINAV</mark>' in out
    assert '<mark class="dp-hit">ÖĞRENCİLER</mark>' in out


def test_the_passage_is_escaped_before_it_is_marked():
    """Retrieved text is document content, not markup."""
    out = _highlight("<script>alert(1)</script> sınav", ["sınav"])
    assert "<script>" not in out
    assert "&lt;script&gt;" in out


def test_a_question_with_no_usable_terms_still_renders():
    assert _highlight("Bir metin", []) == "Bir metin"


def test_stopwords_are_not_highlighted():
    assert "hangi" not in _query_terms("hangi kurallara uymak zorundadır")
