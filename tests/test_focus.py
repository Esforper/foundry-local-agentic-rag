"""Sentence selection: the part that lets a weak model answer at all.

Retrieval finds the right article; these tests pin that the right *sentence*
comes out of it, because that sentence is both what the model is shown and what
gets quoted when the model cannot summarise it.
"""
from rag.focus import as_context, as_quote, focus, sentences_of

MADDE_27 = {
    "text": "[DÖRDÜNCÜ BÖLÜM › MADDE 27 (Kopya)] MADDE 27 - (1) Bir öğrencinin sınavlarda "
            "kopya çektiği yönünde şüphe oluşursa, Yükseköğretim Kurumları Öğrenci Disiplin "
            "Yönetmeliği hükümlerince öğrenci hakkında disiplin işlemi yapılır. "
            "(2) Kopya çeken öğrenciye, aldığı disiplin cezasının yanı sıra sıfır notu verilir. "
            "(3) Bu maddenin uygulanmasına ilişkin esaslar Senato tarafından belirlenir.",
    "source_name": "Yönetmelik.pdf",
    "section": "MADDE 27 (Kopya)",
    "score": 0.59,
}
MADDE_24 = {
    "text": "[MADDE 24 (Devam)] MADDE 24- (1) Üniversitede derslere devam zorunludur. "
            "Öğrencilerin teorik derslerin en az %70'ine, uygulamalı derslerin ve "
            "laboratuvarların en az %80'ine devamları zorunludur. "
            "Devam durumu ilgili öğretim elemanı tarafından izlenir.",
    "source_name": "Yönetmelik.pdf",
    "section": "MADDE 24 (Devam)",
    "score": 0.55,
}


def test_the_breadcrumb_is_not_treated_as_a_sentence():
    """It is a label the chunker wrote, and it is already shown beside the answer."""
    assert not any(s.startswith("[DÖRDÜNCÜ") for s in sentences_of(MADDE_27))


def test_the_sentence_that_answers_comes_first():
    picked = focus("Sınavda kopya çeken öğrenciye hangi ceza verilir?", [MADDE_27])

    assert "sıfır notu verilir" in picked[0]["text"]
    assert picked[0]["section"] == "MADDE 27 (Kopya)"


def test_a_question_asking_for_a_number_prefers_the_sentence_carrying_one():
    picked = focus("Teorik derslere en az yüzde kaç devam zorunludur?", [MADDE_24])

    assert "%70" in picked[0]["text"]


def test_the_selection_stays_inside_its_budget():
    """The budget is the contract: whatever the passages are, the model sees a
    few hundred characters of them. The bulk is what it used to echo."""
    picked = focus("Sınavda kopya çeken öğrenciye hangi ceza verilir?",
                   [MADDE_27, MADDE_24], limit=3, budget=600)

    assert len(picked) <= 3
    assert sum(len(item["text"]) for item in picked) <= 600
    assert "sıfır notu verilir" in picked[0]["text"], "and the answer is still in it"


def test_nothing_matching_still_yields_the_best_passage_rather_than_nothing():
    """An empty context turns a weak answer into no answer."""
    picked = focus("zeplin", [MADDE_27])

    assert picked and picked[0]["source_name"] == "Yönetmelik.pdf"


def test_the_quote_names_the_article_and_says_it_is_a_quote():
    picked = focus("Sınavda kopya çeken öğrenciye hangi ceza verilir?", [MADDE_27])
    quoted = as_quote(picked)

    assert "sıfır notu verilir" in quoted
    assert "MADDE 27" in quoted
    assert "alıntı" in quoted.lower() or "ifadesini" in quoted.lower()


def test_an_empty_selection_quotes_nothing_rather_than_inventing_a_frame():
    assert as_quote([]) == ""

MADDE_16 = {
    "text": "[DÖRDÜNCÜ BÖLÜM › MADDE 16 (Bursun Kesilmesi)] MADDE 16- (1) YKS Başarı "
            "Bursu hariç Üniversite tarafından verilen burslar aşağıdaki şu durumlarda "
            "sona erer: a) Yabancı dil hazırlık sınıfını iki dönemde başarı ile "
            "tamamlayamama, b) Yükseköğrenim Kurumundan uzaklaştırma cezası almış olmak, "
            "c) Adli ceza almış olmak, d) Normal öğrenim süresi içerisinde mezun "
            "olunmaması. (2) Yaz okulunda alınan dersler, dersin alındığı yarıyılın not "
            "ortalamasının hesabında değerlendirilir.",
    "source_name": "Yönetmelik.pdf",
    "section": "MADDE 16 (Bursun Kesilmesi)",
    "score": 0.62,
}


def test_a_short_clause_is_not_lost_for_being_short():
    """'c) Adli ceza almış olmak,' is 26 characters and a quarter of the answer."""
    assert any(s.startswith("c) Adli ceza") for s in sentences_of(MADDE_16))


def test_the_clauses_come_with_the_rule_that_introduces_them():
    """The introduction carries every word of the question and none of the answer.

    Scored sentence by sentence it wins alone and the list is discarded, which is
    exactly what shipped: the assistant answered 'burslar şu durumlarda sona
    erer:' and stopped. The clauses are the answer.
    """
    picked = focus("Burs hangi durumlarda kesilir?", [MADDE_16])
    context = "\n".join(item["text"] for item in picked)

    assert "sona erer:" in context
    for clause in ("a) Yabancı dil", "b) Yükseköğrenim", "c) Adli ceza", "d) Normal öğrenim"):
        assert clause in context, f"{clause} düştü"


def test_a_clause_picked_on_its_own_brings_its_introduction_with_it():
    """Read alone, 'c) Adli ceza almış olmak' does not say what happens."""
    picked = focus("Adli ceza alan öğrencinin bursu ne olur?", [MADDE_16])

    assert "sona erer:" in picked[0]["text"]


def test_an_unrelated_fikra_is_not_dragged_in_behind_the_list():
    """'(2)' is a rule of its own; only 'a)'-style clauses belong to the line above."""
    picked = focus("Burs hangi durumlarda kesilir?", [MADDE_16])

    assert "Yaz okulunda" not in picked[0]["text"]


def test_the_quote_keeps_each_clause_on_its_own_line():
    """A list run together as a paragraph stops being readable as a list."""
    quoted = as_quote(focus("Burs hangi durumlarda kesilir?", [MADDE_16]))

    assert "> a) Yabancı dil" in quoted
    assert "> c) Adli ceza" in quoted


MADDE_54_4 = {
    "text": "[MADDE 54 › (4) Soruşturmanın süresi] a) Disiplin soruşturmasına, disipline "
            "konu olay öğrenilince derhal başlanılır ve soruşturma en geç otuz gün içinde "
            "sonuçlandırılır.",
    "source_name": "Yönetmelik.pdf", "section": "MADDE 54 › (4)", "score": 0.76,
}
KILAVUZ_AYNI_KURAL = {
    "text": "[2. SORUŞTURMA AÇILMASI] • Disiplin soruşturmasına, disipline konu olay "
            "öğrenilince derhal başlanılır ve soruşturma en geç otuz gün içinde "
            "sonuçlandırılır.",
    "source_name": "Kılavuz.pdf", "section": "2. SORUŞTURMA AÇILMASI", "score": 0.81,
}
MADDE_54_9 = {
    "text": "[MADDE 54 › (9) Karar süreleri] ç) Disiplin cezası vermeye yetkili amirler "
            "kınama cezalarına soruşturmanın tamamlandığı günden itibaren en geç on gün "
            "içinde karar verirler.",
    "source_name": "Yönetmelik.pdf", "section": "MADDE 54 › (9)", "score": 0.62,
}


def test_a_quantity_question_is_not_shown_a_second_number():
    """Measured over twenty runs: 17 correct, and all three failures said "on gün".

    Retrieval and focus both did their job — "otuz gün" was passage one. Passage
    three was a different rule sharing nearly every word of the question and
    carrying a different number, and the model sometimes reported that one
    instead. The passage stays out; its neighbours without a competing figure
    do not, because cutting the context to one passage made the model refuse
    over questions it had been answering.
    """
    picked = focus("Disiplin soruşturması en geç kaç gün içinde sonuçlandırılır?",
                   [KILAVUZ_AYNI_KURAL, MADDE_54_4, MADDE_54_9])

    context = " ".join(item["text"] for item in picked)

    assert "otuz gün" in context
    assert "on gün" not in context, "the neighbouring rule's figure must not appear"


def test_the_same_rule_from_two_documents_takes_one_slot_not_two():
    """The guide restates the regulation almost verbatim; two copies say one thing."""
    picked = focus("Disiplin soruşturması nasıl yürütülür?",
                   [KILAVUZ_AYNI_KURAL, MADDE_54_4, MADDE_54_9])
    texts = [item["text"] for item in picked]

    assert sum("otuz gün içinde sonuçlandırılır" in t for t in texts) == 1


def test_a_list_question_is_not_cut_to_one_passage():
    """Only quantity questions have one answer; "hangi durumlarda" does not."""
    picked = focus("Burs hangi durumlarda kesilir?", [MADDE_16])

    assert "c) Adli ceza" in picked[0]["text"]


MADDE_54_4_BASLIKLI = {
    "text": "[MADDE 54 › (4)] (4) Soruşturmanın süresi ve zamanaşımı: a) Disiplin "
            "soruşturmasına, disipline konu olay öğrenilince derhal başlanılır ve "
            "soruşturma en geç otuz gün içinde sonuçlandırılır.",
    "source_name": "Yönetmelik.pdf", "section": "MADDE 54 › (4)", "score": 0.76,
}


def test_the_same_rule_under_a_heading_is_still_the_same_rule():
    """Measured, six generations each: given the "otuz gün" rule twice — once
    bulleted, once under "(4) Soruşturmanın süresi ve zamanaşımı:" — the model
    refused 6/6; given it once, 0/6. Removing the heading and keeping both
    copies still refused 6/6, so it is the repetition, not the heading.
    """
    picked = focus("Disiplin soruşturması en geç kaç gün içinde sonuçlandırılır?",
                   [KILAVUZ_AYNI_KURAL, MADDE_54_4_BASLIKLI])

    assert len(picked) == 1
