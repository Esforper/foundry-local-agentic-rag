"""The grounding check: does the answer actually come from the passages?

The three collapse shapes below are not hypothetical — each was observed on
qwen3-1.7b on this corpus, and each one passed the plain lexical check before it
was detected on its own terms. A broken answer wearing a green badge is worse
than a broken answer.
"""
from rag.verify import check_grounding, degeneracy, verify_with_model


def test_grounding_flags_unsupported_answer():
    chunks = [{"text": "Kopya çeken öğrenciye kınama cezası verilir.", "source_name": "S"}]
    result = check_grounding(
        "Öğrenciye tazminat ödetilir ve diploması iptal edilerek sicili silinir.", chunks
    )
    assert result["verdict"] == "ungrounded"
    assert result["judged"] >= 1


def test_grounding_accepts_supported_answer():
    chunks = [{"text": "Kopya çeken öğrenciye kınama cezası verilir.", "source_name": "S"}]
    result = check_grounding("Kopya çeken öğrenciye kınama cezası verilir.", chunks)
    assert result["verdict"] == "grounded"


def test_grounding_ignores_boilerplate_footer():
    chunks = [{"text": "Kopya çeken öğrenciye kınama cezası verilir.", "source_name": "S"}]
    result = check_grounding(
        "Kopya çeken öğrenciye kınama cezası verilir.\n"
        "Not: Bu bilgilendirme amaçlıdır, resmî bir görüş değildir.",
        chunks,
    )
    assert result["judged"] == 1  # the footer is not graded as a factual claim


def test_grounding_catches_degenerate_repetition():
    """A looped answer is built from context words, so grounding alone passes it.

    Observed on qwen3-1.7b at temperature 0.1: the answer collapsed into
    "kopya çeken öğrencinin sınav notu" repeated a dozen times and the lexical
    check scored it 1/1 supported.
    """
    chunks = [{"text": "Kopya çeken öğrencinin sınav notu sıfır sayılır.", "source_name": "S"}]
    looped = "Kopya çeken öğrencinin sınav notu, " * 8
    result = check_grounding(looped, chunks)
    assert result["verdict"] == "ungrounded"
    assert "tekrar" in result["note"].lower()


def test_grounding_catches_character_level_collapse():
    """The other collapse shape: "e33333333333…".

    It has no judgeable sentence, so the lexical check reported "nothing to
    check" and the answer reached the user with a neutral badge.
    """
    chunks = [{"text": "Kopya çeken öğrenciye kınama cezası verilir.", "source_name": "S"}]
    result = check_grounding("e" + "3" * 200, chunks)
    assert result["verdict"] == "ungrounded"
    assert result["method"] == "degeneracy:karakter"


def test_grounding_catches_a_duplicated_block():
    """The third collapse shape: the same passage pasted under several headings.

    Observed answering "savunma hakkı **ve** süresi": the model wrote three
    numbered sections, each quoting the identical paragraph. Word-level
    repetition counting misses it (three copies is not a loop) and character
    diversity misreports it as gibberish, so it is detected as its own kind.
    """
    quote = ("> a) Hakkında disiplin soruşturması açılan öğrenciye isnat edilen suçun "
             "neden ibaret olduğu, savunmasını yapacağı tarihten en az yedi gün önce "
             "yazılı olarak bildirilir.")
    answer = f"### 1. Savunma hakkı\n\n{quote}\n\n### 2. Savunma süresi\n\n{quote}"
    chunks = [{"text": quote, "source_name": "S"}]

    result = check_grounding(answer, chunks)
    assert result["verdict"] == "ungrounded"
    assert result["method"] == "degeneracy:yineleme"
    assert "birden fazla kez" in result["note"]


def test_grounding_does_not_flag_a_normal_numbered_answer():
    """A list whose items differ is ordinary structure, not a collapse."""
    chunks = [{"text": "Kınama yazılı bildirilir. Uzaklaştırmada öğrenci derslere giremez.",
               "source_name": "S"}]
    answer = (
        "Cezalar şunlardır:\n\n"
        "1. Kınama verilir ve öğrenciye yazılı olarak bildirilir.\n\n"
        "2. Uzaklaştırma verilir ve öğrenci derslere giremez."
    )
    assert check_grounding(answer, chunks)["verdict"] != "ungrounded"


def test_grounding_does_not_flag_normal_repetition():
    chunks = [{"text": "Kopya çeken öğrenciye kınama cezası verilir. "
                       "Uzaklaştırma cezası da verilebilir.", "source_name": "S"}]
    answer = ("Kopya çeken öğrenciye kınama cezası verilir. "
              "Ayrıca uzaklaştırma cezası da verilebilir.")
    assert check_grounding(answer, chunks)["verdict"] != "ungrounded"

# --- The optional LLM verifier ---
def test_llm_verifier_normalizes_an_invalid_verdict():
    graded = verify_with_model(
        lambda system, user, max_tokens=None: '{"verdict": "belki", "note": "x"}',
        "q", "a", [{"source_name": "S", "text": "t"}],
    )
    assert graded["verdict"] == "unknown"


def test_llm_verifier_accepts_a_valid_verdict():
    graded = verify_with_model(
        lambda system, user, max_tokens=None: '{"verdict": "grounded", "note": "tamam"}',
        "q", "a", [{"source_name": "S", "text": "t"}],
    )
    assert graded["verdict"] == "grounded" and graded["note"] == "tamam"


def test_the_default_check_spends_no_model_call(fake_client):
    """Free and instant is the reason it can run on every single answer."""
    chunks = [{"text": "Kopya çeken öğrenciye kınama cezası verilir.", "source_name": "S"}]
    check_grounding("Kopya çeken öğrenciye kınama cezası verilir.", chunks)
    assert fake_client.calls == []


def test_grounding_catches_an_answer_that_only_circles():
    """The fourth collapse shape, and the one that used to pass with a green stamp.

    Observed in the app: five fluent sentences rearranging the same eight words.
    No paragraph repeats exactly, the top 5-gram appears exactly three times
    and every word comes from the retrieved passages — so the lexical check
    scored it 5/5 supported. Once punctuation stopped hiding them, the three
    copies of "bir dersin devamsızlık süresiyle belirlenir" are what this is,
    and naming the loop is more use to the reader than naming the circling.
    """
    answer = (
        "Devamsızlık, bir öğrencinin bir dersin devamsızlığına ilişkin, bir dersin "
        "devamsızlığına göre belirlenir.\n\nDevamsızlık Kuralları:\nDevamsızlık süresi:\n"
        "Bir öğrencinin bir dersin devamsızlığına ilişkin, devamsızlık süresi, bir dersin "
        "devamsızlık süresiyle belirlenir.\n\nDevamsızlık süresi:\nBir öğrencinin bir dersin "
        "devamsızlık süresi, devamsızlık süresi, bir dersin devamsızlık süresiyle belirlenir.\n\n"
        "Devamsızlık süresi:\nDevamsızlık süresi, bir dersin devamsızlık süresiyle belirlenir.\n"
        "Sonuç:\nDevamsızlık, bir öğrencinin bir dersin devamsızlığına ilişkin, bir dersin "
        "devamsızlık süresi ile belirlenir."
    )
    chunks = [{"source_name": "S", "text": "Devamsızlıktan kalan öğrenci o dersin "
                                           "sınavlarına alınmaz. Devamsızlık süresi hesaplanır."}]

    result = check_grounding(answer, chunks)

    assert result["verdict"] == "ungrounded"
    assert result["method"] == "degeneracy:tekrar"


def test_a_real_answer_of_the_same_length_is_not_flagged():
    """The guard against the guard: an answer that says several different things
    stays clean, however much vocabulary it shares with its sources."""
    answer = (
        "Sınav sırasında öğrenciler, sınav görevlisinin gösterdiği yere oturmak, "
        "kimlik belgesini masanın üzerinde bulundurmak ve yanlarında cep telefonu, "
        "akıllı saat veya hesap makinesi bulundurmamakla yükümlüdür. Kopya çeken ya da "
        "kopyaya teşebbüs eden öğrencinin sınavı geçersiz sayılır ve hakkında disiplin "
        "soruşturması açılır. Sınav bitiminde kâğıtlar görevliye teslim edilmeden salon "
        "terk edilemez."
    )
    chunks = [{"source_name": "S", "text": answer}]

    assert check_grounding(answer, chunks)["verdict"] == "grounded"


def test_grounding_catches_one_sentence_said_twice():
    """Short enough to slip past both the block and the diversity checks.

    Observed in the app, and it was stamped "grounded 1/1": "Bütünleme sınavına
    girebilirsiniz. Bu sınav, derslerin tamamlandığı, yarıyıl/yıl sonu
    sınavlarına girebilirsiniz. Bütünleme sınavına girebilirsiniz."
    """
    answer = ("Bütünleme sınavına girebilirsiniz. Bu sınav, derslerin tamamlandığı, "
              "yarıyıl/yıl sonu sınavlarına girebilirsiniz. Bütünleme sınavına girebilirsiniz.")
    chunks = [{"source_name": "S", "text": "Bütünleme sınavı, yarıyıl sonunda başarısız "
                                           "olunan dersler için yapılan sınavdır."}]

    assert check_grounding(answer, chunks)["verdict"] == "ungrounded"


def test_a_short_answer_that_says_different_things_is_not_flagged():
    answer = ("Mazeret sınavı, ara sınav yerine yapılan sınavdır. Haklı ve geçerli mazereti "
              "nedeniyle ara sınava giremeyen öğrenciler için açılır.")
    chunks = [{"source_name": "S", "text": answer}]

    assert check_grounding(answer, chunks)["verdict"] == "grounded"


def test_the_required_disclaimer_is_never_graded_however_it_is_formatted():
    """The prompt *requires* this sentence, so grading it as a claim punishes the
    model for obeying. It arrives wrapped in markdown, which is how the older
    prefixed marker missed it and pulled a correct answer down to 1/2.
    """
    chunks = [{"source_name": "S", "text": "Kopya çeken öğrenciye iki yarıyıl uzaklaştırma verilir."}]
    answer = (
        "Sınavda kopya çeken öğrenciye, yükseköğretim kurumundan iki yarıyıl için "
        "uzaklaştırma verilir.\n\n### **NOT:**\n\n* Bu bilgilendirme amaçlıdır, resmî bir "
        "görüş değildir.*"
    )

    result = check_grounding(answer, chunks)

    assert result["judged"] == 1, "only the real claim is judged"
    assert result["verdict"] == "grounded"


def test_a_one_sentence_answer_still_gets_a_verdict():
    """The best answers this assistant produces are the shortest ones, and they
    were the ones that came back "nothing to check" — no stamp at all."""
    chunks = [{"source_name": "S", "text": "Öğrenciye savunması için en az yedi gün "
                                           "süre verilir."}]

    result = check_grounding("**En az 7 gün süre verilir.**", chunks)

    assert result["judged"] == 1
    assert result["verdict"] == "grounded"


def test_a_one_sentence_answer_that_is_off_topic_is_flagged():
    chunks = [{"source_name": "S", "text": "Öğrenciye savunması için en az yedi gün "
                                           "süre verilir."}]

    result = check_grounding("Yemekhanede bugün pilav vardır.", chunks)

    assert result["verdict"] == "ungrounded"


def test_the_refusal_still_produces_no_verdict_rather_than_a_stamp():
    """It is boilerplate, not a claim; stamping it would say nothing true."""
    chunks = [{"source_name": "S", "text": "Bir metin."}]

    assert check_grounding(
        "Bu konuda elimdeki belgelerde yeterli bilgi bulunmuyor.", chunks
    )["verdict"] == "unknown"


def test_a_clause_said_three_times_behind_different_openers_is_a_loop():
    """Measured on a live answer that reached the user with a green badge.

    Nothing repeats *exactly*: the model bolded the clause and moved a comma, so
    the raw 5-grams all differ, and at 23 tokens the circling check does not
    apply. Normalising punctuation and emphasis first makes the three copies
    identical, which is what they are.
    """
    answer = ("Bu soru, **disiplin cezası verme yetkisi zamanaşımına uğrar.** "
              "Yani, **disiplin cezası verme yetkisi, zamanaşımına uğrar.** "
              "Bu durumda, **disiplin cezası verme yetkisi, zamanaşımına uğrar.**")

    found = degeneracy(answer)

    assert found and found[0] == "tekrar"


def test_a_list_answer_is_not_mistaken_for_a_loop():
    """Four clauses of one article share their phrasing; that is the regulation."""
    answer = ("Burs, aşağıdaki durumlarda kesilir: 1. Yabancı dil hazırlık sınıfı iki "
              "dönemde başarı ile tamamlayamama. 2. Yükseköğrenim Kurumundan "
              "uzaklaştırma cezası almış olmak. 3. Adli ceza almış olmak. 4. Normal "
              "öğrenim süresi içerisinde mezun olunmaması.")

    assert degeneracy(answer) is None
