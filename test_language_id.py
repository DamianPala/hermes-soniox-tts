"""Unit tests for the standalone language-detection module.

Pure stdlib, no Hermes stubs needed -- ``language_id`` has zero dependencies
of its own::

    python test_language_id.py
"""

import itertools
import unittest

import language_id as lid

# The script-certain languages the plugin adds for free to every candidate
# set (see __init__.py / streaming.py): near-unambiguous on script alone, so
# there is no cost to always offering them.
_SCRIPT_CERTAIN = frozenset({"ar", "ja", "ko", "zh", "ru", "uk"})

# The 10 languages that share the Latin alphabet, and therefore compete on
# markers/stopwords rather than script.
_LATIN_LANGUAGES = frozenset({"en", "de", "es", "fr", "it", "pt", "hu", "tr", "af", "pl"})


def _default_candidates(lang):
    """Mirror the plugin's default candidate set for one target language."""
    return frozenset({lang, "en"}) | _SCRIPT_CERTAIN


# -- corpus: >=10 realistic short assistant-reply sentences per language ----

CORPUS = {
    "en": [
        "I checked your calendar and there is nothing scheduled this afternoon.",
        "This should only take a few minutes, so please stay with me.",
        "Let me know when you are ready and I will start the process.",
        "I think this is the best option for what you need right now.",
        "Before we continue, could you confirm that the file was uploaded correctly.",
        "I have updated the document and sent it to your email address.",
        "This is just a quick reminder about the meeting we scheduled for tomorrow.",
        "While I was reviewing the code, I found a small mistake in the loop.",
        "Those numbers look correct, but I would double check them before sending.",
        "I am not sure about that, so let me look into it further.",
    ],
    "de": [
        "Ich habe deine Nachricht gesehen und werde mich sehr bald darum kümmern.",
        "Das sollte kein Problem sein, aber ich muss es zuerst noch einmal prüfen.",
        "Wenn du bereit bist, können wir sofort mit der Arbeit beginnen.",
        "Ich weiß nicht, ob das schon fertig ist, aber ich schaue gleich nach.",
        "Diese Datei wurde bereits gestern hochgeladen und sollte funktionieren.",
        "Ich kann das für dich machen, wenn du möchtest.",
        "Wir müssen die Einstellungen ändern, dann sollte es richtig funktionieren.",
        "Ich habe versucht, dir zu helfen, aber es hat leider nicht geklappt.",
        "Kannst du mir bitte sagen, welche Version du gerade benutzt?",
        "Es tut mir leid, das sollte nicht passieren, auch wenn es selten vorkommt.",
    ],
    "es": [
        "Creo que esto es muy interesante, pero necesito revisarlo con más calma.",
        "¿Puedes decirme cuándo estará listo el informe, por favor?",
        "Muchas gracias por tu ayuda, ha sido de mucho valor para mí.",
        "No sé si esto es correcto, pero lo revisaré cuando tenga tiempo.",
        "Este archivo fue subido ayer y también debería funcionar ahora.",
        "Aquí tienes la respuesta que buscabas, espero que te sirva de mucho.",
        "Siempre intento responder rápido, porque sé que tu tiempo es valioso.",
        "Desde ahora hasta el viernes, estaré disponible para ayudarte con esto.",
        "Poco a poco vamos a resolver esto, así que ten paciencia, por favor.",
        "Ese documento del cual hablas, creo que ya fue enviado a tu correo.",
    ],
    "fr": [
        "Merci beaucoup pour ton aide, cela m'a vraiment fait plaisir aujourd'hui.",
        "Je pense que c'est une bonne idée, mais il faut vérifier cela avec attention.",
        "Je vais toujours essayer de répondre le plus vite possible, donc patience.",
        "Dans ce cas, je pense qu'il vaut mieux attendre encore un peu.",
        "Voilà, j'ai terminé le rapport et je l'ai déjà envoyé par email.",
        "Quand tu seras prêt, dis-le-moi et je commencerai tout de suite.",
        "Je ne sais pas pourquoi cela ne fonctionne pas, mais je vais vérifier.",
        "Bonjour, j'espère que tout se passe bien pour toi aujourd'hui.",
        "Ainsi, nous pourrons avancer plus vite sans perdre de temps.",
        "Ceux qui ont déjà terminé peuvent maintenant passer à l'étape suivante.",
    ],
    "it": [
        "Grazie mille per il tuo aiuto, è stato davvero prezioso per noi.",
        "Non so ancora perché questo non funziona correttamente sul tuo computer.",
        "Adesso possiamo finalmente iniziare a lavorare su questo progetto insieme.",
        "Quindi, se tutti sono d'accordo, possiamo procedere subito con il piano.",
        "Ho già controllato tutte le informazioni e sembra tutto corretto ora.",
        "Invece di aspettare ancora, credo che dovremmo agire subito.",
        "Questa è la soluzione migliore, quindi ti consiglio di provarla subito.",
        "Mai avrei pensato che questo fosse così semplice da risolvere.",
        "Loro hanno già finito, quindi possiamo passare al prossimo passaggio.",
        "Non c'è niente di sbagliato, quello che hai fatto va benissimo.",
    ],
    "pt": [
        "Muito obrigado pela sua ajuda, isso foi realmente importante para nós.",
        "Ainda não sei onde encontrar esse arquivo, você pode me ajudar?",
        "Agora, então, podemos finalmente começar a trabalhar neste projeto.",
        "Portanto, assim que terminar, vou te avisar imediatamente.",
        "Essa é a melhor opção, então recomendo que você experimente agora.",
        "Aqui está a resposta que você procurava, espero que ajude.",
        "Pouco a pouco vamos resolver isso, então tenha paciência, por favor.",
        "Aquele documento que você mencionou já foi enviado para o seu email.",
        "Vocês podem revisar esses arquivos antes de enviarmos a versão final?",
        "Qual dessas opções você prefere, essa ou aquela mostrada acima?",
    ],
    "hu": [
        "Köszönöm szépen a segítséget, ez nagyon sokat jelentett nekem ma.",
        "Most már mindent értek, szóval köszönöm a türelmedet.",
        "Nem tudom, hogy ez miért nem működik most nálad.",
        "Amikor kész leszel, szólj nekem, és azonnal elkezdem a munkát.",
        "Igen, ez pontosan az, amit kerestél, remélem, hogy segít.",
        "Mindig igyekszem gyorsan válaszolni, mert tudom, hogy fontos neked.",
        "Ez a legjobb megoldás, amely most rendelkezésre áll neked.",
        "Soha nem gondoltam volna, hogy ez ilyen egyszerű lesz.",
        "Kérem, nézd át még egyszer, mert valami nem stimmel itt.",
        "Minden készen áll, szóval most már elkezdhetjük a projektet.",
    ],
    "tr": [
        "Çok teşekkür ederim yardımın için, bugün gerçekten işime yaradı.",
        "Şimdi burada değilim ama yarın kesinlikle yardımcı olabilirim.",
        "Bu iyi bir fikir ama önce biraz daha düşünmemiz lazım.",
        "Evet, haklısın, ancak bunu önce dikkatlice kontrol etmemiz gerekiyor.",
        "Hangi seçeneği tercih edersin, çünkü ikisi de iyi görünüyor.",
        "Lütfen bunu bugün bitir, çünkü yarın toplantımız var.",
        "Herkes her konuda hemfikir, o yüzden hemen başlayabiliriz.",
        "Dün bu dosyayı gönderdim, umarım bugün sana ulaşmıştır.",
        "Hayır, bu doğru değil, ama düzeltmesi çok kolay olacak.",
        "Biz bunu birlikte hallederiz, sen sadece bana güven.",
    ],
    "af": [
        "Dankie vir jou hulp, dit beteken regtig baie vir my vandag.",
        "Ek weet nie presies waar die lêer is nie, kan jy help?",
        "Ons gaan môre saam aan die projek werk, dit sal lekker wees.",
        "Ek dink dit is 'n goeie idee, maar ons moet dit eers nagaan.",
        "Almal wil weet wanneer die nuwe stelsel gereed sal wees.",
        "Ek het reeds gister aan hierdie probleem gewerk, dit is byna klaar.",
        "Hulle het niks gesê nie, so ek weet nie hoe hulle voel nie.",
        "Kom asseblief nader, ek wil met jou oor iets belangriks praat.",
        "Dit is 'n groot huis met 'n mooi tuin agter.",
        "Ek sien nooit kans om dit vandag klaar te maak nie.",
    ],
    "pl": [
        "Dziękuję bardzo za pomoc, to naprawdę wiele dla mnie znaczy.",
        "Nie wiem, czy to jest dobry pomysł, ale sprawdzę to jeszcze raz.",
        "Wszystko jest teraz gotowe, więc możemy zacząć od razu.",
        "Zawsze staram się odpowiadać szybko, bo wiem, że twój czas jest cenny.",
        "Proszę, sprawdź to jeszcze raz, bo coś tutaj nie wygląda dobrze.",
        "Nigdy bym nie pomyślał, że to będzie takie proste do zrobienia.",
        "Każdy ma prawo wiedzieć, dlaczego ta decyzja została podjęta.",
        "Można to zrobić inaczej, jednak wtedy zajmie to więcej czasu.",
        "Widzę, że wszystko przebiega zgodnie z planem, to bardzo dobrze.",
        "Gdzie dokładnie mam to wysłać, jak już to skończę?",
    ],
    "ru": [
        "Спасибо большое за помощь, это действительно много значит для меня сейчас.",
        "Я не знаю, почему это до сих пор не работает как надо.",
        "Всё будет хорошо, если мы будем действовать вместе прямо сейчас.",
        "Здесь ничего сложного нет, просто нужно немного подождать.",
        "Каждый раз, когда я это делаю, получается немного лучше.",
        "Однако сейчас я думаю, что можно попробовать другой способ.",
        "Никогда не думал, что это окажется настолько просто сделать.",
        "Только вчера я говорил об этом, но забыл записать детали.",
        "Может быть, стоит проверить это ещё раз, просто на всякий случай.",
        "Очень хорошо, что всё получилось, спасибо за твоё терпение.",
    ],
    "uk": [
        "Дякую тобі за допомогу, це справді дуже багато для мене значить.",
        "Я не знаю, чому це досі не працює як слід.",
        "Все буде добре, якщо ми будемо діяти разом просто зараз.",
        "Тут немає нічого складного, просто потрібно трохи почекати.",
        "Кожен раз, коли я це роблю, виходить трохи краще.",
        "Однак зараз я думаю, що можна спробувати інший спосіб.",
        "Ніколи не думав, що це виявиться настільки просто зробити.",
        "Тільки вчора я казав про це, але забув записати деталі.",
        "Може бути, варто перевірити це ще раз, про всяк випадок.",
        "Дуже добре, що все вийшло, дякую за твоє терпіння.",
    ],
    "ja": [
        "これは日本語のテストのための短い文章です。",
        "今日はとても良い天気ですね、散歩に行きましょう。",
        "明日までにこの資料を確認していただけますか。",
        "ありがとうございます、おかげで助かりました。",
        "少し時間をいただければ、すぐに対応いたします。",
        "この問題については、もう一度確認する必要があります。",
        "お忙しいところ恐縮ですが、ご確認をお願いいたします。",
        "新しいシステムは来週から利用可能になります。",
        "すみません、もう一度説明していただけますか。",
        "会議の時間が変更になりましたので、ご注意ください。",
    ],
    "ko": [
        "이것은 한국어 테스트를 위한 짧은 문장입니다.",
        "오늘 날씨가 정말 좋네요, 산책하러 갈까요.",
        "내일까지 이 자료를 확인해 주실 수 있나요.",
        "도와주셔서 정말 감사합니다.",
        "잠시만 기다려 주시면 바로 처리하겠습니다.",
        "이 문제에 대해 다시 한번 확인이 필요합니다.",
        "바쁘신데 죄송하지만 확인 부탁드립니다.",
        "새로운 시스템은 다음 주부터 사용할 수 있습니다.",
        "죄송하지만 다시 한번 설명해 주시겠어요.",
        "회의 시간이 변경되었으니 참고해 주세요.",
    ],
    "zh": [
        "这是一句用于测试中文识别的简短句子。",
        "今天天气很好，我们出去散步吧。",
        "请在明天之前确认一下这份文件。",
        "非常感谢你的帮助，我真的很感激。",
        "请稍等一下，我马上就来处理这个问题。",
        "这个问题需要我们再检查一遍。",
        "不好意思打扰你了，麻烦确认一下这个。",
        "新系统将从下周开始正式使用。",
        "抱歉，能再解释一遍吗。",
        "会议时间已经更改，请注意查看。",
    ],
    "ar": [
        "هذه جملة قصيرة لاختبار التعرف على اللغة العربية.",
        "الطقس جميل اليوم، هل تريد الذهاب في نزهة؟",
        "هل يمكنك تأكيد استلام هذا الملف قبل الغد؟",
        "شكرا جزيلا على مساعدتك، لقد كانت مفيدة جدا.",
        "أحتاج إلى بعض الوقت للتحقق من هذا الأمر.",
        "يجب أن نراجع هذه المشكلة مرة أخرى بعناية.",
        "أعتذر عن الإزعاج، هل يمكنك التأكيد من فضلك؟",
        "سيكون النظام الجديد متاحا اعتبارا من الأسبوع القادم.",
        "آسف، هل يمكنك توضيح ذلك مرة أخرى من فضلك؟",
        "تم تغيير موعد الاجتماع، يرجى الانتباه لذلك.",
    ],
}


class Corpus(unittest.TestCase):
    """Every corpus sentence detects correctly against the default candidates."""

    def test_every_language_has_at_least_ten_sentences(self):
        for lang, sentences in CORPUS.items():
            with self.subTest(lang=lang):
                self.assertGreaterEqual(len(sentences), 10)

    def test_corpus_covers_every_supported_language(self):
        self.assertEqual(set(CORPUS), lid.SUPPORTED_LANGUAGES)

    def test_every_sentence_detects_as_its_own_language(self):
        for lang, sentences in CORPUS.items():
            candidates = _default_candidates(lang)
            for sentence in sentences:
                with self.subTest(lang=lang, sentence=sentence):
                    self.assertEqual(lid.detect(sentence, candidates), lang)


class CrossLanguageMatrix(unittest.TestCase):
    """No corpus sentence of language X detects as another Latin language Y."""

    def test_no_sentence_is_misattributed_within_a_latin_pair(self):
        for x, y in itertools.permutations(_LATIN_LANGUAGES, 2):
            candidates = frozenset({x, y})
            for sentence in CORPUS[x]:
                with self.subTest(x=x, y=y, sentence=sentence):
                    self.assertNotEqual(lid.detect(sentence, candidates), y)


class HardNegatives(unittest.TestCase):
    def test_polish_without_diacritics_still_resolves(self):
        text = "czesc, jak sie masz, wszystko w porzadku?"
        self.assertEqual(lid.detect(text, {"pl", "en"}), "pl")

    def test_bare_ok_is_unresolved(self):
        self.assertIsNone(lid.detect("OK.", {"pl", "en"}))

    def test_bare_hmm_is_unresolved(self):
        self.assertIsNone(lid.detect("Hmm.", {"pl", "en"}))

    def test_digits_only_is_unresolved(self):
        self.assertIsNone(lid.detect("123", {"pl", "en"}))

    def test_bare_url_is_unresolved(self):
        self.assertIsNone(lid.detect("https://example.com/some/path?query=1", {"pl", "en"}))

    def test_code_snippet_is_unresolved(self):
        text = "```\ndef foo(x):\n    return x + 1\n```"
        self.assertIsNone(lid.detect(text, {"pl", "en"}))

    def test_mixed_sentence_with_polish_majority_resolves_polish(self):
        text = "I think że to jest bardzo dobre, dziękuję za pomoc"
        self.assertEqual(lid.detect(text, {"pl", "en"}), "pl")

    def test_one_borrowed_polish_word_does_not_tip_an_english_sentence(self):
        text = "I will check that later and let you know when it's done, bardzo"
        self.assertEqual(lid.detect(text, {"pl", "en"}), "en")


class ScriptTier(unittest.TestCase):
    def test_japanese_kana_wins_over_han_only_chinese_candidate(self):
        self.assertEqual(
            lid.detect("これは日本語です、漢字も少し使います。", {"ja", "zh", "en"}), "ja"
        )

    def test_chinese_without_kana_resolves_zh(self):
        self.assertEqual(
            lid.detect("这是一个测试句子，用来检验语言识别功能。", {"ja", "zh", "en"}), "zh"
        )

    def test_korean_hangul(self):
        self.assertEqual(lid.detect("이것은 테스트 문장입니다.", {"ko", "en"}), "ko")

    def test_arabic_script(self):
        self.assertEqual(lid.detect("هذا اختبار بسيط للغة العربية.", {"ar", "en"}), "ar")

    def test_russian_marker_wins_over_ukrainian(self):
        # ы/э/ъ/ё are exclusively Russian.
        self.assertEqual(lid.detect("Это был хороший день.", {"ru", "uk"}), "ru")

    def test_ukrainian_marker_wins_over_russian(self):
        # і/ї/є/ґ are exclusively Ukrainian.
        self.assertEqual(lid.detect("Це і справді цікаво.", {"ru", "uk"}), "uk")

    def test_cyrillic_with_neither_marker_falls_back_to_stopwords(self):
        text = "привет как дела сегодня хорошо у тебя"
        self.assertEqual(lid.detect(text, {"ru", "uk"}), "ru")

    def test_cyrillic_with_neither_marker_and_no_stopword_majority_is_none(self):
        # Neither Russian nor Ukrainian marker letters, and no stopword
        # majority for either -- unresolved, not a guess.
        self.assertIsNone(lid.detect("привет мир", {"ru", "uk"}))

    def test_script_tier_is_exempt_from_the_minimum_token_count(self):
        # A single Japanese word is enough -- unlike a single Latin word.
        self.assertEqual(lid.detect("こんにちは", {"ja", "en"}), "ja")

    def test_scripts_decide_even_when_not_in_the_default_extras(self):
        self.assertEqual(lid.detect("한국어 테스트입니다.", {"ko", "en"}), "ko")


class StructuralChecks(unittest.TestCase):
    def test_supported_languages_is_exactly_sixteen(self):
        self.assertEqual(
            lid.SUPPORTED_LANGUAGES,
            frozenset({
                "af", "ar", "de", "en", "es", "fr", "hu", "it", "ja", "ko",
                "pl", "pt", "ru", "tr", "uk", "zh",
            }),
        )
        self.assertEqual(len(lid.SUPPORTED_LANGUAGES), 16)

    def test_stopword_sets_are_pairwise_disjoint(self):
        for a, b in itertools.combinations(lid.STOPWORDS, 2):
            with self.subTest(a=a, b=b):
                self.assertEqual(lid.STOPWORDS[a] & lid.STOPWORDS[b], set())

    def test_every_latin_language_has_at_least_fifteen_stopwords(self):
        for lang in _LATIN_LANGUAGES:
            with self.subTest(lang=lang):
                self.assertGreaterEqual(len(lid.STOPWORDS[lang]), 15)

    def test_marker_decisiveness_is_computed_per_candidate_set(self):
        # ç is exclusive to Turkish when French is not competing...
        self.assertEqual(lid.detect("Bu çok güzel bir şey oldu.", {"tr", "en"}), "tr")
        # ...but shared with French once it is, so it decides nothing alone.
        result = lid.detect("çay", {"tr", "fr"})
        self.assertIsNone(result)

    def test_unknown_candidates_are_ignored(self):
        self.assertIsNone(lid.detect("hello there friend", {"xx", "yy"}))
        self.assertEqual(
            lid.detect("I will check that and let you know when it's ready.", {"en", "xx"}),
            "en",
        )

    def test_empty_text_is_none(self):
        self.assertIsNone(lid.detect("", {"en", "pl"}))
        self.assertIsNone(lid.detect("   ", {"en", "pl"}))

    def test_empty_candidates_is_none(self):
        self.assertIsNone(lid.detect("hello there, how are you today?", []))

    def test_determinism(self):
        text = "This is a test sentence with several words in it, should be fine."
        candidates = {"en", "pl", "de"}
        results = {lid.detect(text, candidates) for _ in range(5)}
        self.assertEqual(len(results), 1)


if __name__ == "__main__":
    unittest.main()
