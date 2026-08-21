"""Client-side language detection for text handed to the Soniox TTS API.

Soniox requires a 2-letter ``language`` per synthesis request and does none of
this itself: it steers pronunciation for the whole call, and there is no
provider-side detection to lean on. This module picks a language out of a
caller-supplied candidate set so that a reply written in a different language
than the configured default is not spoken with the wrong accent.

Detection runs in tiers, cheapest and most reliable first, and only ever
returns a language that is both supported and in the candidate set::

    1. noise stripping   -- URLs, emails, code spans, digits, bare punctuation
    2. script tier        -- CJK/Hangul/Arabic scripts decide on sight
    3. Cyrillic tier      -- Ukrainian vs Russian marker letters
    4. Latin marker tier  -- diacritics decisive within the candidate set
    5. stopword tier      -- high-frequency function words, majority vote
    6. minimum signal     -- too little text to guess from is left unresolved

Zero imports beyond the standard library and zero imports of Hermes or of the
other plugin modules, so this stays importable and testable completely on its
own.
"""

from __future__ import annotations

from collections.abc import Iterable

# The 16 Soniox-supported languages chosen as Hermes-UX languages. Traditional
# Chinese folds into `zh`; Irish `ga` is deliberately absent -- Soniox cannot
# speak it.
SUPPORTED_LANGUAGES: frozenset[str] = frozenset({
    "af", "ar", "de", "en", "es", "fr", "hu", "it", "ja", "ko",
    "pl", "pt", "ru", "tr", "uk", "zh",
})

# A resolved text needs at least this many word tokens: short texts like
# "OK." or "Hmm" must never be guessed from a single ambiguous token. Script
# tier decisions are exempt -- a handful of CJK/Arabic characters is already
# unambiguous evidence, unlike a handful of Latin letters.
_MIN_TOKENS = 3

# -- tier 1: noise stripping -------------------------------------------------

_URL_PREFIXES = ("http://", "https://", "www.")
_APOSTROPHES = "'’ʼ"  # ' , RIGHT SINGLE QUOTATION MARK, MODIFIER LETTER APOSTROPHE


def _is_url_or_email_char_run(word: str) -> bool:
    return word.startswith(_URL_PREFIXES) or ("@" in word and "." in word)


def _strip_code_spans(text: str) -> str:
    """Drop fenced ```...``` blocks and inline `...` spans."""
    out = []
    i = 0
    length = len(text)
    while i < length:
        if text[i] == "`":
            fence = text[i:i + 3] == "```"
            marker = "```" if fence else "`"
            end = text.find(marker, i + len(marker))
            if end == -1:
                out.append(" ")
                i = length
            else:
                out.append(" ")
                i = end + len(marker)
            continue
        out.append(text[i])
        i += 1
    return "".join(out)


def _strip_noise(text: str) -> str:
    """Reduce *text* to letters and in-word apostrophes, everything else blanked.

    URLs, e-mails and code spans are dropped whole (splitting them would leak
    their inner letters into the vote). Digits and standalone punctuation are
    blanked character by character. An apostrophe survives only when it sits
    directly between two letters (``don't``), never at a word edge.
    """
    text = _strip_code_spans(text)
    words = text.split()
    kept_words = [w for w in words if not _is_url_or_email_char_run(w)]
    text = " ".join(kept_words)

    chars = list(text)
    out = []
    for i, ch in enumerate(chars):
        if ch.isalpha():
            out.append(ch)
        elif ch in _APOSTROPHES:
            prev_alpha = i > 0 and chars[i - 1].isalpha()
            next_alpha = i + 1 < len(chars) and chars[i + 1].isalpha()
            out.append(ch if prev_alpha and next_alpha else " ")
        else:
            out.append(" ")
    return " ".join("".join(out).split())


# -- tier 2: script -----------------------------------------------------------

_HIRAGANA = (0x3040, 0x309F)
_KATAKANA = (0x30A0, 0x30FF)
_HAN = (0x4E00, 0x9FFF)
_HANGUL_SYLLABLES = (0xAC00, 0xD7A3)
_HANGUL_JAMO = (0x1100, 0x11FF)
_ARABIC = (0x0600, 0x06FF)
_CYRILLIC = (0x0400, 0x04FF)


def _script_counts(text: str) -> dict[str, int]:
    """Letter counts per script, over an already noise-stripped string."""
    counts = {"kana": 0, "han": 0, "hangul": 0, "arabic": 0, "cyrillic": 0}
    for ch in text:
        cp = ord(ch)
        if _HIRAGANA[0] <= cp <= _HIRAGANA[1] or _KATAKANA[0] <= cp <= _KATAKANA[1]:
            counts["kana"] += 1
        elif _HAN[0] <= cp <= _HAN[1]:
            counts["han"] += 1
        elif _HANGUL_SYLLABLES[0] <= cp <= _HANGUL_SYLLABLES[1] or (
            _HANGUL_JAMO[0] <= cp <= _HANGUL_JAMO[1]
        ):
            counts["hangul"] += 1
        elif _ARABIC[0] <= cp <= _ARABIC[1]:
            counts["arabic"] += 1
        elif _CYRILLIC[0] <= cp <= _CYRILLIC[1]:
            counts["cyrillic"] += 1
    return counts


def _script_tier(stripped: str, candidates: frozenset[str]) -> str | None:
    """Near-certain script-based decisions; Cyrillic is handed to tier 3."""
    counts = _script_counts(stripped)
    votes: dict[str, int] = {}
    if "ja" in candidates and counts["kana"] > 0:
        votes["ja"] = counts["kana"] + counts["han"]
    if "ko" in candidates and counts["hangul"] > 0:
        votes["ko"] = counts["hangul"]
    # Han without kana reads as Chinese; Han with kana is Japanese kanji, and
    # the "ja" vote above already claims it.
    if "zh" in candidates and counts["han"] > 0 and counts["kana"] == 0:
        votes["zh"] = counts["han"]
    if "ar" in candidates and counts["arabic"] > 0:
        votes["ar"] = counts["arabic"]
    if not votes:
        return None
    if len(votes) == 1:
        return next(iter(votes))
    ranked = sorted(votes.items(), key=lambda kv: kv[1], reverse=True)
    if ranked[0][1] > ranked[1][1]:
        return ranked[0][0]
    return None  # dominant script tied -- unresolved at this tier


# -- tier 3: Cyrillic discrimination ------------------------------------------

_UK_MARKERS = frozenset("іїєґ")  # і ї є ґ
_RU_MARKERS = frozenset("ыъёэ")  # ы ъ ё э

def _cyrillic_tier(stripped: str, candidates: frozenset[str]) -> tuple[bool, str | None]:
    """(engaged, language): engaged means detect() must not fall through.

    Once Cyrillic text meets a ru/uk candidate this tier owns the decision --
    the Latin tiers below cannot resolve Cyrillic text anyway, so an
    unresolved vote here is final, not a reason to keep looking.
    """
    counts = _script_counts(stripped)
    if counts["cyrillic"] == 0:
        return False, None
    if "uk" not in candidates and "ru" not in candidates:
        return False, None
    lowered = stripped.lower()
    uk_hit = "uk" in candidates and any(ch in lowered for ch in _UK_MARKERS)
    ru_hit = "ru" in candidates and any(ch in lowered for ch in _RU_MARKERS)
    if uk_hit and not ru_hit:
        return True, "uk"
    if ru_hit and not uk_hit:
        return True, "ru"
    restricted = frozenset(lang for lang in ("ru", "uk") if lang in candidates)
    return True, _stopword_tier(stripped.split(), restricted)


# -- tier 4: Latin diacritic markers ------------------------------------------
#
# Many characters are shared across languages (ç in fr/pt/tr, ö/ü in
# de/hu/tr/af, é widely). A character only counts when, within the *active*
# candidate set, it belongs to exactly one candidate's marker set -- computed
# fresh on every call rather than hard-coded as "unique".

MARKERS: dict[str, frozenset[str]] = {
    "pl": frozenset("ąćęłńóśźż"),
    "de": frozenset("äöüß"),
    # ñ¡¿ alone left es defenseless: without its own accented vowels, á/é/í/ó/ú
    # in ordinary Spanish text (qué, más, también) got claimed as decisive by
    # richer marker sets (af, fr, pt, it, hu, even pl's ó) that happen to list
    # the same vowel. Claiming them here makes those vowels shared -- neither
    # side decisive from a vowel alone -- and pushes the decision down to the
    # stopword tier, which is where it belongs for closely related Romance
    # spelling.
    "es": frozenset("ñáéíóú¡¿"),
    "fr": frozenset("àâçéèêëîïôùûüÿœ"),
    "pt": frozenset("ãáâàçéêíóôõúü"),
    "it": frozenset("àèéìíîòóùú"),
    "hu": frozenset("áéíóöőúüű"),
    "tr": frozenset("çğıöşü"),
    "af": frozenset("êëéèôöûüáí"),
}


def _marker_tier(stripped: str, candidates: frozenset[str]) -> str | None:
    active = {lang: chars for lang, chars in MARKERS.items() if lang in candidates}
    if not active:
        return None
    counts = dict.fromkeys(active, 0)
    for ch in stripped:
        low = ch.lower()
        owners = [lang for lang, chars in active.items() if low in chars]
        if len(owners) == 1:
            counts[owners[0]] += 1
    hits = [lang for lang, count in counts.items() if count > 0]
    return hits[0] if len(hits) == 1 else None


# -- tier 5: stopwords ---------------------------------------------------------
#
# High-frequency function words, pairwise disjoint across every language by
# construction: a word shared by two languages is omitted from both rather
# than assigned to either. Latin lists keep at least 15 words after that
# curation; ru/uk are here too, for the Cyrillic tier's fallback vote.

STOPWORDS: dict[str, frozenset[str]] = {
    "en": frozenset({
        "the", "and", "that", "with", "this", "from", "your", "what", "when",
        "where", "which", "will", "would", "could", "should", "about",
        "their", "them", "been", "into", "than", "then", "very", "just",
        "also", "because", "while", "before", "after", "other", "these",
        "those", "only", "being", "does", "doing",
    }),
    "de": frozenset({
        "und", "oder", "aber", "nicht", "doch", "auch", "schon", "noch",
        "sehr", "dann", "wenn", "weil", "dass", "sich", "sein", "ihre",
        "ihrer", "diese", "dieser", "welche", "welcher", "wurde", "werden",
        "worden", "haben", "hatte", "hätte", "können", "müssen", "sollen",
        "wollen", "machen", "gehen", "kommen", "sagen", "wissen",
    }),
    "es": frozenset({
        "pero", "porque", "cuando", "donde", "quien", "quienes", "cual",
        "cuales", "estos", "ese", "esa", "esos", "esas", "aquel",
        "aquella", "entre", "hasta", "desde", "sobre", "muy", "también",
        "siempre", "ahora", "aquí", "allí", "gracias", "mucho", "poco",
    }),
    "fr": frozenset({
        "mais", "avec", "sans", "dans", "pour", "chez", "quand", "comment",
        "pourquoi", "lequel", "laquelle", "lesquels", "celui", "celle",
        "ceux", "celles", "toujours", "jamais", "encore", "déjà",
        "maintenant", "merci", "bonjour", "beaucoup", "tout", "tous",
        "toute", "toutes", "alors", "ainsi", "donc", "plutôt", "voilà",
    }),
    "it": frozenset({
        "perché", "dove", "quale", "quali", "questo", "questa", "questi",
        "queste", "quello", "quella", "quelli", "quelle", "mai", "ancora",
        "già", "adesso", "grazie", "niente", "tutti", "tutte", "allora",
        "quindi", "invece", "sopra", "sotto", "loro", "lui", "lei", "noi",
        "voi",
    }),
    "pt": frozenset({
        "porém", "onde", "qual", "quais", "estes", "esse", "essa",
        "esses", "essas", "aquele", "aquela", "ainda", "agora", "aqui",
        "obrigado", "obrigada", "muito", "pouco", "então", "assim",
        "portanto", "você", "vocês", "nós",
    }),
    "hu": frozenset({
        "hogy", "mert", "amikor", "ahol", "amely", "amelyek", "akkor",
        "most", "itt", "ott", "köszönöm", "kérem", "nagyon", "mindig",
        "soha", "már", "igen", "nem", "rossz", "minden", "semmi", "nekem",
        "neked", "neki", "nekünk", "ők", "én", "te", "mi",
    }),
    "tr": frozenset({
        "ama", "fakat", "ancak", "çünkü", "nerede", "hangi", "hep",
        "hiçbir", "zaten", "şimdi", "burada", "orada", "teşekkür",
        "lütfen", "çok", "herkes", "ben", "sen", "biz", "onlar", "evet",
        "hayır", "iyi", "kötü", "her", "şey", "bugün", "yarın", "dün",
    }),
    "af": frozenset({
        "hulle", "waar", "wanneer", "hoe", "wil", "asseblief", "dankie",
        "goeie", "sleg", "mooi", "groot", "klein", "huis", "saam",
        "altyd", "nooit", "iets", "niks", "almal", "gaan", "kom", "doen",
        "weet", "dink", "praat", "sien", "môre", "gister", "vandag",
        "reeds",
    }),
    "pl": frozenset({
        "się", "jest", "że", "tego", "ale", "bardzo", "zawsze", "nigdy",
        "teraz", "tutaj", "dziękuję", "proszę", "dobrze", "źle",
        "wszystko", "coś", "nic", "każdy", "dlaczego", "kiedy", "gdzie",
        "czy", "dla", "przez", "oraz", "jednak", "albo", "można", "jak",
        "wiem", "widzę", "mówię",
    }),
    "ru": frozenset({
        "но", "что", "это", "как", "где", "когда", "почему", "всегда",
        "никогда", "сейчас", "здесь", "спасибо", "пожалуйста", "хорошо",
        "плохо", "всё", "ничего", "каждый", "или", "однако",
        "может", "нужно", "можно", "вижу", "говорю",
        "очень", "только", "если", "потому",
    }),
    "uk": frozenset({
        "але", "що", "це", "як", "де", "коли", "чому", "завжди",
        "ніколи", "зараз", "тут", "дякую", "будь", "ласка", "добре",
        "погано", "все", "нічого", "кожен", "або", "однак",
        "може", "потрібно", "бачу", "кажу", "дуже",
        "тільки", "якщо", "тому",
    }),
}


def _stopword_tier(tokens: list[str], candidates: frozenset[str]) -> str | None:
    """Majority vote by stopword hits: >=2 hits, strictly ahead of the rest."""
    active = {lang: words for lang, words in STOPWORDS.items() if lang in candidates}
    if not active:
        return None
    counts = dict.fromkeys(active, 0)
    for token in tokens:
        folded = token.casefold()
        for lang, words in active.items():
            if folded in words:
                counts[lang] += 1
    ranked = sorted(counts.items(), key=lambda kv: kv[1], reverse=True)
    top_lang, top_count = ranked[0]
    if top_count < 2:
        return None
    if len(ranked) > 1 and ranked[1][1] == top_count:
        return None
    return top_lang


# -- public API ----------------------------------------------------------------


def detect(text: str, candidates: Iterable[str]) -> str | None:
    """Return a language code from *candidates* for *text*, or None.

    Unknown candidate codes are ignored; an empty effective candidate set (or
    blank text) returns None outright. Deterministic: the same text and the
    same candidates always resolve the same way.
    """
    active = frozenset(c for c in candidates if c in SUPPORTED_LANGUAGES)
    if not active or not (text or "").strip():
        return None

    stripped = _strip_noise(text)

    script = _script_tier(stripped, active)
    if script is not None:
        return script

    engaged, cyrillic = _cyrillic_tier(stripped, active)
    if engaged:
        return cyrillic

    tokens = stripped.split()
    if len(tokens) < _MIN_TOKENS:
        return None

    marker = _marker_tier(stripped, active)
    if marker is not None:
        return marker

    return _stopword_tier(tokens, active)
