"""Input validation, text normalisation (Sec. 6.1) and stylistic indicators."""
from __future__ import annotations

import re
import unicodedata

from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

STOPWORDS = frozenset(ENGLISH_STOP_WORDS)

MIN_WORDS = 3
MAX_CHARS = 20_000

_URL_RE = re.compile(r"https?://\S+|www\.\S+", re.I)
_NON_ALNUM_RE = re.compile(r"[^a-z0-9\s]")


class InputValidationError(ValueError):
    """Raised when the submitted text cannot be processed."""


# --------------------------------------------------------------------------- validation
def validate_input(text: str | None) -> str:
    """Validate and lightly clean the user's input. Returns the cleaned text."""
    if text is None:
        raise InputValidationError("Please enter a headline, statement or article passage.")
    text = unicodedata.normalize("NFKC", text)
    text = "".join(ch for ch in text if ch.isprintable() or ch in "\n\t")
    cleaned = text.strip()
    if not cleaned:
        raise InputValidationError("Please enter a headline, statement or article passage.")
    if len(cleaned) > MAX_CHARS:
        raise InputValidationError(
            f"The text is too long ({len(cleaned):,} characters). Please keep it under {MAX_CHARS:,}."
        )
    if _URL_RE.fullmatch(cleaned):
        raise InputValidationError(
            "This looks like a link. Please paste the headline or article text itself."
        )
    if len(cleaned.split()) < MIN_WORDS:
        raise InputValidationError(f"Please enter at least {MIN_WORDS} words.")

    letters = [c for c in cleaned if c.isalpha()]
    if not letters:
        raise InputValidationError("The text contains no letters to analyse.")
    ascii_ratio = sum(c.isascii() for c in letters) / len(letters)
    if ascii_ratio < 0.85:
        raise InputValidationError(
            "Only English-language text is supported (non-English scripts were detected)."
        )
    words = re.findall(r"[A-Za-z']+", cleaned)
    if len(words) >= 10:
        function_word_ratio = sum(w.lower() in STOPWORDS for w in words) / len(words)
        if function_word_ratio < 0.12:
            raise InputValidationError(
                "This does not look like English prose. Only English text is supported."
            )
    return cleaned


# --------------------------------------------------------------------------- normalisation
def normalize_text(text: str) -> str:
    """Lower-case, strip URLs / special symbols / punctuation, remove stop-words."""
    text = _URL_RE.sub(" ", text.lower())
    text = _NON_ALNUM_RE.sub(" ", text)
    tokens = [w for w in text.split() if w not in STOPWORDS and (len(w) > 1 or w.isdigit())]
    return " ".join(tokens)


def stem(token: str) -> str:
    """Very small suffix-stripping stemmer (good enough for overlap matching).

    rises / rise / rising / raised / raise all map to a shared stem so that claim and
    snippet words can be compared.
    """
    t = token.lower()
    if t.isdigit() or len(t) <= 3:
        return t
    # 1) plurals / 3rd-person -s
    if t.endswith("ies") and len(t) > 4:
        t = t[:-3] + "y"
    elif t.endswith(("sses", "xes", "zes", "ches", "shes")):
        t = t[:-2]
    elif t.endswith("s") and not t.endswith(("ss", "us", "is")) and len(t) > 3:
        t = t[:-1]
    # 2) verb endings
    if t.endswith("ing") and len(t) > 5:
        t = t[:-3]
    elif t.endswith("ed") and len(t) > 4:
        t = t[:-2]
    if len(t) > 3 and t.endswith("e"):
        t = t[:-1]
    if len(t) > 3 and t[-1] == t[-2] and t[-1] not in "aeiouls":   # stopped -> stop
        t = t[:-1]
    return t


def keywords(text: str) -> list[str]:
    """Stemmed content words of *text* (used for claim/snippet overlap)."""
    text = _URL_RE.sub(" ", text.lower())
    text = re.sub(r"(?<=\d),(?=\d)", "", text)        # 1,000 -> 1000
    text = re.sub(r"[^a-z0-9.\s]", " ", text)
    out = []
    for raw in text.split():
        raw = raw.strip(".")
        if not raw or raw in STOPWORDS:
            continue
        if len(raw) == 1 and not raw.isdigit():
            continue
        out.append(stem(raw))
    return out


QUESTION_STARTS = {"is", "are", "am", "was", "were", "do", "does", "did", "can", "could", "will", "would",
                   "has", "have", "had", "who", "what", "when", "where", "why", "how"}


def style_is_assessable(text: str, min_words: int) -> bool:
    """False for short fragments and question-shaped input, where the style score is just noise."""
    words = re.findall(r"[A-Za-z0-9']+", text.lower())
    if len(words) < min_words:
        return False
    return words[0] not in QUESTION_STARTS and not text.rstrip().endswith("?")


# --------------------------------------------------------------------------- style indicators
CLICKBAIT_PHRASES = (
    "you won't believe", "shocking", "exposed", "they don't want you to know",
    "share before", "share this", "wake up", "secret", "miracle", "hoax", "breaking",
    "doctors hate", "what happens next", "mainstream media", "cover-up", "cover up",
    "bombshell", "leaked", "banned", "sheeple", "must see", "unbelievable", "urgent",
    "big pharma", "the truth", "deleted",
)


def _syllables(word: str) -> int:
    word = re.sub(r"[^a-z]", "", word.lower())
    if not word:
        return 0
    n = len(re.findall(r"[aeiouy]+", word))
    if word.endswith("e") and n > 1 and not word.endswith("le"):
        n -= 1
    return max(1, n)


def style_indicators(text: str) -> dict:
    """Human-readable stylistic signals (sensationalism, readability) from the RAW text."""
    words = re.findall(r"[A-Za-z']+", text)
    n_words = max(1, len(words))
    sentences = [s for s in re.split(r"(?<=[.!?])\s+", text.strip()) if s]
    n_sent = max(1, len(sentences))
    caps = [w for w in words if len(w) >= 3 and w.isupper()]
    lower = text.lower()
    hits = sorted({p for p in CLICKBAIT_PHRASES if p in lower})
    syll = sum(_syllables(w) for w in words)
    flesch = 206.835 - 1.015 * (n_words / n_sent) - 84.6 * (syll / n_words)
    return {
        "word_count": len(words),
        "sentence_count": n_sent,
        "exclamation_marks": text.count("!"),
        "all_caps_ratio": round(len(caps) / n_words, 3),
        "clickbait_phrases": hits,
        "avg_sentence_length": round(n_words / n_sent, 1),
        "flesch_reading_ease": round(max(-50.0, min(120.0, flesch)), 1),
    }
