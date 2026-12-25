"""Assertion isolation (Sec. 6.2): pull the core subject-predicate factual claims out of a text.

Implemented with lightweight, dependency-free heuristics (sentence splitting, verb detection,
named-entity / number cues, opinion filtering) so the project installs without downloading
large language models. Each candidate sentence receives a "check-worthiness" score and the
top-N sentences become claims.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

from .preprocessing import STOPWORDS

# ------------------------------------------------------------------ lexicons
AUXILIARIES = {
    "is", "are", "was", "were", "has", "have", "had", "will", "would", "can", "does", "did",
    "been", "being", "become", "became",
}
FACT_VERBS = {
    "said", "says", "announced", "announce", "announces", "confirmed", "confirms", "reported",
    "reports", "found", "finds", "showed", "shows", "revealed", "reveals", "died", "dies", "killed",
    "won", "wins", "lost", "loses", "launched", "launches", "signed", "signs", "approved", "approves",
    "rose", "fell", "increased", "decreased", "raised", "cut", "banned", "arrested", "elected",
    "resigned", "appointed", "discovered", "invented", "built", "caused", "causes", "cure", "cures",
    "cured", "cause", "contain", "contains", "hide", "hid", "staged", "faked", "hid", "hides", "hiding", "planned", "plans",
    "located", "began", "begins", "ended", "ends", "opened", "opens", "published", "estimated",
    "declared", "ordered", "voted", "passed", "sold", "bought", "acquired", "spreads", "spread",
    "orbits", "boils", "flows", "stretches", "reduces", "prevents", "treats", "kills", "controls",
}
OPINION_CUES = re.compile(
    r"\b(i think|i believe|i feel|in my opinion|in my view|we believe|should|must|ought to|"
    r"might|maybe|perhaps|probably|hopefully|worst|best ever|so sad|i hope)\b", re.I)
IMPERATIVE_STARTS = {
    "share", "click", "watch", "read", "subscribe", "follow", "like", "don't", "dont", "wake",
    "look", "see", "please", "join", "sign", "tell", "stop", "buy", "download", "retweet",
    "forward", "send", "learn", "discover", "check", "get", "make", "try",
}
NON_CLAIM_STARTS = {"what", "how", "why", "wow", "oh", "who", "where", "when", "which"}
FIRST_PERSON = re.compile(r"\b(i|me|my|mine|we|our|us)\b", re.I)
ATTRIBUTION_WORDS = {"said", "says", "according", "reported", "reports", "claimed", "claims",
                     "stated", "states", "told", "announced", "confirmed", "reportedly"}
_TAG_PREFIX = re.compile(r"^\s*(?:[A-Z][A-Z0-9'’ \-]{2,}[!:\-–—.]+\s*)+")  # "BREAKING!!! ", "SHOCKING: "
_SENT_SPLIT = re.compile(r"(?<=[.!?])[\"'”’)]*\s+(?=[\"'“‘(]?[A-Z0-9])|\n+")


@dataclass
class Claim:
    text: str            # the isolated assertion
    query: str           # keyword search query derived from it
    score: float         # check-worthiness score
    position: int = 0    # sentence index in the original text


# ------------------------------------------------------------------ helpers
def split_sentences(text: str) -> list[str]:
    parts = [p.strip() for p in _SENT_SPLIT.split(text) if p and p.strip()]
    return parts


def clean_sentence(sentence: str) -> str:
    """Remove clickbait tags such as 'BREAKING!!!' and collapse repeated punctuation."""
    s = _TAG_PREFIX.sub("", sentence).strip() or sentence.strip()
    s = re.sub(r"!{2,}", "!", s)
    s = re.sub(r"\?{2,}", "?", s)
    s = re.sub(r"\s+", " ", s)
    s = s.strip(" -–—")
    return s


def _tokens(sentence: str) -> list[str]:
    return re.findall(r"[A-Za-z0-9][A-Za-z0-9'’\-\.,%]*", sentence)


def _has_predicate(tokens: list[str]) -> bool:
    for i, t in enumerate(tokens):
        low = t.lower().strip(".,")
        if low in AUXILIARIES or low in FACT_VERBS:
            return True
        # past-tense verbs (-ed) that are not the first word
        if i > 0 and len(low) > 4 and low.endswith("ed"):
            return True
    return False


def score_sentence(sentence: str) -> float:
    """Heuristic check-worthiness of a sentence (higher = more like a verifiable claim)."""
    if sentence.rstrip().endswith("?"):
        return -5.0
    tokens = _tokens(sentence)
    if len(tokens) < 4:
        return -5.0
    first = tokens[0].lower().strip(".,")
    if first in IMPERATIVE_STARTS:
        return -3.0
    score = 0.0
    if _has_predicate(tokens):
        score += 1.5
    else:
        return -2.0
    if any(t.lower().strip(".,") in FACT_VERBS for t in tokens):
        score += 0.8
    # named entities: capitalised tokens that are not the first word
    caps = [t for i, t in enumerate(tokens) if i > 0 and t[0].isupper() and t.lower() not in STOPWORDS]
    score += min(len(caps), 3) * 0.6
    if any(re.search(r"\d", t) for t in tokens):
        score += 0.7
    if OPINION_CUES.search(sentence):
        score -= 1.6
    if FIRST_PERSON.search(sentence):
        score -= 1.0
    if len(tokens) > 60:
        score -= 0.5
    return score


def build_query(claim_text: str, max_terms: int = 12) -> str:
    """Turn a claim into a compact keyword query (entities and numbers first, filler removed)."""
    toks = _tokens(claim_text)
    kept: list[str] = []
    for i, t in enumerate(toks):
        clean = t.strip(".,'’-")
        low = clean.lower()
        if not clean or low in ATTRIBUTION_WORDS:
            continue
        if low in STOPWORDS and not (clean[0].isupper() and i > 0):
            continue
        kept.append(clean)
    # de-duplicate, keep order
    seen, ordered = set(), []
    for w in kept:
        if w.lower() not in seen:
            seen.add(w.lower())
            ordered.append(w)
    if len(ordered) > max_terms:
        priority = [w for w in ordered if w[0].isupper() or re.search(r"\d", w)]
        rest = [w for w in ordered if w not in priority]
        chosen = set((priority + rest)[:max_terms])
        ordered = [w for w in ordered if w in chosen]
    return " ".join(ordered)


# ------------------------------------------------------------------ public API
def extract_claims(text: str, max_claims: int = 3, min_score: float = 1.5) -> list[Claim]:
    """Return up to *max_claims* core factual assertions, in their original order."""
    sentences = split_sentences(text)
    candidates: list[Claim] = []
    for idx, raw in enumerate(sentences):
        sent = clean_sentence(raw)
        sc = score_sentence(sent)
        if sc >= min_score:
            candidates.append(Claim(text=sent, query=build_query(sent), score=sc, position=idx))

    if not candidates:
        # Headline fallback: a short, non-question, non-opinion text is treated as a single claim.
        head = clean_sentence(sentences[0]) if sentences else ""
        n_words = len(head.split())
        head_toks = _tokens(head)
        first = head_toks[0].lower() if head_toks else ""
        has_fact_cue = (
            any(t.lower().strip(".,") in FACT_VERBS | AUXILIARIES for t in head_toks)
            or any(re.search(r"\d", t) for t in head_toks)
            or any(i > 0 and t[0].isupper() for i, t in enumerate(head_toks))
        )
        if (3 <= n_words <= 30 and not head.endswith("?") and not OPINION_CUES.search(head)
                and not FIRST_PERSON.search(head) and len(sentences) <= 2
                and first not in NON_CLAIM_STARTS | IMPERATIVE_STARTS and has_fact_cue):
            candidates.append(Claim(text=head, query=build_query(head), score=0.5, position=0))

    candidates.sort(key=lambda c: -c.score)
    top = candidates[:max_claims]
    top.sort(key=lambda c: c.position)
    return [c for c in top if c.query]
