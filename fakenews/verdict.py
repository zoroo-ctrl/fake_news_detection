"""Evidence-assisted verdict engine (Sec. 6.3).

Step 1 - Contextual cross-matching: every retrieved snippet is compared with the claim
         (TF-IDF cosine similarity + key-term coverage) and classified as
         Supports / Contradicts / Related / Not relevant.
Step 2 - Final status generation for each claim:
         * evidence clearly supports the claim                           -> Verified Real
           (Strict mode also needs a confident "Real" style score)
         * evidence contradicts the claim                                -> Verified Fake
         * evidence missing, weak or conflicting                         -> Uncertain
Step 3 - Aggregation of all claims into one overall verdict.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from .claims import Claim, split_sentences
from .classifier import MLResult
from .config import (STANCE_CONTRADICTS, STANCE_IRRELEVANT, STANCE_RELATED, STANCE_SUPPORTS, VERDICT_FAKE,
                     VERDICT_REAL, VERDICT_SUPPORTED_LOW, VERDICT_SUPPORTED_MODERATE, VERDICT_UNCERTAIN, Settings)
from .preprocessing import keywords, stem
from .retrieval import Evidence

# ------------------------------------------------------------------ lexicons
NEG_CUES = {"not", "no", "never", "none", "cannot", "neither", "nor", "hardly", "denied", "denies",
            "deny", "refuted", "refutes", "disputed", "without"}
# Strong cues are reliable even on ordinary web pages (when they sit next to the claim's key terms);
# weak cues ("false", "fake", "myth" ...) are ambiguous and only trusted from fact-checking sites.
DEBUNK_STRONG_RE = re.compile(
    r"\b(debunk\w*|hoax(?:es)?|no evidence|not true|baseless|fabricated|conspiracy theor\w*|unfounded|"
    r"untrue|misleading|pants on fire|no basis|misattributed|discredited|no scientific evidence)\b", re.I)
DEBUNK_WEAK_RE = re.compile(
    r"\b(false|fake|myth|incorrect|satire|satirical|manipulated|misinformation|disinformation)\b", re.I)
DEBUNK_PROXIMITY = 10   # words between a strong cue and the nearest claim key term

_ANTONYM_GROUPS_RAW = [
    ({"rise", "rises", "rose", "risen", "rising", "increase", "increased", "grow", "grew", "gain", "gained",
      "up", "higher", "jump", "jumped", "surge", "surged", "climb", "climbed"},
     {"fall", "fell", "fallen", "falling", "decrease", "decreased", "drop", "dropped", "decline", "declined",
      "down", "lower", "plunge", "plunged", "shrink", "shrank", "slump", "slumped"}),
    ({"win", "won", "victory", "victorious", "beat"}, {"lose", "lost", "defeat", "defeated"}),
    ({"alive", "survive", "survived", "living"}, {"dead", "died", "death", "killed"}),
    ({"approve", "approved", "pass", "passed", "accept", "accepted", "adopt", "adopted"},
     {"reject", "rejected", "fail", "failed", "veto", "vetoed", "refuse", "refused"}),
    ({"ban", "banned", "prohibit", "prohibited"}, {"allow", "allowed", "permit", "permitted"}),
    ({"confirm", "confirmed", "true"}, {"deny", "denied", "false"}),
    ({"open", "opened"}, {"close", "closed", "shut"}),
    ({"safe", "harmless"}, {"dangerous", "deadly", "harmful"}),
    ({"legal", "lawful"}, {"illegal", "unlawful"}),
    ({"cause", "causes", "caused"}, {"prevent", "prevents", "prevented"}),
]
ANTONYM_GROUPS = [({stem(w) for w in a}, {stem(w) for w in b}) for a, b in _ANTONYM_GROUPS_RAW]

_NUM_RE = re.compile(r"\d+(?:\.\d+)?")
_YEAR_RE = re.compile(r"\b(?:19|20)\d{2}\b")
# "<role> of <place>": NLI can mistake "capital of Punjab, Pakistan" for "capital of Pakistan"
_ROLE_OF_RE = re.compile(r"\b(capital|president|prime minister|chief minister)"
                         r"(?:\s+(?:city|and\s+largest\s+city))?\s+of\s+(?:the\s+)?([^,.;:()]+)", re.I)


# ------------------------------------------------------------------ data model
@dataclass
class EvidenceAssessment:
    evidence: Evidence
    relevance: float
    stance: str
    strength: float = 0.0          # contradiction strength (0 for other stances)
    matched_text: str = ""         # the sentence that decided the stance
    note: str = ""                 # short human-readable justification

    @property
    def weight(self) -> float:
        return self.relevance * self.evidence.credibility


@dataclass
class ClaimVerdict:
    claim: Claim
    verdict: str
    support_score: float
    contradict_score: float
    reason: str
    assessments: list[EvidenceAssessment] = field(default_factory=list)
    queries: list[str] = field(default_factory=list)


# ------------------------------------------------------------------ cross-matching helpers
def _numbers(text: str) -> set[str]:
    return set(_NUM_RE.findall(re.sub(r"(?<=\d),(?=\d)", "", text)))


def _words(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+(?:'[a-z]+)?", text.lower())


def _has_negation(tokens: list[str]) -> bool:
    return any(t in NEG_CUES or t.endswith("n't") for t in tokens)


def _negation_before_keyterm(tokens: list[str], claim_stems: set[str], window: int = 3) -> bool:
    """True if a negation word directly precedes (within *window* words) a key term of the claim."""
    for n, t in enumerate(tokens):
        if t in NEG_CUES or t.endswith("n't"):
            if any(stem(x) in claim_stems for x in tokens[n + 1: n + 1 + window]):
                return True
    return False


def _strong_cues_near_keyterms(cand_text: str, claim_stems: set[str]) -> set[str]:
    """Strong debunking words that appear close to a key term of the claim."""
    words = _words(cand_text)
    key_pos = [i for i, w in enumerate(words) if stem(w) in claim_stems]
    found = set()
    for m in DEBUNK_STRONG_RE.finditer(cand_text.lower()):
        pos = len(_words(cand_text.lower()[: m.start()]))
        if any(abs(pos - k) <= DEBUNK_PROXIMITY for k in key_pos):
            found.add(m.group(0).lower())
    return found


def _candidate_scores(claim_text: str, candidates: list[str]) -> list[tuple[float, float]]:
    """Return (relevance, coverage) per candidate. relevance = 0.5*cosine + 0.5*coverage."""
    claim_kw = keywords(claim_text)
    claim_set = set(claim_kw)
    if not claim_set or not candidates:
        return [(0.0, 0.0)] * len(candidates)
    try:
        vec = TfidfVectorizer(analyzer=keywords, sublinear_tf=True)
        mat = vec.fit_transform([claim_text] + candidates)
        cos = cosine_similarity(mat[0], mat[1:])[0]
    except ValueError:      # empty vocabulary
        cos = [0.0] * len(candidates)
    out = []
    for cand, c in zip(candidates, cos):
        coverage = len(claim_set & set(keywords(cand))) / len(claim_set)
        out.append((0.5 * float(c) + 0.5 * coverage, coverage))
    return out


def _contradiction_signals(claim_text: str, cand_text: str, coverage: float, relevance: float,
                           fact_check: bool, single_sentence: bool = True) -> list[tuple[float, str]]:
    """List of (strength, explanation) for every contradiction cue found in a candidate sentence."""
    signals: list[tuple[float, str]] = []
    claim_words, cand_words = _words(claim_text), _words(cand_text)
    claim_stems = {stem(w) for w in claim_words}
    cand_stems = {stem(w) for w in cand_words}

    # (1) explicit debunking vocabulary that the claim itself does not use
    claim_cues = {m.group(0).lower() for m in DEBUNK_STRONG_RE.finditer(claim_text)} | \
                 {m.group(0).lower() for m in DEBUNK_WEAK_RE.finditer(claim_text)}
    if fact_check:
        cues = {m.group(0).lower() for m in DEBUNK_STRONG_RE.finditer(cand_text)} | \
               {m.group(0).lower() for m in DEBUNK_WEAK_RE.finditer(cand_text)}
        cues -= claim_cues
        if cues and coverage >= 0.4:
            signals.append((1.0, f"fact-checkers call it false ({', '.join(sorted(cues)[:3])})"))
    else:
        cues = _strong_cues_near_keyterms(cand_text, claim_stems) - claim_cues
        if cues and coverage >= 0.4:
            signals.append((0.8, f"debunking language ({', '.join(sorted(cues)[:3])})"))

    # (2) polarity mismatch (single sentences only; a negation must precede a key term)
    claim_neg = _has_negation(claim_words)
    neg_before = _negation_before_keyterm(cand_words, claim_stems)
    if single_sentence:
        if not claim_neg and neg_before and coverage >= 0.6:
            signals.append((0.7, "the source negates the statement"))
        elif claim_neg and not neg_before and coverage >= 0.8 and relevance >= 0.65:
            signals.append((0.6, "the source affirms what the claim denies"))

    # (3) antonym mismatch (rose vs fell, won vs lost, approved vs rejected ...)
    for a, b in ANTONYM_GROUPS:
        for x, y in ((a, b), (b, a)):
            if claim_stems & x and cand_stems & y and not (cand_stems & x) and coverage >= 0.4:
                signals.append((0.6, f"opposite wording ('{sorted(claim_stems & x)[0]}' vs '{sorted(cand_stems & y)[0]}')"))
                break

    # (4) numeric mismatch
    cn, sn = _numbers(claim_text), _numbers(cand_text)
    if cn and sn and not (cn & sn):
        non_num_claim = {k for k in keywords(claim_text) if not k.replace(".", "").isdigit()}
        non_num_cand = set(keywords(cand_text))
        if non_num_claim and len(non_num_claim & non_num_cand) / len(non_num_claim) >= 0.6:
            signals.append((0.5, f"different figures (claim: {sorted(cn)[0]}, source: {sorted(sn)[0]})"))
    return signals


# ------------------------------------------------------------------ step 1: evidence assessment
def _wrong_role_owner(claim_text: str, source: str) -> bool:
    """True if the source gives the claimed role only for a different place or organisation."""
    claimed = _ROLE_OF_RE.search(claim_text)
    if not claimed:
        return False
    role, owner = claimed.group(1).lower(), claimed.group(2).split()[0].lower()
    found = [o for r, o in _ROLE_OF_RE.findall(source) if r.lower() == role]
    return bool(found) and not any(re.search(rf"\b{re.escape(owner)}\b", o, re.I) for o in found)


def _other_event(claim_text: str, source: str) -> bool:
    """True if the claim names a year and the source sentence does not mention it: a different
    year's match or election cannot contradict the claim."""
    years = set(_YEAR_RE.findall(claim_text))
    return bool(years) and not (years & set(_YEAR_RE.findall(source)))


def _assess_with_nli(claim_text: str, ev: Evidence, sentences: list[str], relevance: float, nli,
                     settings: Settings) -> EvidenceAssessment:
    results = list(zip(sentences, nli.predict(sentences, claim_text)))
    pro, p_pro = max(((s, 0.0 if _wrong_role_owner(claim_text, s) else r["entailment"]) for s, r in results),
                     key=lambda x: x[1])
    con, p_con = max(((s, 0.0 if _other_event(claim_text, s) else r["contradiction"]) for s, r in results),
                     key=lambda x: x[1])
    if p_con >= settings.nli_min and p_con >= p_pro:
        return EvidenceAssessment(ev, p_con, STANCE_CONTRADICTS, strength=1.0, matched_text=con,
                                  note=f"NLI: “{con[:160]}” contradicts the claim ({p_con:.0%})")
    if p_pro >= settings.nli_min:
        return EvidenceAssessment(ev, p_pro, STANCE_SUPPORTS, matched_text=pro,
                                  note=f"NLI: “{pro[:160]}” supports the claim ({p_pro:.0%})")
    return EvidenceAssessment(ev, relevance, STANCE_RELATED, matched_text=pro,
                              note="NLI: related, but neither supports nor contradicts the claim")


def assess_evidence(claim_text: str, ev: Evidence, settings: Settings, nli=None) -> EvidenceAssessment:
    """Compare one evidence snippet with the claim."""
    sentences = split_sentences(ev.snippet) or ([ev.snippet] if ev.snippet else [])
    candidates: list[str] = []
    multi: set[int] = set()                            # indices of multi-sentence candidates
    if ev.title:
        candidates.append(ev.title)
    candidates.extend(sentences)
    if len(sentences) > 1:
        multi.add(len(candidates))
        candidates.append(" ".join(sentences[:3]))     # allow context spanning neighbouring sentences
    if not candidates:
        return EvidenceAssessment(ev, 0.0, STANCE_IRRELEVANT, note="empty snippet")

    scores = _candidate_scores(claim_text, candidates)
    best_i = max(range(len(candidates)), key=lambda i: scores[i][0])
    best_rel, _ = scores[best_i]

    best_contra: tuple[float, str, int] | None = None
    for i, (cand, (rel, cov)) in enumerate(zip(candidates, scores)):
        if rel < settings.min_relevance:
            continue
        is_title = ev.title and i == 0
        for strength, why in _contradiction_signals(claim_text, cand, cov, rel, ev.is_fact_check,
                                                     single_sentence=i not in multi):
            if is_title and ev.is_fact_check:
                strength = min(1.0, strength + 0.1)
            if best_contra is None or strength > best_contra[0]:
                best_contra = (strength, why, i)

    if best_rel < settings.min_relevance:
        return EvidenceAssessment(ev, best_rel, STANCE_IRRELEVANT, matched_text=candidates[best_i],
                                  note="little overlap with the claim")
    if nli is not None:        # meaning-based check replaces the word-matching rules below
        relevant = [c for c, (rel, _) in zip(candidates, scores) if rel >= settings.min_relevance]
        return _assess_with_nli(claim_text, ev, relevant, best_rel, nli, settings)
    if best_contra:
        strength, why, i = best_contra
        return EvidenceAssessment(ev, scores[i][0], STANCE_CONTRADICTS, strength=strength,
                                  matched_text=candidates[i], note=why)
    if best_rel >= settings.support_relevance:
        return EvidenceAssessment(ev, best_rel, STANCE_SUPPORTS, matched_text=candidates[best_i],
                                  note="key terms of the claim appear together in the source")
    return EvidenceAssessment(ev, best_rel, STANCE_RELATED, matched_text=candidates[best_i],
                              note="topically related but does not confirm the claim")


# ------------------------------------------------------------------ step 2: per-claim decision
def decide_claim(claim: Claim, assessments: list[EvidenceAssessment], ml: MLResult, settings: Settings,
                 queries: list[str] | None = None, retrieval_failed: bool = False) -> ClaimVerdict:
    support = sum(a.weight for a in assessments if a.stance == STANCE_SUPPORTS)
    contradict = sum(a.weight * a.strength for a in assessments if a.stance == STANCE_CONTRADICTS)
    n_sup = sum(a.stance == STANCE_SUPPORTS for a in assessments)
    n_con = sum(a.stance == STANCE_CONTRADICTS for a in assessments)
    total = support + contradict

    def done(verdict: str, reason: str) -> ClaimVerdict:
        return ClaimVerdict(claim, verdict, round(support, 3), round(contradict, 3), reason,
                            assessments, queries or [])

    # Secondary signal only: added to unresolved verdicts, never turns evidence into Real or Fake
    looks_fake = ml.assessable and not ml.uncertain and ml.label == "Fake"
    caution = " The writing style also resembles fake or clickbait text, so treat it with caution." \
        if looks_fake else ""

    if retrieval_failed and not assessments:
        return done(VERDICT_UNCERTAIN, "The web search could not be completed, so this claim could not be "
                                       "checked against any evidence." + caution)
    clear = [a for a in assessments
             if a.stance == STANCE_SUPPORTS and a.relevance >= settings.clear_relevance]
    credible = any(a.evidence.credibility >= settings.credible_min for a in clear)
    corroborated = len({a.evidence.domain for a in clear}) >= 2
    limited = contradict == 0 and (credible or corroborated)

    if not assessments or (total < 0.30 and not limited):
        return done(VERDICT_UNCERTAIN, "No relevant web evidence was found for this claim (it may be very "
                                       "recent, very local, or phrased in an unusual way)." + caution)

    # Evidence contradicts the claim -> Verified Fake
    if contradict >= settings.contradict_min and contradict >= 2.0 * support:
        best = max((a for a in assessments if a.stance == STANCE_CONTRADICTS), key=lambda a: a.weight * a.strength)
        return done(VERDICT_FAKE,
                    f"{n_con} source(s) contradict the claim, e.g. {best.evidence.domain}: {best.note}.")

    # Evidence supports the claim
    if support >= settings.support_min and support >= 3.0 * contradict:
        found = f"{n_sup} relevant source(s) support the claim"
        found += " and no source contradicts it" if contradict == 0 else ", clearly outweighing the contradiction"
        style_ok = not ml.assessable or (not ml.uncertain and ml.label == "Real")
        if not settings.strict_mode or style_ok:
            return done(VERDICT_REAL, found + ".")
        why = "was not confident" if ml.uncertain else "looks fake"
        return done(VERDICT_UNCERTAIN,
                    f"{found}, but Strict mode is on and the writing-style model {why}, so it is left Uncertain.")

    # Less than full support, but clear and uncontradicted -> Supported with a confidence level
    if limited:
        level = VERDICT_SUPPORTED_MODERATE if credible else VERDICT_SUPPORTED_LOW
        found = f"{len(clear)} source(s) clearly support the claim and none contradicts it, but the evidence is limited"
        if not settings.strict_mode or not ml.assessable or (not ml.uncertain and ml.label == "Real"):
            return done(level, found + "." + caution)
        return done(VERDICT_UNCERTAIN, found + ". Strict mode also needs a confident Real style score.")

    if support > 0 and contradict > 0:
        return done(VERDICT_UNCERTAIN,
                    f"The evidence is conflicting: {n_sup} source(s) support and {n_con} contradict the claim." + caution)
    return done(VERDICT_UNCERTAIN, "The retrieved sources are related to the topic but do not clearly "
                                   "confirm or refute the claim." + caution)


# ------------------------------------------------------------------ step 3: overall verdict
def aggregate_verdicts(claims: list[ClaimVerdict]) -> tuple[str, str]:
    """Combine claim-level verdicts (worst case wins: Fake > Uncertain > Real)."""
    if not claims:
        return (VERDICT_UNCERTAIN,
                "No verifiable factual claim could be isolated from the text (it may be opinion, a question or "
                "too vague), so only the writing-style signal is available and no factual verdict is given.")
    n = len(claims)
    fake = [c for c in claims if c.verdict == VERDICT_FAKE]
    real = [c for c in claims if c.verdict == VERDICT_REAL]
    if fake:
        return VERDICT_FAKE, f"{len(fake)} of {n} extracted claim(s) are contradicted by web evidence."
    if len(real) == n:
        return VERDICT_REAL, f"All {n} extracted claim(s) are supported by web evidence."
    partial = [c.verdict for c in claims if c.verdict in (VERDICT_SUPPORTED_MODERATE, VERDICT_SUPPORTED_LOW)]
    if len(real) + len(partial) == n:          # the weakest claim sets the level
        level = VERDICT_SUPPORTED_LOW if VERDICT_SUPPORTED_LOW in partial else VERDICT_SUPPORTED_MODERATE
        return level, f"All {n} extracted claim(s) are supported, at least one by limited evidence."
    return (VERDICT_UNCERTAIN,
            f"{len(real)} of {n} extracted claim(s) could be verified; the rest are unresolved "
            f"(missing, conflicting or low-confidence evidence).")
