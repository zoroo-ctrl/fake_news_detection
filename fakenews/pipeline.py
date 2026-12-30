"""End-to-end pipeline:

validate -> normalise -> stylistic score (+ tau) -> claim isolation -> web evidence retrieval
-> contextual cross-matching -> verdict -> SQLite logging
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

from . import database
from .claims import extract_claims
from .classifier import MLResult, StyleClassifier
from .config import DB_PATH, Settings, VERDICT_UNCERTAIN
from .preprocessing import style_indicators, style_is_assessable, validate_input
from .retrieval import RetrievalResult, retrieve_evidence
from .verdict import ClaimVerdict, aggregate_verdicts, assess_evidence, decide_claim

Retriever = Callable[..., RetrievalResult]


@dataclass
class AnalysisResult:
    text: str
    ml: MLResult
    style: dict
    claims: list[ClaimVerdict]
    overall_verdict: str
    overall_reason: str
    warnings: list[str] = field(default_factory=list)
    request_id: int | None = None


def analyze(text: str, classifier: StyleClassifier, settings: Settings | None = None,
            retriever: Retriever = retrieve_evidence, username: str = "guest",
            db_path: Path | str | None = DB_PATH, progress: Callable[[str], None] | None = None, nli=None) -> AnalysisResult:
    """Run the full dual-engine analysis. Raises InputValidationError for unusable input."""
    settings = settings or Settings()
    say = progress or (lambda _msg: None)

    say("Validating input…")
    cleaned = validate_input(text)

    say("Scoring writing style…")
    ml = classifier.predict(cleaned, tau=settings.tau)
    ml.assessable = style_is_assessable(cleaned, settings.min_style_words)
    style = style_indicators(cleaned)

    say("Isolating factual claims…")
    claims = extract_claims(cleaned, max_claims=settings.max_claims)

    warnings: list[str] = []
    verdicts: list[ClaimVerdict] = []
    for i, claim in enumerate(claims, 1):
        say(f"Searching the web for claim {i}/{len(claims)}…")
        retrieval = retriever(claim, settings)
        for w in retrieval.warnings:
            if w not in warnings:
                warnings.append(w)
        say(f"Comparing claim {i}/{len(claims)} with the evidence…")
        assessments = [assess_evidence(claim.text, ev, settings, nli) for ev in retrieval.evidence]
        # most informative first: contradictions, then supports, then by relevance
        order = {"Contradicts": 0, "Supports": 1, "Related": 2, "Not relevant": 3}
        assessments.sort(key=lambda a: (order.get(a.stance, 9), -a.weight))
        verdicts.append(decide_claim(claim, assessments, ml, settings, queries=retrieval.queries,
                                     retrieval_failed=bool(retrieval.warnings) and not retrieval.evidence))

    overall, reason = aggregate_verdicts(verdicts)
    if not claims:
        overall = VERDICT_UNCERTAIN

    result = AnalysisResult(text=cleaned, ml=ml, style=style, claims=verdicts,
                            overall_verdict=overall, overall_reason=reason, warnings=warnings)

    if db_path is not None:
        try:
            database.init_db(db_path)
            uid = database.get_or_create_user(username, db_path=db_path)
            payload = [{
                "claim_text": v.claim.text, "verdict": v.verdict, "reason": v.reason,
                "evidence": [{"title": a.evidence.title, "url": a.evidence.url, "snippet": a.evidence.snippet,
                              "stance": a.stance, "relevance": round(a.relevance, 3)} for a in v.assessments],
            } for v in verdicts]
            result.request_id = database.save_analysis(
                uid, cleaned, ml.display_label, ml.confidence, overall, payload, db_path=db_path)
        except Exception as exc:  # logging must never break the analysis
            result.warnings.append(f"History could not be saved ({type(exc).__name__}).")
    return result
