"""Offline tests: the web is replaced by a fake retriever so every decision rule can be verified."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from fakenews import database
from fakenews.classifier import MLResult, load_or_train, train_on_seed_data
from fakenews.claims import extract_claims
from fakenews.config import Settings, VERDICT_FAKE, VERDICT_REAL, VERDICT_UNCERTAIN
from fakenews.pipeline import analyze
from fakenews.preprocessing import InputValidationError, normalize_text, validate_input
from fakenews.verdict import _other_event, _wrong_role_owner, decide_claim
from fakenews.retrieval import Evidence, RetrievalResult, credibility_of


# ----------------------------------------------------------------------------- fixtures
@pytest.fixture(scope="module")
def clf():
    return train_on_seed_data()


def fake_retriever(evidence=None, warnings=None):
    def _retrieve(claim, settings, providers=None):
        return RetrievalResult(evidence=list(evidence or []), warnings=list(warnings or []),
                               queries=[claim.query])
    return _retrieve


def ev(title, url, snippet):
    return Evidence(title=title, url=url, snippet=snippet, provider="test", credibility=credibility_of(url),
                    is_fact_check="snopes" in url or "politifact" in url)


REAL_TEXT = "The health ministry said on Tuesday that unemployment fell to 4.2 percent in the last quarter."
REAL_EVIDENCE = [
    ev("Unemployment falls to 4.2 percent", "https://www.reuters.com/economy/unemployment",
       "The health ministry said on Tuesday that unemployment fell to 4.2 percent in the last quarter."),
    ev("Jobless rate drops", "https://www.bbc.com/news/business-1",
       "Unemployment fell to 4.2 percent in the last quarter, the ministry said on Tuesday."),
]
FAKE_TEXT = "Scientists confirm the moon landing was staged in a film studio."
FAKE_EVIDENCE = [
    ev("Fact check: No, the Apollo moon landings were not staged", "https://www.snopes.com/fact-check/moon",
       "The claim that the moon landing was staged in a film studio is a debunked conspiracy theory."),
    ev("Apollo 11", "https://en.wikipedia.org/wiki/Apollo_11",
       "Apollo 11 was the spaceflight that first landed humans on the Moon in 1969."),
]


def run(text, clf, evidence=None, warnings=None, **settings_kw):
    return analyze(text, clf, Settings(**settings_kw), retriever=fake_retriever(evidence, warnings), db_path=None)


# ----------------------------------------------------------------------------- validation
@pytest.mark.parametrize("bad", ["", "   ", "hi there", "https://example.com/article",
                                 "这是一个中文新闻标题用来测试系统是否拒绝非英语输入"])
def test_invalid_inputs_rejected(bad):
    with pytest.raises(InputValidationError):
        validate_input(bad)


def test_valid_input_and_normalisation():
    assert validate_input("  Paris is the capital of France.  ") == "Paris is the capital of France."
    assert normalize_text("The QUICK, brown fox!!! http://x.com") == "quick brown fox"


# ----------------------------------------------------------------------------- style branch + tau
def test_style_model_flags_sensational_text_and_threshold(clf):
    fake = clf.predict("SHOCKING!!! Doctors HATE this miracle trick, share before they delete it!", tau=0.65)
    assert fake.label == "Fake" and not fake.uncertain
    unk = clf.predict("Scientists in Lahore built a solar-powered water pump that costs under fifty dollars.", tau=0.65)
    assert unk.uncertain                                   # confidence below tau -> "Uncertain"
    assert unk.display_label == "Uncertain"
    same = clf.predict("Scientists in Lahore built a solar-powered water pump that costs under fifty dollars.", tau=0.51)
    assert not same.uncertain                              # tau really is applied at prediction time


def test_claim_extraction():
    text = ("BREAKING!!! Scientists confirm the moon landing was staged. Is this true? "
            "I think it is awful. Share this now!")
    claims = extract_claims(text)
    assert len(claims) == 1 and "moon landing was staged" in claims[0].text
    assert extract_claims("What a beautiful day for everyone") == []


# ----------------------------------------------------------------------------- verdict rules (Sec. 6.3)
def test_verified_real_when_evidence_supports_and_ml_confident(clf):
    assert clf.predict(REAL_TEXT).label == "Real" and not clf.predict(REAL_TEXT).uncertain
    r = run(REAL_TEXT, clf, REAL_EVIDENCE)
    assert r.overall_verdict == VERDICT_REAL
    assert r.claims[0].support_score >= 0.8


def test_verified_fake_when_evidence_contradicts(clf):
    r = run(FAKE_TEXT, clf, FAKE_EVIDENCE)
    assert r.overall_verdict == VERDICT_FAKE
    assert any(a.stance == "Contradicts" for a in r.claims[0].assessments)


def test_uncertain_when_no_evidence(clf):
    r = run(REAL_TEXT, clf, evidence=[])
    assert r.overall_verdict == VERDICT_UNCERTAIN


def test_uncertain_when_search_fails(clf):
    r = run(REAL_TEXT, clf, evidence=[], warnings=["DuckDuckGo search failed (ConnectionError)"])
    assert r.overall_verdict == VERDICT_UNCERTAIN
    assert r.warnings and "could not be completed" in r.claims[0].reason


def test_uncertain_when_evidence_conflicts(clf):
    conflicting = REAL_EVIDENCE[:1] + [
        ev("Fact check: unemployment did not fall to 4.2 percent", "https://www.snopes.com/fact-check/jobs",
           "Claims that unemployment fell to 4.2 percent in the last quarter are false and misleading."),
    ]
    r = run(REAL_TEXT, clf, conflicting)
    assert r.overall_verdict in (VERDICT_UNCERTAIN, VERDICT_FAKE)
    assert r.overall_verdict != VERDICT_REAL


def test_uncertain_when_ml_low_confidence_even_if_evidence_supports(clf):
    # low-confidence style score + supporting evidence -> Uncertain in strict mode
    text = "Scientists in Lahore built a solar-powered water pump that costs less than fifty dollars."
    evid = [ev("Lahore scientists build solar water pump", "https://www.dawn.com/news/1",
               "Scientists in Lahore built a solar-powered water pump that costs less than fifty dollars."),
            ev("Solar water pump developed in Lahore", "https://www.bbc.com/news/2",
               "A team of scientists in Lahore built a solar-powered water pump costing less than fifty dollars.")]
    strict = run(text, clf, evid, strict_mode=True)
    assert strict.ml.uncertain
    assert strict.overall_verdict == VERDICT_UNCERTAIN
    assert "not confident" in strict.claims[0].reason
    relaxed = run(text, clf, evid)
    assert relaxed.overall_verdict == VERDICT_REAL


def test_numeric_and_antonym_contradiction(clf):
    text = "The health ministry said unemployment fell to 4.2 percent in the last quarter."
    wrong_number = [ev("Jobless rate", "https://www.reuters.com/x",
                       "The health ministry said unemployment fell to 7.9 percent in the last quarter.")]
    r = run(text, clf, wrong_number)
    assert r.claims[0].assessments[0].stance == "Contradicts"
    opposite = [ev("Jobless rate", "https://www.reuters.com/y",
                   "The health ministry said unemployment rose in the last quarter.")]
    r2 = run(text, clf, opposite)
    assert r2.claims[0].assessments[0].stance == "Contradicts"


def test_no_claims_gives_uncertain(clf):
    r = run("What a wonderful and beautiful day for everyone today", clf, REAL_EVIDENCE)
    assert r.claims == [] and r.overall_verdict == VERDICT_UNCERTAIN


# ----------------------------------------------------------------------------- database (ERD)
def test_history_logging(tmp_path, clf):
    db = tmp_path / "h.db"
    r = analyze(FAKE_TEXT, clf, Settings(), retriever=fake_retriever(FAKE_EVIDENCE), username="tester", db_path=db)
    assert r.request_id == 1
    hist = database.fetch_history(db_path=db)
    assert len(hist) == 1 and hist.loc[0, "overall_verdict"] == VERDICT_FAKE
    assert hist.loc[0, "username"] == "tester" and hist.loc[0, "evidence_items"] == 2
    det = database.fetch_details(1, db_path=db)
    assert det["claims"][0]["final_system_verdict"] == VERDICT_FAKE
    assert det["claims"][0]["evidence"][0]["source_url"].startswith("https://")
    database.clear_history(db_path=db)
    assert database.fetch_history(db_path=db).empty


def test_model_persistence(tmp_path):
    path = tmp_path / "m.joblib"
    m1 = load_or_train(path)
    assert path.exists() and (tmp_path / "metrics.json").exists()
    m2 = load_or_train(path)
    t = "Paris is the capital of France."
    assert abs(m1.predict(t).p_real - m2.predict(t).p_real) < 1e-9


# ----------------------------------------------------------------------------- regression: false positives
def test_incidental_negation_and_fake_word_do_not_contradict_true_claim(clf):
    tricky = [
        ev("Paris", "https://en.wikipedia.org/wiki/Paris",
           "Paris is the capital and most populous city of France. It is not the largest city by area."),
        ev("France", "https://www.britannica.com/place/France",
           "France, officially the French Republic, has its capital in Paris, which is the country's largest city."),
        ev("Fake news law", "https://www.example.com/a",
           "Parliament passed a law against fake news in France, the capital Paris said."),
    ]
    r = run("Paris is the capital of France.", clf, tricky)
    assert all(a.stance != "Contradicts" for a in r.claims[0].assessments)
    assert r.overall_verdict == VERDICT_REAL


def test_debunk_from_regular_sites_needs_corroboration_and_negated_true_claim(clf):
    nasa = ev("Moon landing myths", "https://www.nasa.gov/a",
              "The idea that the moon landing was staged in a film studio is a debunked conspiracy theory.")
    bbc = ev("Apollo", "https://www.bbc.com/b",
             "Critics have long said the moon landing was staged in a film studio, but this has been debunked.")
    # one non-fact-checker source is deliberately not enough (conservative -> Uncertain) ...
    assert run(FAKE_TEXT, clf, [nasa]).overall_verdict == VERDICT_UNCERTAIN
    # ... two agreeing credible sources are
    assert run(FAKE_TEXT, clf, [nasa, bbc]).overall_verdict == VERDICT_FAKE
    neg = run("Vaccines do not cause autism, health officials said on Monday.", clf, [
        ev("Vaccines", "https://www.who.int/a", "Health officials said on Monday that vaccines do not cause autism."),
        ev("CDC", "https://www.cdc.gov/b", "Vaccines do not cause autism, according to research reviewed by officials."),
    ])
    assert all(a.stance == "Supports" for a in neg.claims[0].assessments)


# ----------------------------------------------------------------------------- evidence-first fusion
def test_bad_grammar_well_supported_claim_is_real_in_both_modes(clf):
    text = "is obama was former president of united states of america"
    evid = [ev("Barack Obama", f"https://{site}/obama",
               "Barack Obama is a former president of the United States of America.")
            for site in ("en.wikipedia.org", "www.britannica.com", "www.bbc.com")]
    for strict in (False, True):
        r = run(text, clf, evid, strict_mode=strict)
        assert not r.ml.assessable and r.ml.display_label == "Not assessed"
        assert r.overall_verdict == VERDICT_REAL


def test_contradicted_claim_in_formal_news_style_is_fake(clf):
    text = "Officials said on Tuesday that the moon landing was staged in a film studio."
    assert run(text, clf, FAKE_EVIDENCE).overall_verdict == VERDICT_FAKE


def test_weak_evidence_stays_uncertain(clf):
    weak = [ev("Report", "https://random-blog.example/a", REAL_TEXT)]
    assert run(REAL_TEXT, clf, weak).overall_verdict == VERDICT_UNCERTAIN


def test_fake_style_does_not_veto_strong_evidence(clf):
    claim = extract_claims(REAL_TEXT)[0]
    found = run(REAL_TEXT, clf, REAL_EVIDENCE).claims[0].assessments
    fake_style = MLResult(label="Fake", p_real=0.01, confidence=0.99, tau=0.65, uncertain=False)
    assert decide_claim(claim, found, fake_style, Settings()).verdict == VERDICT_REAL
    assert decide_claim(claim, found, fake_style, Settings(strict_mode=True)).verdict == VERDICT_UNCERTAIN


# ----------------------------------------------------------------------------- limited evidence
@pytest.mark.parametrize("urls, expected", [
    (["https://www.reuters.com/a"], "Supported (Moderate Confidence)"),
    (["https://blog-one.example/a", "https://blog-two.example/b"], "Supported (Low Confidence)"),
    (["https://blog-one.example/a"], VERDICT_UNCERTAIN),
])
def test_limited_uncontradicted_support(clf, urls, expected):
    r = run(REAL_TEXT, clf, [ev("Report", u, "Unemployment fell to 4.2 percent in the last quarter, the ministry said.")
                             for u in urls])
    assert r.overall_verdict == expected, (r.claims[0].support_score, r.claims[0].reason)


# ----------------------------------------------------------------------------- NLI (model replaced by a stub)
class StubNLI:
    def predict(self, premises, claim):
        def one(p):
            label = ("contradiction" if "Islamabad is the capital" in p
                     else "neutral" if "Punjab" in p else "entailment")
            return {k: 0.96 if k == label else 0.02 for k in ("entailment", "neutral", "contradiction")}
        return [one(p) for p in premises]


@pytest.mark.parametrize("snippet, expected", [
    ("Islamabad is the capital of Pakistan.", VERDICT_FAKE),
    ("Lahore is the capital of Punjab, Pakistan.", VERDICT_UNCERTAIN),
])
def test_nli_overrides_word_matching(clf, snippet, expected):
    evid = [ev("Report", f"https://{d}/a", snippet) for d in ("www.bbc.com", "www.britannica.com")]
    r = analyze("lahore is capital of pakistan", clf, Settings(), retriever=fake_retriever(evid),
                db_path=None, nli=StubNLI())
    assert r.overall_verdict == expected


@pytest.mark.parametrize("claim, source, wrong", [
    ("lahore is capital of pakistan", "Lahore is the capital and largest city of Punjab, Pakistan.", True),
    ("lahore is capital of pakistan", "It consists of the provincial capital of Lahore and nearby areas.", True),
    ("islamabad is capital of pakistan", "Islamabad is the capital city of Pakistan.", False),
    ("islamabad is capital of pakistan", "Islamabad is the capital of the Islamic Republic of Pakistan.", False),
    ("islamabad is capital of pakistan", "Islamabad is Pakistan's capital.", False),
])
def test_role_owner_guard(claim, source, wrong):
    assert _wrong_role_owner(claim, source) is wrong


@pytest.mark.parametrize("source, other", [
    ("In 1986, Argentina won their second World Cup title.", True),
    ("Italy won their first world title, defeating Spain in the final.", True),
    ("Argentina beat Spain 1-0 to win the 2026 World Cup.", False),
])
def test_other_years_cannot_contradict(source, other):
    claim = "Spain won the FIFA World Cup in July 2026 after defeating Argentina."
    assert _other_event(claim, source) is other
    assert _other_event("lahore is capital of pakistan", source) is False
