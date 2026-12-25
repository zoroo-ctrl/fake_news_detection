# Fake News Detection and Evidence-Assisted Claim Verification Using NLP

Dual-engine credibility checker: an **NLP writing-style classifier** (TF-IDF + Logistic Regression)
combined with **real-time web evidence retrieval**, claim-vs-snippet cross-matching, a
**confidence-thresholded "Uncertain" verdict**, and a **Streamlit** dashboard with **SQLite** history.

## Quick start

```bash
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# Optional but recommended: tell Wikipedia who you are (their API policy asks for contact details)
export FND_CONTACT="you@example.com"     # Windows PowerShell: $env:FND_CONTACT="you@example.com"

streamlit run app.py
```

The first launch trains a small built-in **bootstrap** model automatically (a couple of seconds).
Web search needs an internet connection.

## Train on a real dataset (needed for the >85 % accuracy target)

The bundled model only learns "neutral wire style vs. sensational style" from ~900 synthetic
sentences, so its reported accuracy (~99 %) is **not meaningful**. Download a benchmark such as the
ISOT *Fake and Real News* dataset (`Fake.csv`, `True.csv`) into `data/` and run:

```bash
python train_model.py --fake data/Fake.csv --real data/True.csv
# or any CSV with text + label columns
python train_model.py --csv data/news.csv --text-col text --label-col label
```

This saves `models/style_classifier.joblib`, prints precision/recall/F1 and a confusion matrix, and
the app uses it automatically. (Delete the file to return to the bootstrap model.)
Wire-service datelines like `(Reuters) -` are stripped because they leak the label in ISOT.

## How each feature in the project document is implemented

| Document requirement | Where |
|---|---|
| Input validation (English plain text) | `fakenews/preprocessing.py` → `validate_input` |
| Text normalisation: lower-case, special symbols, stop-words | `preprocessing.py` → `normalize_text` |
| TF-IDF + Logistic Regression stylistic classifier | `fakenews/classifier.py` → `StyleClassifier` |
| Confidence threshold τ = 0.65 → **"Uncertain"** | `classifier.py` (`MLResult.uncertain`), τ slider in sidebar |
| Assertion (claim) isolation | `fakenews/claims.py` → `extract_claims` |
| Web search integration (HTTPS to search APIs) | `fakenews/retrieval.py` → Wikipedia API + DuckDuckGo web/news + fact-check query |
| Snippet parsing / scraping of top results | `retrieval.py` → `extract_relevant_passage` (BeautifulSoup) |
| Contextual cross-matching of claim vs. snippets | `fakenews/verdict.py` → `assess_evidence` |
| **Verified Real / Verified Fake / Uncertain** rules | `verdict.py` → `decide_claim`, `aggregate_verdicts` |
| Explainability: evidence snippets + source links | "Evidence drawer" per claim, top style terms, plain-language reasons |
| Visual verdict badges, probability gauge, expandable evidence drawers | `app.py` |
| SQLite history (ERD: USER, ANALYSIS_REQUEST, CLAIM_VERIFICATION, EVIDENCE_SOURCE) + `AnalysisHistory` view | `fakenews/database.py`, History tab |
| Limitations / advisory disclaimer | "About & limitations" tab, sidebar caption |

### Verdict rules (Section 6.3)

* Evidence **supports** the claim **and** the style model is confident (≥ τ, label *Real*) → **Verified Real**
* Evidence **contradicts** the claim → **Verified Fake**
* Evidence missing, conflicting, search failed, or style confidence low → **Uncertain**
* Overall verdict over several claims: any Fake → Fake; all Real → Real; otherwise Uncertain.

*Strict mode* (sidebar, on by default) follows the paper literally. Turning it off lets very strong,
uncontradicted evidence override a low-confidence style score - useful for true stories that are
written in an unusual style (problem 3.1 in the document).

### Database notes
The four tables and columns follow the ERD. Additions: `analysis_request.overall_verdict`,
`claim_verification.verdict_reason`, `evidence_source.stance`, `evidence_source.relevance`.
The ERD draws ANALYSIS_REQUEST → CLAIM_VERIFICATION as 1-to-1; here it is 1-to-many so an article
with several claims can log each one. No passwords or credentials are stored - a "user" is only a
local session name.

## Tests

```bash
python -m pytest tests -q
```

The suite replaces the internet with mocks, so every decision rule, input check, the retrieval
parsers, and the database are verified offline.

## Project layout

```
app.py                  Streamlit UI
train_model.py          train the classifier on ISOT / any CSV
fakenews/
  config.py             paths, labels, thresholds (Settings)
  preprocessing.py      validation, normalisation, style indicators
  seed_data.py          built-in bootstrap dataset
  classifier.py         TF-IDF + Logistic Regression + tau
  claims.py             claim isolation + query building
  retrieval.py          Wikipedia / DuckDuckGo / page snippet parsing
  verdict.py            cross-matching + verdict engine
  database.py           SQLite (ERD schema)
  pipeline.py           end-to-end orchestration
tests/                  offline pytest suite
```

## Known limitations (also listed in the app)

* English plain text only; no image / audio / video analysis.
* Needs internet; very recent or local stories usually come back **Uncertain**.
* Claim isolation and contradiction detection are transparent heuristics (no spaCy / NLI model), so subtle
  contradictions can be missed and sarcasm/satire are hard. A natural upgrade path is swapping
  `assess_evidence` for a Natural Language Inference model (e.g. a MNLI-fine-tuned transformer).
* Advisory tool only - not an authoritative fact-checking body.
