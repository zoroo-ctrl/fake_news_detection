# Fake News Detection and Evidence-Assisted Claim Verification Using NLP

Dual-engine credibility checker: an **NLP writing-style classifier** (TF-IDF + Logistic Regression)
combined with **real-time web evidence retrieval**, claim-vs-snippet cross-matching, a
**confidence-thresholded "Uncertain" verdict**, and a **Streamlit** dashboard with **SQLite** history.


### 1. Download the project

```bash
git clone https://github.com/zoroo-ctrl/fake_news_detection
cd fake_news_detection
```

### 2. Create and activate a virtual environment

```bash
python3 -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
```

`(.venv)` appears at the start of the terminal line. Run the `source` command again in every new terminal.

### 3. Install the requirements

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu   # CPU build, much smaller
pip install -r requirements.txt
```

### 4. Add your search API key

1. Create a free account at https://serper.dev and copy your API key.
2. Run `nano .env` in the project folder.
3. Add this line, with no spaces or quotes:

   ```
   SERPER_API_KEY=your_key_here
   ```
4. Save and exit: `Ctrl+X`, then `Y`, then `Enter`.

`.env` is ignored by Git. Never share or commit your key. Without a key, search falls back to DuckDuckGo.

### 5. Train on real data (optional, recommended)

1. download the **ISOT Fake News Dataset**.
2. Extract the download and put `Fake.csv` and `True.csv` in the project's `data/` folder.
3. Train the model:

   ```bash
   python train_model.py --fake data/Fake.csv --real data/True.csv
   ```

This prints accuracy, precision, recall and a confusion matrix, and saves `models/style_classifier.joblib`,
which the app then uses. Wire-service datelines like `(Reuters) -` are removed because they give away the label.
Any CSV with text and label columns also works:

```bash
python train_model.py --csv data/news.csv --text-col text --label-col label
```

If you skip this step, the app trains a small built-in model on about 900 made-up sentences. Its accuracy
figure is not meaningful.

### 6. Run the app

```bash
streamlit run app.py
```

The first analysis downloads the NLI model (`MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli`) from Hugging Face,
which can take several minutes. If it cannot load, the app shows a warning and uses word matching instead.

## How each feature in the project document is implemented

| Document requirement | Where |
|---|---|
| Input validation (English plain text) | `fakenews/preprocessing.py` → `validate_input` |
| Text normalisation: lower-case, special symbols, stop-words | `preprocessing.py` → `normalize_text` |
| TF-IDF + Logistic Regression stylistic classifier | `fakenews/classifier.py` → `StyleClassifier` |
| Confidence threshold τ = 0.65 → **"Uncertain"** | `classifier.py` (`MLResult.uncertain`), τ slider in sidebar |
| Assertion (claim) isolation | `fakenews/claims.py` → `extract_claims` |
| Web search integration (HTTPS to search APIs) | `fakenews/retrieval.py` → Wikipedia + Serper.dev (Google), DuckDuckGo as fallback |
| Snippet parsing / scraping of top results | `retrieval.py` → `extract_relevant_passage` (BeautifulSoup) |
| Contextual cross-matching of claim vs. snippets | `verdict.py` → `assess_evidence`, `fakenews/nli.py` (NLI model) |
| **Verified Real / Verified Fake / Uncertain** rules | `verdict.py` → `decide_claim`, `aggregate_verdicts` |
| Explainability: evidence snippets + source links | "Evidence drawer" per claim, top style terms, plain-language reasons |
| Visual verdict badges, probability gauge, expandable evidence drawers | `app.py` |
| SQLite history (ERD: USER, ANALYSIS_REQUEST, CLAIM_VERIFICATION, EVIDENCE_SOURCE) + `AnalysisHistory` view | `fakenews/database.py`, History tab |
| Limitations / advisory disclaimer | "About & limitations" tab, sidebar caption |

### Verdict rules (Section 6.3)

* Evidence clearly **supports** the claim → **Verified Real**
* Clear but limited support, no contradiction → **Supported (Low / Moderate Confidence)**
* Evidence **contradicts** the claim → **Verified Fake**
* Evidence missing, weak or conflicting → **Uncertain**
* Overall verdict over several claims: any Fake → Fake; all Real → Real; otherwise Uncertain.

The writing-style score is only a warning by default. *Strict mode* (off by default) restores the rule that
Verified Real also needs a confident style score.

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
  retrieval.py          Wikipedia / Serper / DuckDuckGo / page snippet parsing
  nli.py                supports / contradicts check with an NLI model
  verdict.py            cross-matching + verdict engine
  database.py           SQLite (ERD schema)
  pipeline.py           end-to-end orchestration
tests/                  offline pytest suite
```

## Known limitations (also listed in the app)

* English plain text only; no image / audio / video analysis.
* Needs internet; very recent or local stories usually come back **Uncertain**.
* Claim isolation uses simple rules (no spaCy), and sarcasm and satire are hard.
* The NLI model can sometimes misjudge whether a source supports a claim, especially when the wording is very
  similar but the meaning differs. Check the sources in the evidence drawer.
* Advisory tool only - not an authoritative fact-checking body.