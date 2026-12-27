"""Train the TF-IDF + Logistic Regression stylistic classifier on a real dataset.

    python train_model.py --fake data/Fake.csv --real data/True.csv
    python train_model.py --csv data/my_news.csv --text-col text --label-col label

Optional unseen-dataset check (never used for training):

    python train_model.py --fake data/Fake.csv --real data/True.csv --test-csv data/WELFake_Dataset.csv

Label values: 1/0, real/fake, true/false. 1 / real / true = Real.
If a test dataset uses 1 = Fake, add --flip-test-labels.
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import GridSearchCV, train_test_split

from fakenews.classifier import StyleClassifier
from fakenews.config import MODEL_PATH
from fakenews.seed_data import LABEL_FAKE, LABEL_REAL

# Wire datelines and agency names give the label away in ISOT.
_DATELINE_RE = re.compile(r"^\s*[A-Z][A-Za-z .,'/\-]{0,60}\((?:Reuters|AP|AFP)\)\s*[-–—]\s*")
_AGENCY_RE = re.compile(r"\(?\bReuters\b\)?", re.I)

_TRUE = {"1", "real", "true", "reliable", "credible"}
_FALSE = {"0", "fake", "false", "unreliable"}


def _to_label(v) -> int:
    s = str(v).strip().lower()
    if s in _TRUE:
        return LABEL_REAL
    if s in _FALSE:
        return LABEL_FAKE
    raise ValueError(f"Unrecognised label value: {v!r}")


def _combine(df: pd.DataFrame, text_col: str, max_chars: int) -> pd.Series:
    """Clean the body FIRST (the dateline sits at its start), then add the title."""
    body = df[text_col].fillna("").astype(str).str.replace(_DATELINE_RE, "", regex=True)
    if "title" in df.columns and text_col != "title":
        body = df["title"].fillna("").astype(str) + ". " + body
    return body.str.replace(_AGENCY_RE, " ", regex=True).str.strip().str.slice(0, max_chars)


def _tidy(df: pd.DataFrame) -> pd.DataFrame:
    df = df[df["text"].str.split().str.len() >= 3]
    return df.drop_duplicates("text").reset_index(drop=True)


def load_isot(fake_path: str, real_path: str, max_chars: int) -> pd.DataFrame:
    fake, real = pd.read_csv(fake_path), pd.read_csv(real_path)
    fake["label"], real["label"] = LABEL_FAKE, LABEL_REAL
    df = pd.concat([fake, real], ignore_index=True)
    return _tidy(pd.DataFrame({"text": _combine(df, "text", max_chars), "label": df["label"]}))


def load_csv(path: str, text_col: str, label_col: str, max_chars: int) -> pd.DataFrame:
    raw = pd.read_csv(path).dropna(subset=[label_col])
    return _tidy(pd.DataFrame({"text": _combine(raw, text_col, max_chars),
                               "label": raw[label_col].map(_to_label)}))


def report(y_true, y_pred) -> None:
    print(classification_report(y_true, y_pred, labels=[LABEL_FAKE, LABEL_REAL],
                                target_names=["Fake", "Real"], digits=4))
    print("Confusion matrix (rows = actual, columns = predicted; order Fake, Real):")
    print(confusion_matrix(y_true, y_pred, labels=[LABEL_FAKE, LABEL_REAL]))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--fake", help="ISOT-style Fake.csv")
    ap.add_argument("--real", help="ISOT-style True.csv")
    ap.add_argument("--csv", help="single CSV containing text + label columns")
    ap.add_argument("--test-csv", help="unseen dataset used only for testing")
    ap.add_argument("--flip-test-labels", action="store_true")
    ap.add_argument("--text-col", default="text")
    ap.add_argument("--label-col", default="label")
    ap.add_argument("--min-df", type=int, default=3)
    ap.add_argument("--max-features", type=int, default=50_000)
    ap.add_argument("--C", type=float, default=None, help="skip the search and use this value")
    ap.add_argument("--test-size", type=float, default=0.2)
    ap.add_argument("--max-chars", type=int, default=3000)
    ap.add_argument("--jobs", type=int, default=2, help="parallel processes for the search")
    ap.add_argument("--out", default=str(MODEL_PATH))
    args = ap.parse_args()

    if args.fake and args.real:
        df, source = load_isot(args.fake, args.real, args.max_chars), "ISOT-style Fake.csv + True.csv"
    elif args.csv:
        df, source = load_csv(args.csv, args.text_col, args.label_col, args.max_chars), args.csv
    else:
        ap.error("provide either --fake and --real, or --csv")

    print(f"Loaded {len(df):,} unique articles  (real={int(df.label.sum()):,}, "
          f"fake={int((1 - df.label).sum()):,})")

    # Same split as StyleClassifier.fit (seed 42), so the test rows stay unseen.
    x_tr, x_te, y_tr, y_te = train_test_split(
        df["text"].tolist(), df["label"].tolist(), test_size=args.test_size,
        random_state=42, stratify=df["label"].tolist())

    model = StyleClassifier(min_df=args.min_df, max_features=args.max_features,
                            C=args.C if args.C is not None else 3.0)

    if args.C is None:
        print("Searching for the best C (this takes several minutes)...")
        search = GridSearchCV(model.pipeline, {"clf__C": [0.3, 1.0, 3.0, 10.0]},
                              cv=3, scoring="f1_macro", n_jobs=args.jobs, refit=False, verbose=1)
        search.fit(x_tr, y_tr)
        best_c = search.best_params_["clf__C"]
        model.pipeline.set_params(clf__C=best_c)
        print(f"Best C = {best_c}  (cross-validated macro F1 = {search.best_score_:.4f})")

    m = model.fit(df["text"], df["label"], test_size=args.test_size, trained_on=source)

    print("\n=== Held-out split of the training dataset ===")
    report(y_te, model.pipeline.predict(x_te))
    print(f"Accuracy: {m['accuracy']:.2%}")

    if args.test_csv:
        ext = load_csv(args.test_csv, args.text_col, args.label_col, args.max_chars)
        ext = ext[~ext["text"].isin(set(df["text"]))]  # drops exact repeats only
        labels = 1 - ext["label"] if args.flip_test_labels else ext["label"]
        print(f"\n=== Unseen dataset ({len(ext):,} articles) ===")
        report(labels, model.pipeline.predict(ext["text"].tolist()))

    model.save(Path(args.out))
    print(f"Saved model -> {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())