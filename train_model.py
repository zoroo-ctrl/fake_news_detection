"""Train the TF-IDF + Logistic Regression stylistic classifier on a real dataset.

Examples
--------
ISOT "Fake and Real News" dataset (Fake.csv + True.csv, columns: title,text,subject,date):

    python train_model.py --fake data/Fake.csv --real data/True.csv

Any single CSV with a text column and a label column:

    python train_model.py --csv data/my_news.csv --text-col text --label-col label

Accepted label values: 1/0, real/fake, true/false (case-insensitive). 1 / real / true = Real.
The trained model is saved to models/style_classifier.joblib and is picked up by the app
automatically (delete the file to go back to the built-in bootstrap model).
"""
from __future__ import annotations

import argparse
import re
import sys

import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split

from fakenews.classifier import StyleClassifier
from fakenews.config import MODEL_PATH
from fakenews.seed_data import LABEL_FAKE, LABEL_REAL

# Wire-service datelines such as "WASHINGTON (Reuters) - " leak the label in the ISOT dataset
# (only real articles have them), so they are removed to keep the model honest.
_LEAK_RE = re.compile(r"^\s*[A-Z][A-Za-z .,'/\-]{0,40}\((?:Reuters|AP|AFP)\)\s*[-–—]\s*")

_TRUE = {"1", "real", "true", "reliable", "credible"}
_FALSE = {"0", "fake", "false", "unreliable"}


def _to_label(v) -> int:
    s = str(v).strip().lower()
    if s in _TRUE:
        return LABEL_REAL
    if s in _FALSE:
        return LABEL_FAKE
    raise ValueError(f"Unrecognised label value: {v!r}")


def load_isot(fake_path: str, real_path: str) -> pd.DataFrame:
    fake, real = pd.read_csv(fake_path), pd.read_csv(real_path)
    fake["label"], real["label"] = LABEL_FAKE, LABEL_REAL
    df = pd.concat([fake, real], ignore_index=True)
    df["text"] = (df.get("title", "").fillna("") + ". " + df["text"].fillna("")).str.strip()
    return df[["text", "label"]]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--fake", help="ISOT-style Fake.csv")
    ap.add_argument("--real", help="ISOT-style True.csv")
    ap.add_argument("--csv", help="single CSV containing text + label columns")
    ap.add_argument("--text-col", default="text")
    ap.add_argument("--label-col", default="label")
    ap.add_argument("--min-df", type=int, default=3)
    ap.add_argument("--max-features", type=int, default=50_000)
    ap.add_argument("--C", type=float, default=3.0, help="inverse regularisation strength")
    ap.add_argument("--test-size", type=float, default=0.2)
    ap.add_argument("--max-chars", type=int, default=3000, help="truncate very long articles")
    ap.add_argument("--out", default=str(MODEL_PATH))
    args = ap.parse_args()

    if args.fake and args.real:
        df, source = load_isot(args.fake, args.real), "ISOT-style Fake.csv + True.csv"
    elif args.csv:
        raw = pd.read_csv(args.csv)
        df = pd.DataFrame({"text": raw[args.text_col].fillna("").astype(str),
                           "label": raw[args.label_col].map(_to_label)})
        source = args.csv
    else:
        ap.error("provide either --fake and --real, or --csv")

    df["text"] = df["text"].str.replace(_LEAK_RE, "", regex=True).str.slice(0, args.max_chars)
    df = df[df["text"].str.split().str.len() >= 3].drop_duplicates("text").reset_index(drop=True)
    print(f"Loaded {len(df):,} unique articles  (real={int(df.label.sum()):,}, fake={int((1 - df.label).sum()):,})")

    model = StyleClassifier(min_df=args.min_df, max_features=args.max_features, C=args.C)
    m = model.fit(df["text"], df["label"], test_size=args.test_size, trained_on=source)

    # detailed report on the same held-out split
    _, x_te, _, y_te = train_test_split(df["text"].tolist(), df["label"].tolist(), test_size=args.test_size,
                                        random_state=42, stratify=df["label"].tolist())
    pred = model.pipeline.predict(x_te)
    print(classification_report(y_te, pred, target_names=["Fake", "Real"], digits=4))
    print("Confusion matrix [[TN FP] [FN TP]] (Fake=0, Real=1):")
    print(confusion_matrix(y_te, pred))
    print(f"\nHeld-out accuracy: {m['accuracy']:.2%}  (project target: > 85%)")

    from pathlib import Path
    model.save(Path(args.out))
    print(f"Saved model -> {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
