"""Stylistic classification engine (Sec. 6.1): TF-IDF + Logistic Regression + confidence threshold."""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from .config import MODEL_PATH
from .preprocessing import normalize_text
from .seed_data import LABEL_FAKE, LABEL_REAL, build_seed_dataset


@dataclass
class MLResult:
    """Output of the stylistic branch."""

    label: str                      # "Real" or "Fake" (argmax class)
    p_real: float                   # P(Real) in [0, 1]
    confidence: float               # max(P(Real), P(Fake))
    tau: float
    uncertain: bool                 # confidence < tau  ->  "Uncertain" flag
    top_real_terms: list[tuple[str, float]] = field(default_factory=list)
    top_fake_terms: list[tuple[str, float]] = field(default_factory=list)
    assessable: bool = True         # False for short / question-shaped input

    @property
    def display_label(self) -> str:
        if not self.assessable:
            return "Not assessed"
        return "Uncertain" if self.uncertain else self.label


def _split_tokens(text: str) -> list[str]:
    return text.split()


class StyleClassifier:
    """TF-IDF vectoriser + Logistic Regression. The threshold tau is applied at prediction time."""

    def __init__(self, min_df: int = 2, max_features: int = 50_000, C: float = 3.0):
        self.pipeline = Pipeline([
            ("tfidf", TfidfVectorizer(
                preprocessor=normalize_text, tokenizer=_split_tokens, token_pattern=None,
                ngram_range=(1, 2), min_df=min_df, max_features=max_features, sublinear_tf=True,
            )),
            ("clf", LogisticRegression(C=C, max_iter=2000, class_weight="balanced")),
        ])
        self.metrics: dict = {}
        self.trained_on: str = "untrained"

    # ------------------------------------------------------------------ training
    def fit(self, texts, labels, test_size: float = 0.2, seed: int = 42, trained_on: str = "custom") -> dict:
        texts, labels = list(texts), list(labels)
        x_tr, x_te, y_tr, y_te = train_test_split(
            texts, labels, test_size=test_size, random_state=seed, stratify=labels
        )
        self.pipeline.fit(x_tr, y_tr)
        pred = self.pipeline.predict(x_te)
        prec, rec, f1, _ = precision_recall_fscore_support(y_te, pred, average="binary", zero_division=0)
        self.metrics = {
            "accuracy": float(accuracy_score(y_te, pred)),
            "precision": float(prec), "recall": float(rec), "f1": float(f1),
            "n_train": len(x_tr), "n_test": len(x_te),
        }
        self.trained_on = trained_on
        return self.metrics

    # ------------------------------------------------------------------ inference
    def predict(self, text: str, tau: float = 0.65, top_k: int = 5) -> MLResult:
        p_real = float(self.pipeline.predict_proba([text])[0][list(self.pipeline.classes_).index(LABEL_REAL)])
        label = "Real" if p_real >= 0.5 else "Fake"
        confidence = max(p_real, 1.0 - p_real)
        real_terms, fake_terms = self._explain(text, top_k)
        return MLResult(label=label, p_real=p_real, confidence=confidence, tau=tau,
                        uncertain=confidence < tau, top_real_terms=real_terms, top_fake_terms=fake_terms)

    def _explain(self, text: str, top_k: int) -> tuple[list[tuple[str, float]], list[tuple[str, float]]]:
        """Terms of *text* that pushed the score towards Real / Fake (coef x tf-idf)."""
        vec: TfidfVectorizer = self.pipeline.named_steps["tfidf"]
        clf: LogisticRegression = self.pipeline.named_steps["clf"]
        x = vec.transform([text]).tocoo()
        if x.nnz == 0:
            return [], []
        names = vec.get_feature_names_out()
        coefs = clf.coef_[0]
        if list(clf.classes_)[1] != LABEL_REAL:      # make sure positive weights mean "Real"
            coefs = -coefs
        contrib = [(str(names[c]), float(v * coefs[c])) for c, v in zip(x.col, x.data)]
        real = sorted((t for t in contrib if t[1] > 0), key=lambda t: -t[1])[:top_k]
        fake = sorted((t for t in contrib if t[1] < 0), key=lambda t: t[1])[:top_k]
        return real, [(t, abs(v)) for t, v in fake]

    # ------------------------------------------------------------------ persistence
    def save(self, path: Path = MODEL_PATH) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, path)
        (path.parent / "metrics.json").write_text(
            json.dumps({"trained_on": self.trained_on, **self.metrics}, indent=2)
        )

    @staticmethod
    def load(path: Path = MODEL_PATH) -> "StyleClassifier":
        obj = joblib.load(path)
        if not isinstance(obj, StyleClassifier):
            raise TypeError("Model file does not contain a StyleClassifier")
        return obj


def train_on_seed_data() -> StyleClassifier:
    texts, labels = build_seed_dataset()
    model = StyleClassifier(min_df=1)
    model.fit(texts, labels, trained_on="built-in seed dataset (bootstrap only)")
    return model


def load_or_train(path: Path = MODEL_PATH, force_retrain: bool = False) -> StyleClassifier:
    """Load the saved model; if it is missing/incompatible, train the bootstrap model."""
    if not force_retrain and path.exists():
        try:
            return StyleClassifier.load(path)
        except Exception:
            pass  # e.g. different scikit-learn version -> retrain below
    model = train_on_seed_data()
    try:
        model.save(path)
    except OSError:
        pass
    return model


__all__ = ["StyleClassifier", "MLResult", "load_or_train", "train_on_seed_data", "LABEL_REAL", "LABEL_FAKE"]
