"""Central configuration: paths, verdict labels and tunable thresholds."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_DIR = BASE_DIR / "models"
DATA_DIR = BASE_DIR / "data"
MODEL_PATH = MODEL_DIR / "style_classifier.joblib"
DB_PATH = DATA_DIR / "analysis_history.db"

# Final verdict labels (Section 6.3 of the project document)
VERDICT_REAL = "Verified Real"
VERDICT_FAKE = "Verified Fake"
VERDICT_UNCERTAIN = "Uncertain"
VERDICT_SUPPORTED_MODERATE = "Supported (Moderate Confidence)"
VERDICT_SUPPORTED_LOW = "Supported (Low Confidence)"

# Evidence stances
STANCE_SUPPORTS = "Supports"
STANCE_CONTRADICTS = "Contradicts"
STANCE_RELATED = "Related"
STANCE_IRRELEVANT = "Not relevant"


@dataclass
class Settings:
    """Runtime settings (all exposed in the Streamlit sidebar)."""

    # Confidence threshold tau = 0.65 (Section 8): below this the style model says "Uncertain"
    tau: float = 0.65

    # Claim isolation / retrieval
    max_claims: int = 3
    results_per_claim: int = 5
    deep_parse: bool = True          # fetch the page and extract the most relevant paragraph
    request_timeout: int = 8         # seconds, per HTTPS request

    # Evidence matching
    min_relevance: float = 0.30      # below this a snippet is "not relevant"
    support_relevance: float = 0.50  # at/above this a non-contradicting snippet "supports"

    # Verdict engine
    strict_mode: bool = False        # False = evidence-first; True = Verified Real also needs the style score
    min_style_words: int = 8         # shorter inputs are too small to judge writing style
    clear_relevance: float = 0.65    # match needed for a source to count as "clearly" supporting
    credible_min: float = 0.75       # source weight that counts as credible on its own
    nli_min: float = 0.70            # NLI probability needed to call a source supporting / contradicting
    support_min: float = 0.80        # weighted support needed for a supported claim
    contradict_min: float = 0.40     # weighted contradiction needed for Verified Fake
