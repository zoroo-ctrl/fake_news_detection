"""Local SQLite persistence (AnalysisHistory) - implements the ERD from Section 7.

    USER 1 ──< ANALYSIS_REQUEST 1 ──< CLAIM_VERIFICATION 1 ──< EVIDENCE_SOURCE

Columns from the ERD are kept exactly. A few extra columns store what the UI needs for audit
and replay (overall_verdict, verdict_reason, stance, relevance). No passwords or personal
credentials are stored - a user row is just a local display name.
"""
from __future__ import annotations

import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from .config import DB_PATH

SCHEMA = """
PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS "user" (
    user_id     INTEGER PRIMARY KEY AUTOINCREMENT,
    username    TEXT    NOT NULL UNIQUE,
    email       TEXT,
    created_at  TEXT    NOT NULL
);

CREATE TABLE IF NOT EXISTS analysis_request (
    request_id          INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id             INTEGER NOT NULL REFERENCES "user"(user_id) ON DELETE CASCADE,
    raw_input_text      TEXT    NOT NULL,
    ml_prediction_label TEXT    NOT NULL,          -- Real / Fake / Uncertain
    ml_confidence_score REAL    NOT NULL,
    created_at          TEXT    NOT NULL,
    overall_verdict     TEXT                       -- extra: aggregated final verdict
);

CREATE TABLE IF NOT EXISTS claim_verification (
    verification_id     INTEGER PRIMARY KEY AUTOINCREMENT,
    request_id          INTEGER NOT NULL REFERENCES analysis_request(request_id) ON DELETE CASCADE,
    extracted_claim_text TEXT   NOT NULL,
    final_system_verdict TEXT   NOT NULL,
    evaluated_at        TEXT    NOT NULL,
    verdict_reason      TEXT                       -- extra: explanation shown to the user
);

CREATE TABLE IF NOT EXISTS evidence_source (
    evidence_id       INTEGER PRIMARY KEY AUTOINCREMENT,
    verification_id   INTEGER NOT NULL REFERENCES claim_verification(verification_id) ON DELETE CASCADE,
    source_title      TEXT,
    source_url        TEXT,
    retrieved_snippet TEXT,
    stance            TEXT,                        -- extra: Supports / Contradicts / Related / Not relevant
    relevance         REAL                         -- extra: 0..1 match score
);

CREATE INDEX IF NOT EXISTS idx_request_user   ON analysis_request(user_id);
CREATE INDEX IF NOT EXISTS idx_claim_request  ON claim_verification(request_id);
CREATE INDEX IF NOT EXISTS idx_evid_claim     ON evidence_source(verification_id);

DROP VIEW IF EXISTS AnalysisHistory;
CREATE VIEW AnalysisHistory AS
SELECT  r.request_id,
        r.created_at,
        u.username,
        r.raw_input_text,
        r.ml_prediction_label,
        ROUND(r.ml_confidence_score, 3)                        AS ml_confidence_score,
        r.overall_verdict,
        COUNT(DISTINCT c.verification_id)                      AS claims_checked,
        COUNT(e.evidence_id)                                   AS evidence_items
FROM analysis_request r
JOIN "user" u                     ON u.user_id = r.user_id
LEFT JOIN claim_verification c    ON c.request_id = r.request_id
LEFT JOIN evidence_source e       ON e.verification_id = c.verification_id
GROUP BY r.request_id
ORDER BY r.request_id DESC;
"""


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


@contextmanager
def connect(db_path: Path | str = DB_PATH):
    Path(db_path).parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    try:
        yield conn
        conn.commit()
    finally:
        conn.close()


def init_db(db_path: Path | str = DB_PATH) -> None:
    with connect(db_path) as conn:
        conn.executescript(SCHEMA)


def get_or_create_user(username: str = "guest", email: str | None = None,
                       db_path: Path | str = DB_PATH) -> int:
    username = (username or "guest").strip()[:40] or "guest"
    with connect(db_path) as conn:
        row = conn.execute('SELECT user_id FROM "user" WHERE username = ?', (username,)).fetchone()
        if row:
            return int(row["user_id"])
        cur = conn.execute('INSERT INTO "user"(username, email, created_at) VALUES (?, ?, ?)',
                           (username, email, _now()))
        return int(cur.lastrowid)


def save_analysis(user_id: int, raw_text: str, ml_label: str, ml_confidence: float, overall_verdict: str,
                  claims: list[dict], db_path: Path | str = DB_PATH) -> int:
    """Persist one analysis.

    ``claims`` is a list of dicts: {claim_text, verdict, reason, evidence: [{title, url, snippet, stance, relevance}]}
    """
    now = _now()
    with connect(db_path) as conn:
        cur = conn.execute(
            "INSERT INTO analysis_request(user_id, raw_input_text, ml_prediction_label, ml_confidence_score, "
            "created_at, overall_verdict) VALUES (?, ?, ?, ?, ?, ?)",
            (user_id, raw_text, ml_label, float(ml_confidence), now, overall_verdict))
        request_id = int(cur.lastrowid)
        for c in claims:
            cc = conn.execute(
                "INSERT INTO claim_verification(request_id, extracted_claim_text, final_system_verdict, "
                "evaluated_at, verdict_reason) VALUES (?, ?, ?, ?, ?)",
                (request_id, c["claim_text"], c["verdict"], now, c.get("reason", "")))
            vid = int(cc.lastrowid)
            for e in c.get("evidence", []):
                conn.execute(
                    "INSERT INTO evidence_source(verification_id, source_title, source_url, retrieved_snippet, "
                    "stance, relevance) VALUES (?, ?, ?, ?, ?, ?)",
                    (vid, e.get("title"), e.get("url"), e.get("snippet"), e.get("stance"), e.get("relevance")))
        return request_id


def fetch_history(limit: int = 200, db_path: Path | str = DB_PATH) -> pd.DataFrame:
    with connect(db_path) as conn:
        return pd.read_sql_query("SELECT * FROM AnalysisHistory LIMIT ?", conn, params=(limit,))


def fetch_details(request_id: int, db_path: Path | str = DB_PATH) -> dict | None:
    with connect(db_path) as conn:
        req = conn.execute(
            'SELECT r.*, u.username FROM analysis_request r JOIN "user" u ON u.user_id = r.user_id '
            "WHERE r.request_id = ?", (request_id,)).fetchone()
        if not req:
            return None
        claims = []
        for c in conn.execute("SELECT * FROM claim_verification WHERE request_id = ? ORDER BY verification_id",
                              (request_id,)):
            ev = [dict(e) for e in conn.execute(
                "SELECT * FROM evidence_source WHERE verification_id = ? ORDER BY evidence_id",
                (c["verification_id"],))]
            claims.append({**dict(c), "evidence": ev})
        return {**dict(req), "claims": claims}


def clear_history(db_path: Path | str = DB_PATH) -> None:
    with connect(db_path) as conn:
        conn.execute("DELETE FROM analysis_request")      # cascades to claims and evidence
