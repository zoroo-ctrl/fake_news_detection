"""Fake News Detection and Evidence-Assisted Claim Verification - Streamlit front-end.

Run with:  streamlit run app.py
"""
from __future__ import annotations

import html
import json
import os
from pathlib import Path
from urllib.parse import urlparse

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from dotenv import load_dotenv

from fakenews import database
from fakenews.classifier import MLResult, load_or_train
from fakenews.config import (DB_PATH, MODEL_PATH, STANCE_CONTRADICTS, STANCE_IRRELEVANT, STANCE_RELATED,
                             STANCE_SUPPORTS, VERDICT_FAKE, VERDICT_REAL, VERDICT_SUPPORTED_LOW, VERDICT_SUPPORTED_MODERATE,
                             VERDICT_UNCERTAIN, Settings)
from fakenews.nli import NLIModel
from fakenews.pipeline import AnalysisResult, analyze
from fakenews.preprocessing import InputValidationError

st.set_page_config(page_title="Fake News Detector", page_icon="🔍", layout="wide")

load_dotenv()                                            # reads .env
try:                                                     # .streamlit/secrets.toml or Cloud secrets
    if "SERPER_API_KEY" in st.secrets:
        os.environ["SERPER_API_KEY"] = str(st.secrets["SERPER_API_KEY"])
except Exception:                                        # no secrets file
    pass

# ----------------------------------------------------------------------------- styling helpers
VERDICT_STYLE = {
    VERDICT_REAL: ("#14532d", "#bbf7d0", "✅"),
    VERDICT_FAKE: ("#7f1d1d", "#fecaca", "❌"),
    VERDICT_UNCERTAIN: ("#78350f", "#fde68a", "❓"),
    VERDICT_SUPPORTED_MODERATE: ("#14532d", "#dcfce7", "☑️"),
    VERDICT_SUPPORTED_LOW: ("#365314", "#ecfccb", "☑️"),
}
STANCE_STYLE = {
    STANCE_SUPPORTS: ("#14532d", "#bbf7d0"),
    STANCE_CONTRADICTS: ("#7f1d1d", "#fecaca"),
    STANCE_RELATED: ("#1e3a8a", "#dbeafe"),
    STANCE_IRRELEVANT: ("#374151", "#e5e7eb"),
}
STYLE_CSS = """
<style>
.chip{display:inline-block;padding:2px 12px;border-radius:999px;font-weight:600;font-size:0.85rem;white-space:nowrap}
.banner{padding:16px 20px;border-radius:14px;margin:6px 0 14px 0}
.banner .big{font-size:1.6rem;font-weight:700}
.banner .why{font-size:0.98rem;margin-top:4px}
.snippet{border-left:4px solid #94a3b8;padding:6px 12px;margin:6px 0 2px 0;font-size:0.93rem;opacity:0.95}
.meta{font-size:0.8rem;opacity:0.7}
.termchip{display:inline-block;padding:1px 9px;margin:2px 4px 2px 0;border-radius:8px;font-size:0.82rem}
</style>
"""
st.markdown(STYLE_CSS, unsafe_allow_html=True)

EXAMPLES = {
    "Wire-style statement": "The health ministry said on Tuesday that unemployment fell to 4.2 percent in the last quarter.",
    "Conspiracy claim": "BREAKING!!! Scientists confirm the moon landing was staged in a film studio. "
                        "Share this before they delete it!",
    "Simple fact": "Paris is the capital of France.",
}


def esc(x) -> str:
    return html.escape(str(x if x is not None else ""))


def chip(label: str, fg: str, bg: str) -> str:
    return f'<span class="chip" style="color:{fg};background:{bg}">{esc(label)}</span>'


def verdict_chip(verdict: str) -> str:
    fg, bg, icon = VERDICT_STYLE.get(verdict, VERDICT_STYLE[VERDICT_UNCERTAIN])
    return chip(f"{icon} {verdict}", fg, bg)


def stance_chip(stance: str) -> str:
    fg, bg = STANCE_STYLE.get(stance, STANCE_STYLE[STANCE_IRRELEVANT])
    return chip(stance, fg, bg)


def safe_link(url: str, text: str) -> str:
    if urlparse(url or "").scheme in ("http", "https"):
        return f'<a href="{esc(url)}" target="_blank" rel="noopener noreferrer">{esc(text or url)}</a>'
    return esc(text or url)


# ----------------------------------------------------------------------------- cached resources
@st.cache_resource(show_spinner="Loading the stylistic model…")
def get_classifier():
    return load_or_train()


@st.cache_resource(show_spinner="Loading the NLI model (the first run downloads it)…")
def get_nli():
    return NLIModel()


def gauge(ml: MLResult) -> go.Figure:
    """P(Real) gauge. The amber band is the 'Uncertain' zone (confidence below tau)."""
    lo, hi = (1 - ml.tau) * 100, ml.tau * 100
    fig = go.Figure(go.Indicator(
        mode="gauge+number", value=ml.p_real * 100, number={"suffix": "%", "valueformat": ".0f"},
        title={"text": "Style score: probability the text reads as “Real”"},
        gauge={"axis": {"range": [0, 100]}, "bar": {"color": "#6366f1", "thickness": 0.28},
               "steps": [{"range": [0, lo], "color": "#fecaca"},
                         {"range": [lo, hi], "color": "#fde68a"},
                         {"range": [hi, 100], "color": "#bbf7d0"}],
               "threshold": {"line": {"color": "#111827", "width": 3}, "thickness": 0.8, "value": ml.p_real * 100}}))
    fig.update_layout(height=270, margin=dict(l=25, r=25, t=60, b=10), paper_bgcolor="rgba(0,0,0,0)")
    return fig


# ----------------------------------------------------------------------------- rendering
def render_evidence_items(items: list[dict]) -> None:
    """Evidence drawer content. Each item: title,url,snippet,stance,relevance,(credibility,domain,note,matched)."""
    if not items:
        st.caption("No evidence was retrieved for this claim.")
        return
    for it in items:
        meta = []
        if it.get("domain"):
            meta.append(esc(it["domain"]))
        if it.get("credibility") is not None:
            meta.append(f"source weight {it['credibility']:.2f}")
        if it.get("relevance") is not None:
            meta.append(f"match {float(it['relevance']):.0%}")
        st.markdown(
            f"{stance_chip(it.get('stance', ''))} &nbsp; <b>{safe_link(it.get('url', ''), it.get('title', ''))}</b>"
            f"<div class='meta'>{' · '.join(meta)}</div>"
            f"<div class='snippet'>{esc((it.get('snippet') or '')[:700])}</div>"
            + (f"<div class='meta'>Why: {esc(it['note'])}</div>" if it.get("note") else ""),
            unsafe_allow_html=True)
        st.write("")


def result_to_items(v) -> list[dict]:
    return [{"title": a.evidence.title, "url": a.evidence.url, "snippet": a.evidence.snippet, "stance": a.stance,
             "relevance": a.relevance, "credibility": a.evidence.credibility, "domain": a.evidence.domain,
             "note": a.note} for a in v.assessments]


def term_chips(terms: list[tuple[str, float]], fg: str, bg: str) -> str:
    return "".join(f'<span class="termchip" style="color:{fg};background:{bg}">{esc(t)}</span>' for t, _ in terms) \
        or "<span class='meta'>none</span>"


def render_result(res: AnalysisResult) -> None:
    fg, bg, icon = VERDICT_STYLE[res.overall_verdict]
    st.markdown(
        f"<div class='banner' style='background:{bg};color:{fg}'>"
        f"<div class='big'>{icon} {esc(res.overall_verdict)}</div>"
        f"<div class='why'>{esc(res.overall_reason)}</div></div>", unsafe_allow_html=True)
    for w in res.warnings:
        st.warning(w, icon="⚠️")
    if res.ml.assessable and not res.ml.uncertain and res.ml.label == "Fake":
        support_note = ", but web evidence supports this claim" if res.overall_verdict in (VERDICT_REAL, VERDICT_SUPPORTED_MODERATE, VERDICT_SUPPORTED_LOW) else ""
        st.warning(f"Note: phrasing resembles clickbait or informal style{support_note}.", icon="✍️")

    left, right = st.columns([1, 1])
    with left:
        if res.ml.assessable:
            st.plotly_chart(gauge(res.ml), width="stretch")
        else:
            st.info("Writing style not assessed: the input is too short or phrased like a question.")
    with right:
        st.subheader("Writing-style signal (secondary)")
        m1, m2, m3 = st.columns(3)
        m1.metric("Style label", res.ml.display_label)
        m2.metric("Confidence", f"{res.ml.confidence:.0%}" if res.ml.assessable else "–")
        m3.metric("Threshold τ", f"{res.ml.tau:.2f}")
        if res.ml.assessable and res.ml.uncertain:
            st.info(f"Confidence is below τ, so the style model does not commit to Real or Fake "
                    f"(closest class: {res.ml.label}).")
        st.markdown("**Words pushing towards Real:** " + term_chips(res.ml.top_real_terms, "#14532d", "#bbf7d0"),
                    unsafe_allow_html=True)
        st.markdown("**Words pushing towards Fake:** " + term_chips(res.ml.top_fake_terms, "#7f1d1d", "#fecaca"),
                    unsafe_allow_html=True)
        s = res.style
        with st.expander("Style indicators (sensationalism & readability)"):
            a, b, c = st.columns(3)
            a.metric("Exclamation marks", s["exclamation_marks"])
            b.metric("ALL-CAPS words", f"{s['all_caps_ratio']:.0%}")
            c.metric("Flesch reading ease", s["flesch_reading_ease"])
            st.caption(f"{s['word_count']} words · {s['sentence_count']} sentence(s) · "
                       f"avg {s['avg_sentence_length']} words/sentence")
            st.write("**Clickbait phrases:** " + (", ".join(s["clickbait_phrases"]) or "none found"))

    st.subheader(f"Claim verification ({len(res.claims)} claim{'s' if len(res.claims) != 1 else ''})")
    if not res.claims:
        st.info("No verifiable factual claim was found (opinions, questions and very short fragments are skipped).")
    for i, v in enumerate(res.claims, 1):
        with st.container(border=True):
            st.markdown(f"**Claim {i}** &nbsp; {verdict_chip(v.verdict)}", unsafe_allow_html=True)
            st.markdown(f"> {v.claim.text}")
            st.caption(f"Search query: “{v.claim.query}”")
            st.write(v.reason)
            st.progress(min(1.0, v.support_score / 2.0), text=f"Supporting evidence weight: {v.support_score:.2f}")
            st.progress(min(1.0, v.contradict_score / 2.0), text=f"Contradicting evidence weight: {v.contradict_score:.2f}")
            with st.expander(f"🔎 Evidence drawer ({len(v.assessments)} source{'s' if len(v.assessments) != 1 else ''})"):
                render_evidence_items(result_to_items(v))

    if res.request_id:
        st.caption(f"Saved to local history as request #{res.request_id}.")


# ----------------------------------------------------------------------------- sidebar
with st.sidebar:
    st.header("⚙️ Settings")
    username = st.text_input("Session name", value="guest", max_chars=40,
                             help="Only a local label for the history log. No account or password is used.")
    tau = st.slider("Confidence threshold τ", 0.50, 0.95, 0.65, 0.01,
                    help="Style-model confidence below τ is reported as “Uncertain”.")
    max_claims = st.slider("Max claims to verify", 1, 5, 3)
    results_per_claim = st.slider("Search results per claim", 3, 8, 5)
    deep_parse = st.toggle("Deep snippet parsing", value=True,
                           help="Download each result page and extract the paragraph that best matches the claim "
                                "(slower, but more precise evidence).")
    strict_mode = st.toggle("Strict mode (paper rules)", value=False,
                            help="OFF (default, evidence-first): web evidence decides the verdict; writing style "
                                 "is only a warning. ON: “Verified Real” also requires a confident “Real” style "
                                 "score (skipped for short or question-shaped input).")
    st.divider()
    clf = get_classifier()
    with st.expander("Model information"):
        st.write(f"**Trained on:** {clf.trained_on}")
        if clf.metrics:
            st.write(f"Held-out accuracy: **{clf.metrics['accuracy']:.1%}** "
                     f"(n_test = {clf.metrics['n_test']})")
        if "bootstrap" in clf.trained_on:
            st.warning("This is the small built-in bootstrap model. Train on a real dataset with "
                       "`python train_model.py` for meaningful accuracy.")
    st.caption("Non-authoritative advisory tool — not a legal or official fact-checking body.")

settings = Settings(tau=tau, max_claims=max_claims, results_per_claim=results_per_claim,
                    deep_parse=deep_parse, strict_mode=strict_mode)

# ----------------------------------------------------------------------------- main page
st.title("🔍 Fake News Detector")
st.caption("Dual-engine credibility check: NLP writing-style classifier + real-time web evidence verification")

tab_analyze, tab_history, tab_about = st.tabs(["Analyze", "History", "About & limitations"])

with tab_analyze:
    st.session_state.setdefault("input_text", "")
    st.write("Paste a headline, a short statement or an article passage (English only):")

    def _set_example(text: str) -> None:
        st.session_state["input_text"] = text

    cols = st.columns(len(EXAMPLES))
    for col, (label, text) in zip(cols, EXAMPLES.items()):
        col.button(f"Try: {label}", on_click=_set_example, args=(text,), width="stretch")

    st.text_area("News text", key="input_text", height=170, label_visibility="collapsed",
                 placeholder="e.g. The central bank announced on Monday that it will raise interest rates…")
    run_clicked = st.button("Analyze", type="primary")

    if run_clicked:
        try:
            with st.status("Analyzing…", expanded=True) as status:
                try:
                    nli, nli_error = get_nli(), None
                except Exception as exc:  # not installed, or the download failed
                    nli, nli_error = None, f"{type(exc).__name__}: {str(exc)[:200]}"
                result = analyze(st.session_state["input_text"], clf, settings, username=username,
                                 progress=lambda msg: st.write(msg), nli=nli)
                if nli_error:
                    result.warnings.append(f"NLI model unavailable, using word matching instead ({nli_error})")
                status.update(label="Analysis complete", state="complete", expanded=False)
            st.session_state["result"] = result
        except InputValidationError as exc:
            st.session_state.pop("result", None)
            st.error(str(exc))

    if "result" in st.session_state:
        render_result(st.session_state["result"])

with tab_history:
    database.init_db()
    hist = database.fetch_history()
    if hist.empty:
        st.info("No analyses saved yet. Run one in the Analyze tab.")
    else:
        view = hist.copy()
        view.loc[view["ml_prediction_label"] == "Not assessed", "ml_confidence_score"] = None
        view["raw_input_text"] = view["raw_input_text"].str.slice(0, 90)
        st.dataframe(view, hide_index=True, width="stretch", column_config={
            "request_id": "ID", "created_at": "Time (UTC)", "username": "Session", "raw_input_text": "Input",
            "ml_prediction_label": "Style label", "ml_confidence_score": "Style conf.",
            "overall_verdict": "Final verdict", "claims_checked": "Claims", "evidence_items": "Evidence"})
        c1, c2 = st.columns([3, 1])
        with c1:
            chosen = st.selectbox("Inspect a past analysis", hist["request_id"].tolist(),
                                  format_func=lambda rid: f"#{rid} — " + hist.loc[hist.request_id == rid, "raw_input_text"]
                                  .iloc[0][:70])
        with c2:
            st.download_button("⬇ Export CSV", hist.to_csv(index=False).encode("utf-8"),
                               file_name="analysis_history.csv", mime="text/csv", width="stretch")
        det = database.fetch_details(int(chosen))
        if det:
            conf = "" if det["ml_prediction_label"] == "Not assessed" else f" ({det['ml_confidence_score']:.0%})"
            st.markdown(f"**Final verdict:** {verdict_chip(det['overall_verdict'] or VERDICT_UNCERTAIN)} &nbsp; "
                        f"**Style model:** {esc(det['ml_prediction_label'])}{conf} &nbsp; "
                        f"<span class='meta'>{esc(det['created_at'])} · {esc(det['username'])}</span>",
                        unsafe_allow_html=True)
            st.text_area("Original input", det["raw_input_text"], height=110, disabled=True)
            for c in det["claims"]:
                with st.container(border=True):
                    st.markdown(f"{verdict_chip(c['final_system_verdict'])}", unsafe_allow_html=True)
                    st.markdown(f"> {c['extracted_claim_text']}")
                    if c.get("verdict_reason"):
                        st.write(c["verdict_reason"])
                    with st.expander(f"🔎 Evidence drawer ({len(c['evidence'])})"):
                        render_evidence_items([{"title": e["source_title"], "url": e["source_url"],
                                                "snippet": e["retrieved_snippet"], "stance": e["stance"],
                                                "relevance": e["relevance"]} for e in c["evidence"]])
        with st.expander("Danger zone"):
            confirm = st.checkbox("I understand this permanently deletes all saved history")
            if st.button("Clear history", disabled=not confirm):
                database.clear_history()
                st.session_state.pop("result", None)
                st.rerun()

with tab_about:
    st.markdown("""
### How it works
1. **Validation & normalisation** – input is checked (English text, length) and cleaned (lower-casing, punctuation and stop-word removal).
2. **Stylistic classification** – TF-IDF features + Logistic Regression give a probability that the *writing style* is credible.
   If confidence is below **τ** the branch reports **Uncertain** instead of forcing Real/Fake.
3. **Claim isolation** – the core subject-predicate factual assertions are extracted from the text.
4. **Web evidence retrieval** – each claim is sent as a query to Wikipedia and Google via Serper (plus a fact-check query), with DuckDuckGo as fallback; result pages can be parsed for the most relevant paragraph.
5. **Evidence-assisted verdict** – each snippet is cross-matched with the claim (TF-IDF cosine + key-term coverage, plus contradiction cues: debunking language, negation, opposite wording, mismatched figures), then:
   - evidence clearly supports the claim → **Verified Real** (Strict mode also needs a confident style score)
   - evidence contradicts the claim → **Verified Fake**
   - evidence missing, weak or conflicting → **Uncertain**
6. **Logging** – every analysis, claim and evidence snippet is stored in a local SQLite database (`data/analysis_history.db`).

### Limitations
- English plain text only — no images, audio, video, memes or translation.
- Needs an internet connection; results depend on search-engine availability, rate limits and how well recent events are indexed. Very recent or very local stories will usually come back **Uncertain**.
- Satire, sarcasm, hyperbole and metaphor are hard for claim isolation.
- Contradiction detection uses transparent heuristics, not a full natural-language-inference model, so it can miss subtle contradictions or be fooled by unusual phrasing.
- This is an **advisory assistant**. It does not establish absolute truth and is not an official fact-checking body — always read the sources in the evidence drawers.
""")
