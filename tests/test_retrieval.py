"""Retrieval tests with the network mocked (verifies parsing, dedup, ordering and failure handling)."""
from __future__ import annotations

import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from fakenews.claims import Claim
from fakenews.config import Settings
from fakenews.retrieval import (DuckDuckGoProvider, WikipediaProvider, credibility_of, extract_relevant_passage,
                                retrieve_evidence)

CLAIM = Claim(text="Scientists confirm the moon landing was staged in a film studio.",
              query="Scientists confirm moon landing staged film studio", score=2.0)

WIKI_JSON = {"query": {"pages": {
    "2": {"title": "Apollo 11", "index": 2, "fullurl": "https://en.wikipedia.org/wiki/Apollo_11",
          "extract": "Apollo 11 was the spaceflight that first landed humans on the Moon."},
    "1": {"title": "Moon landing conspiracy theories", "index": 1,
          "fullurl": "https://en.wikipedia.org/wiki/Moon_landing_conspiracy_theories",
          "extract": "Moon landing conspiracy theories claim it was staged. They have been debunked."},
}}}

HTML_PAGE = b"""<html><body><nav>menu menu menu</nav>
<p>Short.</p>
<p>Cooking pasta requires boiling water and a pinch of salt for about ten minutes in a large pot.</p>
<p>Scientists have repeatedly explained that the moon landing was not staged in a film studio, citing photographs and rock samples.</p>
<script>var x = 1;</script></body></html>"""


def fake_response(json_data=None, html=None, status=200):
    resp = MagicMock()
    resp.status_code = status
    resp.json.return_value = json_data
    resp.raise_for_status.return_value = None
    resp.headers = {"Content-Type": "text/html; charset=utf-8"}
    resp.encoding = "utf-8"
    resp.iter_content.return_value = [html] if html else []
    resp.__enter__ = lambda self: self
    resp.__exit__ = lambda *a: False
    return resp


def test_credibility_weights():
    assert credibility_of("https://www.snopes.com/fact-check/x") == 1.0
    assert credibility_of("https://www.reuters.com/a") == 0.85
    assert credibility_of("https://ministry.gov.pk/x") == 0.75
    assert credibility_of("https://random-blog.example/x") == 0.45


def test_wikipedia_provider_parses_and_orders():
    with patch("fakenews.retrieval.requests.get", return_value=fake_response(json_data=WIKI_JSON)):
        out = WikipediaProvider().search("moon landing", 3, 5)
    assert [e.title for e in out] == ["Moon landing conspiracy theories", "Apollo 11"]
    assert out[0].credibility == 0.85 and out[0].domain == "en.wikipedia.org"


def test_duckduckgo_provider_maps_fields():
    ddgs = MagicMock()
    ddgs.text.return_value = [{"title": "T <b>x</b>", "href": "https://www.bbc.com/a", "body": "Body &amp; more"}]
    ddgs.news.return_value = [{"title": "N", "url": "https://www.dawn.com/n", "body": "news body"}]
    with patch.object(DuckDuckGoProvider, "_client", return_value=lambda **kw: ddgs):
        out = DuckDuckGoProvider().search("q", 4, 5)
    assert out[0].title == "T x" and out[0].snippet == "Body & more"
    assert {e.provider for e in out} == {"DuckDuckGo", "DuckDuckGo News"}


def test_deep_parse_extracts_best_paragraph():
    with patch("fakenews.retrieval.requests.get", return_value=fake_response(html=HTML_PAGE)):
        passage = extract_relevant_passage("https://example.com/a", CLAIM.text)
    assert "moon landing was not staged" in passage and "pasta" not in passage and "menu" not in passage


def test_deep_parse_failure_returns_empty():
    with patch("fakenews.retrieval.requests.get", side_effect=ConnectionError("boom")):
        assert extract_relevant_passage("https://example.com/a", CLAIM.text) == ""
    assert extract_relevant_passage("ftp://example.com/a", CLAIM.text) == ""


def test_retrieve_evidence_dedupes_sorts_and_reports_failures(monkeypatch):
    monkeypatch.delenv("SERPER_API_KEY", raising=False)
    monkeypatch.setattr("fakenews.retrieval.time.sleep", lambda s: None)
    ddgs = MagicMock()
    ddgs.text.return_value = [
        {"title": "Blog", "href": "https://random-blog.example/x", "body": "blog body"},
        {"title": "Snopes", "href": "https://www.snopes.com/fact-check/moon", "body": "false claim"},
        {"title": "Apollo dup", "href": "https://en.wikipedia.org/wiki/Apollo_11", "body": "dup"},
    ]
    ddgs.news.return_value = []
    with patch("fakenews.retrieval.requests.get", return_value=fake_response(json_data=WIKI_JSON)), \
         patch.object(DuckDuckGoProvider, "_client", return_value=lambda **kw: ddgs):
        res = retrieve_evidence(CLAIM, Settings(deep_parse=False))
    urls = [e.url for e in res.evidence]
    assert len(urls) == len(set(urls))                    # de-duplicated across providers / queries
    assert res.evidence[0].domain == "snopes.com"         # most credible source first
    assert len(res.queries) == 2 and "fact check" in res.queries[1]
    assert len(res.warnings) == 1 and "SERPER_API_KEY is not set" in res.warnings[0]

    with patch("fakenews.retrieval.requests.get", side_effect=ConnectionError("offline")), \
         patch.object(DuckDuckGoProvider, "_client", side_effect=RuntimeError("blocked")):
        bad = retrieve_evidence(CLAIM, Settings(deep_parse=False))
    assert bad.evidence == [] and len(bad.warnings) == 3   # never raises, only warns


def test_serper_is_primary_and_ddg_is_not_called(monkeypatch):
    monkeypatch.setenv("SERPER_API_KEY", "test-key")
    reply = {"organic": [{"title": "T", "link": "https://www.bbc.com/a", "snippet": "S"}]}
    with patch("fakenews.retrieval.requests.get", return_value=fake_response(json_data=WIKI_JSON)), \
         patch("fakenews.retrieval.requests.post", return_value=fake_response(json_data=reply)), \
         patch.object(DuckDuckGoProvider, "_client") as ddg:
        res = retrieve_evidence(CLAIM, Settings(deep_parse=False))
    ddg.assert_not_called()
    assert not res.warnings and any(e.provider == "Serper" for e in res.evidence)


def test_serper_failure_retries_then_falls_back(monkeypatch):
    monkeypatch.setenv("SERPER_API_KEY", "test-key")
    monkeypatch.setattr("fakenews.retrieval.time.sleep", lambda s: None)
    ddgs = MagicMock()
    ddgs.text.return_value = [{"title": "D", "href": "https://www.bbc.com/d", "body": "b"}]
    ddgs.news.return_value = []
    with patch("fakenews.retrieval.requests.get", return_value=fake_response(json_data=WIKI_JSON)), \
         patch("fakenews.retrieval.requests.post", side_effect=ConnectionError("down")) as post, \
         patch.object(DuckDuckGoProvider, "_client", return_value=lambda **kw: ddgs):
        res = retrieve_evidence(CLAIM, Settings(deep_parse=False))
    assert post.call_count == 3
    assert "Serper search failed" in res.warnings[0] and any(e.provider == "DuckDuckGo" for e in res.evidence)
