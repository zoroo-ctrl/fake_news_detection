"""Real-time web evidence retrieval (Sec. 6.2): search APIs + snippet parsing.

Providers
---------
* Wikipedia (public REST API, no key required)
* Serper.dev Google search (primary web search, needs SERPER_API_KEY)
* DuckDuckGo web + news search (``ddgs``, no key): fallback only
* Optional deep parsing: the result page is downloaded over HTTPS and the paragraph that best
  matches the claim is extracted with BeautifulSoup.

Every network call is wrapped so that a failure (offline, rate limit, blocked site) never crashes
the app - it only produces a warning and the verdict engine falls back to "Uncertain".
"""
from __future__ import annotations

import html
import logging
import os
import re
import time
from dataclasses import dataclass, field
from typing import Iterable, Protocol
from urllib.parse import urlparse

import requests

from .claims import Claim, split_sentences
from .config import Settings
from .preprocessing import keywords

# Wikimedia asks API clients to identify themselves with contact details:
# set the environment variable FND_CONTACT to your e-mail address (or project URL).
USER_AGENT = (
    f"FakeNewsDetector/1.0 (university student project; {os.getenv('FND_CONTACT', 'contact not set')}) "
    "python-requests"
)
log = logging.getLogger(__name__)
SERPER_URL = "https://google.serper.dev/search"
RETRY_DELAYS = (1, 2)            # seconds; so at most 3 attempts
MAX_PAGE_BYTES = 1_500_000
SNIPPET_MAX_CHARS = 600

# ------------------------------------------------------------------ source credibility
FACT_CHECKERS = ("snopes.com", "politifact.com", "factcheck.org", "fullfact.org", "leadstories.com",
                 "apnews.com/hub/ap-fact-check", "reuters.com/fact-check", "afp.com", "factcheck.afp.com",
                 "checkyourfact.com", "boomlive.in", "altnews.in")
TRUSTED_DOMAINS = (
    "reuters.com", "apnews.com", "bbc.com", "bbc.co.uk", "who.int", "cdc.gov", "nih.gov", "nasa.gov",
    "nature.com", "science.org", "sciencedirect.com", "thelancet.com", "wikipedia.org", "britannica.com",
    "npr.org", "theguardian.com", "nytimes.com", "washingtonpost.com", "aljazeera.com", "dawn.com",
    "bloomberg.com", "ft.com", "economist.com", "un.org", "worldbank.org", "imf.org", "cnn.com",
    "dw.com", "france24.com", "abc.net.au", "cbc.ca", "thehindu.com", "geo.tv", "tribune.com.pk",
)


def domain_of(url: str) -> str:
    host = (urlparse(url).hostname or "").lower()
    return host[4:] if host.startswith("www.") else host


def is_fact_checker(url: str) -> bool:
    u = url.lower()
    return any(fc in u for fc in FACT_CHECKERS)


def credibility_of(url: str) -> float:
    """Heuristic source-credibility weight in (0, 1]."""
    dom = domain_of(url)
    if is_fact_checker(url):
        return 1.0
    if any(dom == d or dom.endswith("." + d) for d in TRUSTED_DOMAINS):
        return 0.85
    if dom.endswith(".gov") or ".gov." in dom or dom.endswith(".edu") or ".edu." in dom or dom.endswith(".int"):
        return 0.75
    return 0.45


def safe_http_url(url: str) -> bool:
    return urlparse(url).scheme in ("http", "https") and bool(urlparse(url).hostname)


# ------------------------------------------------------------------ data model
@dataclass
class Evidence:
    title: str
    url: str
    snippet: str
    provider: str
    credibility: float = 0.45
    domain: str = ""
    is_fact_check: bool = False

    def __post_init__(self):
        self.title = clean_text(self.title)
        self.snippet = clean_text(self.snippet)[:SNIPPET_MAX_CHARS * 2]
        if not self.domain:
            self.domain = domain_of(self.url)


@dataclass
class RetrievalResult:
    evidence: list[Evidence] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    queries: list[str] = field(default_factory=list)


class SearchProvider(Protocol):
    name: str

    def search(self, query: str, n: int, timeout: int) -> list[Evidence]: ...


# ------------------------------------------------------------------ text helpers
_TAG_RE = re.compile(r"<[^>]+>")


def clean_text(text: str | None) -> str:
    if not text:
        return ""
    text = html.unescape(_TAG_RE.sub(" ", text))
    return re.sub(r"\s+", " ", text).strip()


def _make(title: str, url: str, snippet: str, provider: str) -> Evidence | None:
    if not url or not safe_http_url(url) or not (title or snippet):
        return None
    return Evidence(title=title, url=url, snippet=snippet, provider=provider,
                    credibility=credibility_of(url), is_fact_check=is_fact_checker(url))


# ------------------------------------------------------------------ providers
class WikipediaProvider:
    name = "Wikipedia"
    API = "https://en.wikipedia.org/w/api.php"

    def search(self, query: str, n: int, timeout: int) -> list[Evidence]:
        params = {
            "action": "query", "format": "json", "generator": "search", "gsrsearch": query,
            "gsrlimit": n, "prop": "extracts|info", "exintro": 1, "explaintext": 1,
            "exsentences": 6, "exlimit": "max", "inprop": "url", "redirects": 1,
        }
        resp = requests.get(self.API, params=params, headers={"User-Agent": USER_AGENT}, timeout=timeout)
        resp.raise_for_status()
        pages = (resp.json().get("query") or {}).get("pages") or {}
        items = sorted(pages.values(), key=lambda p: p.get("index", 99))
        out = []
        for p in items:
            ev = _make(p.get("title", ""), p.get("fullurl", ""), p.get("extract", ""), self.name)
            if ev:
                out.append(ev)
        return out[:n]


class DuckDuckGoProvider:
    """Web + news search through the ``ddgs`` package."""

    name = "DuckDuckGo"

    def __init__(self, include_news: bool = True):
        self.include_news = include_news

    @staticmethod
    def _client():
        try:
            from ddgs import DDGS  # type: ignore
        except ImportError:  # older package name
            from duckduckgo_search import DDGS  # type: ignore
        return DDGS

    def search(self, query: str, n: int, timeout: int) -> list[Evidence]:
        DDGS = self._client()
        out: list[Evidence] = []
        try:
            ddgs = DDGS(timeout=timeout)
        except TypeError:
            ddgs = DDGS()

        # A failed web search must not stop the news search.
        error = None
        try:
            for r in ddgs.text(query, max_results=n) or []:
                ev = _make(r.get("title", ""), r.get("href") or r.get("url", ""), r.get("body", ""), self.name)
                if ev:
                    out.append(ev)
        except Exception as exc:
            error = exc

        if self.include_news:
            try:
                for r in ddgs.news(query, max_results=max(2, n // 2)) or []:
                    ev = _make(r.get("title", ""), r.get("url") or r.get("href", ""), r.get("body", ""),
                               f"{self.name} News")
                    if ev:
                        out.append(ev)
            except Exception:
                pass  # news endpoint is optional

        if error and not out:
            raise error  # nothing found at all: let the caller show a warning
        return out


class SerperProvider:
    """Google results through serper.dev (needs SERPER_API_KEY)."""

    name = "Serper"

    def __init__(self, api_key: str):
        self.api_key = api_key

    def search(self, query: str, n: int, timeout: int) -> list[Evidence]:
        resp = requests.post(SERPER_URL, json={"q": query, "num": n}, timeout=timeout,
                             headers={"X-API-KEY": self.api_key, "Content-Type": "application/json"})
        resp.raise_for_status()
        out = []
        for r in resp.json().get("organic", []):
            ev = _make(r.get("title", ""), r.get("link", ""), r.get("snippet", ""), self.name)
            if ev:
                out.append(ev)
        return out[:n]


def search_with_retry(provider: SearchProvider, query: str, n: int, timeout: int) -> list[Evidence]:
    """Retry rate limits, server errors and network errors with backoff. A bad key fails at once."""
    for delay in (*RETRY_DELAYS, None):
        try:
            return provider.search(query, n, timeout)
        except Exception as exc:
            status = getattr(getattr(exc, "response", None), "status_code", None)
            permanent = isinstance(exc, ImportError) or (status is not None and 400 <= status < 500 and status != 429)
            log.warning("%s search error: %s: %s", provider.name, type(exc).__name__, exc)
            if delay is None or permanent:
                raise
            time.sleep(delay)


# ------------------------------------------------------------------ snippet parsing (deep mode)
def extract_relevant_passage(url: str, claim_text: str, timeout: int = 8, max_chars: int = SNIPPET_MAX_CHARS) -> str:
    """Download *url* and return the paragraph(s) that best overlap with the claim ('' on failure)."""
    if not safe_http_url(url):
        return ""
    try:
        from bs4 import BeautifulSoup
        with requests.get(url, headers={"User-Agent": USER_AGENT, "Accept": "text/html"},
                          timeout=timeout, stream=True) as resp:
            if resp.status_code != 200 or "html" not in resp.headers.get("Content-Type", "").lower():
                return ""
            raw = b""
            for chunk in resp.iter_content(65_536):
                raw += chunk
                if len(raw) > MAX_PAGE_BYTES:
                    break
            encoding = resp.encoding or "utf-8"
        soup = BeautifulSoup(raw.decode(encoding, errors="ignore"), "html.parser")
        for tag in soup(["script", "style", "nav", "footer", "header", "aside", "form", "noscript"]):
            tag.decompose()
        paragraphs = [clean_text(p.get_text(" ")) for p in soup.find_all("p")]
        paragraphs = [p for p in paragraphs if len(p) >= 60]
        if not paragraphs:
            return ""
        claim_kw = set(keywords(claim_text))
        if not claim_kw:
            return ""
        scored = []
        for i, p in enumerate(paragraphs[:120]):
            overlap = len(claim_kw & set(keywords(p))) / len(claim_kw)
            scored.append((overlap, -i, p))
        scored.sort(reverse=True)
        best = [p for ov, _, p in scored[:2] if ov >= 0.25]
        return " ".join(best)[:max_chars]
    except Exception:
        return ""


# ------------------------------------------------------------------ orchestration
def retrieve_evidence(claim: Claim, settings: Settings,
                      providers: Iterable[SearchProvider] | None = None) -> RetrievalResult:
    """Search the web for evidence. Default: Wikipedia + Serper, with DuckDuckGo only as the fallback."""
    result = RetrievalResult()
    queries = [claim.query, f"{claim.query} fact check"]
    result.queries = queries
    n = settings.results_per_claim
    seen: set[str] = set()
    collected: list[Evidence] = []

    def warn(msg: str) -> None:
        if msg not in result.warnings:
            log.warning(msg)
            result.warnings.append(msg)

    def run(provider: SearchProvider, q: str) -> bool:
        try:
            found = search_with_retry(provider, q, n, settings.request_timeout)
        except Exception as exc:  # network error, rate limit, bad key, library missing...
            warn(f"{provider.name} search failed ({type(exc).__name__}: {str(exc)[:120]})")
            return False
        for ev in found:
            key = ev.url.split("#")[0].rstrip("/")
            if key not in seen:
                seen.add(key)
                collected.append(ev)
        return True

    if providers is not None:
        for provider in providers:
            for q in queries:
                run(provider, q)
    else:
        run(WikipediaProvider(), queries[0])
        api_key = os.getenv("SERPER_API_KEY", "").strip()
        serper_ok = False
        if api_key:
            serper = SerperProvider(api_key)
            serper_ok = all(run(serper, q) for q in queries)   # stops at the first failure
        if not serper_ok:
            warn("Using DuckDuckGo as fallback because " +
                 ("Serper failed." if api_key else "SERPER_API_KEY is not set."))
            for q in queries:
                run(DuckDuckGoProvider(), q)

    # most credible sources first (stable sort keeps provider relevance ordering inside a bucket)
    collected.sort(key=lambda e: -e.credibility)
    chosen = collected[: n + 2]

    if settings.deep_parse:
        for ev in chosen:
            passage = extract_relevant_passage(ev.url, claim.text, settings.request_timeout)
            if passage:
                # keep the search-engine snippet too: it often carries the headline sentence
                ev.snippet = clean_text(f"{ev.snippet} {passage}")[:SNIPPET_MAX_CHARS * 2]

    result.evidence = chosen
    if not chosen and not result.warnings:
        result.warnings.append("No search results were returned for this claim.")
    return result


__all__ = [
    "Evidence", "RetrievalResult", "SearchProvider", "WikipediaProvider", "SerperProvider", "DuckDuckGoProvider",
    "retrieve_evidence", "credibility_of", "domain_of", "is_fact_checker", "split_sentences",
]