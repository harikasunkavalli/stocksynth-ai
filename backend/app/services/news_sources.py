"""Server-side news fetching. Keys stay in environment variables and are never returned.

Sources: GDELT (primary, no key), Google News RSS search (automatic keyless backup), NewsAPI (optional key).
Every article is real and says which service delivered it. Nothing is generated.
"""
from __future__ import annotations

import json
import logging
import os
import re
import threading
import xml.etree.ElementTree as ET
from email.utils import parsedate_to_datetime
import time
from datetime import datetime, timezone
from pathlib import Path

import httpx

log = logging.getLogger("stocksynth.news")
GDELT_URL = "https://api.gdeltproject.org/api/v2/doc/doc"
NEWSAPI_URL = "https://newsapi.org/v2/everything"
GOOGLE_URL = "https://news.google.com/rss/search"
PROVIDER_NAMES = {"gdelt": "GDELT", "google_news": "Google News RSS", "newsapi": "NewsAPI"}
FALLBACK_CACHE_SECONDS = 180  # try GDELT again sooner than a normal cache refresh
# The connect limit includes the TLS handshake, which can take over 10 s to reach GDELT.
TIMEOUT = httpx.Timeout(25.0, connect=25.0)
# One shared client keeps the connection open, so later fetches skip that handshake.
_client = httpx.Client(timeout=TIMEOUT, limits=httpx.Limits(keepalive_expiry=120))
CACHE_SECONDS = 600
GDELT_GAP = 5.5  # GDELT asks for at most one request every 5 seconds

CATEGORY_QUERIES = {
    "inflation": '(inflation OR "consumer prices" OR "cost of living")',
    "economy": '("consumer spending" OR "interest rates" OR unemployment)',
    "weather": '(hurricane OR heatwave OR snowstorm OR flooding)',
    "supply_chain": '("supply chain" OR "product shortage" OR "chip shortage")',
    "product_launch": '("product launch" OR "new smartphone" OR "new product")',
    "festival": '("holiday shopping" OR "black friday" OR "christmas shopping")',
    "transport": '("port strike" OR "freight costs" OR "shipping delays" OR "rail strike")',
    "consumer_trend": '("consumer trends" OR "shopping trends" OR "shoppers are")',
    "general_retail": '("retail sales" OR retailers OR "retail industry")',
}
_cache: dict[tuple, tuple[float, list[dict]]] = {}
_lock = threading.Lock()
_last_call = 0.0
_blocked_until = 0.0
COOLDOWN = 120.0  # after GDELT refuses, leave it alone (longer if it sends Retry-After)
TIMEOUT_COOLDOWN = 60.0  # after a GDELT timeout
SAVED_FILE = Path(__file__).resolve().parents[2] / "datasets" / "news_saved.json"


def _get(url: str, **kwargs) -> httpx.Response:
    return _client.get(url, **kwargs)


class NewsError(RuntimeError):
    def __init__(self, message: str, status: int = 502):
        super().__init__(message)
        self.status = status


def _clean_query(q: str) -> str:
    """Letters, digits, spaces, hyphens and apostrophes only: no search operators from users."""
    q = " ".join("".join(ch if ch.isalnum() or ch in " -'" else " " for ch in q).split())[:120]
    if len(q) < 3:
        raise NewsError("Enter a search keyword of at least 3 letters.", 422)
    return f'"{q}"' if " " in q else q


def _gdelt(query: str, limit: int) -> list[dict]:
    global _last_call, _blocked_until
    if time.monotonic() < _blocked_until:
        raise NewsError(f"GDELT is limiting requests. Try again in {int(_blocked_until - time.monotonic()) + 1} seconds.", 503)
    wait = GDELT_GAP - (time.monotonic() - _last_call)
    if wait > 0:
        time.sleep(wait)
    try:
        r = _get(GDELT_URL, params={
            "query": f"{query} sourcelang:english", "mode": "artlist", "format": "json",
            "maxrecords": limit, "timespan": "7d", "sort": "datedesc"})
    except httpx.TimeoutException:
        _blocked_until = time.monotonic() + TIMEOUT_COOLDOWN  # do not make the next search wait 25 s too
        raise NewsError("GDELT did not respond in time. Try again shortly.", 504)
    except httpx.HTTPError as exc:
        raise NewsError(f"Could not reach GDELT ({type(exc).__name__}). Check the internet connection.")
    finally:
        _last_call = time.monotonic()
    if r.status_code == 429:
        try:
            wait_for = max(COOLDOWN, float(r.headers.get("retry-after", 0)))
        except ValueError:
            wait_for = COOLDOWN
        _blocked_until = time.monotonic() + wait_for
        raise NewsError("GDELT is limiting requests. Wait a minute and try again.", 503)
    if r.status_code != 200:
        raise NewsError(f"GDELT returned HTTP {r.status_code}.")
    try:
        data = r.json() if r.text.strip() else {}
    except ValueError:  # GDELT reports query problems as plain text with status 200
        raise NewsError(f"GDELT rejected the request: {r.text.strip()[:160]}")
    out, seen = [], set()
    for a in data.get("articles", []):
        title, url = (a.get("title") or "").strip(), a.get("url") or ""
        if not title or title.lower() in seen or not url.startswith(("http://", "https://")):
            continue
        seen.add(title.lower())
        try:
            when = datetime.strptime(a.get("seendate", ""), "%Y%m%dT%H%M%SZ").isoformat() + "Z"
        except ValueError:
            when = None
        out.append({"title": title[:500], "description": "", "url": url[:1000], "source": a.get("domain", ""),
                    "published_at": when, "date_kind": "first seen by GDELT", "provider": "GDELT"})
    return out


def _newsapi(query: str, limit: int, key: str) -> list[dict]:
    try:
        r = _get(NEWSAPI_URL, headers={"X-Api-Key": key},
                      params={"q": query, "language": "en", "sortBy": "publishedAt", "pageSize": limit})
        data = r.json()
    except httpx.TimeoutException:
        raise NewsError("NewsAPI did not respond in time.", 504)
    except (httpx.HTTPError, ValueError) as exc:
        raise NewsError(f"Could not read NewsAPI ({type(exc).__name__}).")
    if r.status_code != 200:
        raise NewsError(f"NewsAPI refused the request: {data.get('code', r.status_code)}.")
    return [{"title": a["title"][:500], "description": (a.get("description") or "")[:2000], "url": a["url"][:1000],
             "source": (a.get("source") or {}).get("name", ""), "published_at": a.get("publishedAt"),
             "date_kind": "published", "provider": "NewsAPI"}
            for a in data.get("articles", [])
            if a.get("title") and (a.get("url") or "").startswith(("http://", "https://"))]


def _google(query: str, limit: int) -> list[dict]:
    """Google News RSS search: public, keyless. Links open the article through news.google.com."""
    try:
        r = _get(GOOGLE_URL, params={"q": f"{query} when:7d", "hl": "en-US", "gl": "US", "ceid": "US:en"},
                 follow_redirects=True)
    except httpx.TimeoutException:
        raise NewsError("Google News did not respond in time.", 504)
    except httpx.HTTPError as exc:
        raise NewsError(f"Could not reach Google News ({type(exc).__name__}).")
    if r.status_code != 200:
        raise NewsError(f"Google News returned HTTP {r.status_code}.", 503 if r.status_code == 429 else 502)
    text = r.text
    if "<!DOCTYPE" in text[:2000] or "<!ENTITY" in text:  # refuse entity tricks before parsing
        raise NewsError("Google News sent an unexpected page instead of a news feed.")
    try:
        root = ET.fromstring(text)
    except ET.ParseError:
        raise NewsError("Google News sent a feed that could not be read.")
    out = []
    for item in root.iter("item"):
        title, url = (item.findtext("title") or "").strip(), (item.findtext("link") or "").strip()
        src = item.find("source")
        publisher = (src.text or "").strip() if src is not None else ""
        if publisher and title.endswith(f" - {publisher}"):
            title = title[: -len(publisher) - 3].strip()
        if not title or not url.startswith("https://"):
            continue
        try:
            when = parsedate_to_datetime(item.findtext("pubDate") or "").astimezone(timezone.utc)
            when = when.isoformat().replace("+00:00", "Z")
        except (TypeError, ValueError):
            when = None
        out.append({"title": title[:500], "description": "", "url": url[:1000], "source": publisher,
                    "published_at": when, "date_kind": "published", "provider": "Google News RSS"})
        if len(out) >= limit * 2:  # extra room for removing duplicates
            break
    return out


def _title_key(title: str) -> str:
    return re.sub(r"[^a-z0-9 ]", "", title.lower()).strip()[:90]


def dedupe(articles: list[dict], limit: int) -> list[dict]:
    """Drop repeats of the same link or the same headline, keeping the first copy."""
    seen_url, seen_title, out = set(), set(), []
    for a in articles:
        k = _title_key(a["title"])
        if a["url"] in seen_url or k in seen_title:
            continue
        seen_url.add(a["url"])
        seen_title.add(k)
        out.append(a)
        if len(out) == limit:
            break
    return out


def _load_saved() -> dict:
    try:
        return json.loads(SAVED_FILE.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def _save(key: str, articles: list[dict]) -> None:
    """Keep the last successful real result per query, newest 60 queries."""
    data = _load_saved()
    data.pop(key, None)
    data[key] = {"saved_at": datetime.now(timezone.utc).isoformat(timespec="seconds"), "articles": articles}
    try:
        SAVED_FILE.write_text(json.dumps(dict(list(data.items())[-60:])), encoding="utf-8")
    except OSError as exc:
        log.warning("could not save news: %s", exc)


def _call(provider: str, query: str, limit: int, key: str) -> list[dict]:
    if provider == "newsapi":
        return _newsapi(query.replace(") (", ") AND ("), limit, key)
    if provider == "google_news":
        return _google(query, limit)
    return _gdelt(query, limit)


def fetch(keyword: str | None, category: str | None, provider: str, limit: int) -> dict:
    parts = []
    if keyword:
        parts.append(_clean_query(keyword))
    if category:
        parts.append(CATEGORY_QUERIES[category])
    query = " ".join(parts) or CATEGORY_QUERIES["general_retail"]
    key = os.getenv("NEWSAPI_KEY", "").strip()
    if provider == "newsapi" and not key:
        raise NewsError("NewsAPI is not configured. Add NEWSAPI_KEY to the .env file and restart.", 400)
    ck = (provider, query, limit)
    with _lock:  # one outgoing request at a time respects GDELT's limit
        hit = _cache.get(ck)
        if hit and time.time() < hit[0]:
            return {**hit[1], "cached": True}
        result = {"provider": provider, "provider_name": PROVIDER_NAMES[provider], "fallback_from": None, "notice": None}
        try:
            arts = _call(provider, query, limit, key)
            ttl = CACHE_SECONDS
        except NewsError as first:
            if first.status < 502:
                raise
            arts, ttl = None, FALLBACK_CACHE_SECONDS
            # GDELT refused or failed: switch to the keyless backup straight away.
            if provider == "gdelt":
                try:
                    arts = _google(query, limit)
                    result.update(provider="google_news", provider_name=PROVIDER_NAMES["google_news"],
                                  fallback_from="gdelt",
                                  notice=f"GDELT was unavailable ({first}) so these articles come from Google News RSS.")
                    log.info("GDELT failed (%s); used Google News RSS", first)
                except NewsError as second:
                    log.warning("GDELT and Google News both failed: %s / %s", first, second)
                    first = NewsError(f"{first} The backup also failed: {second}", 503)
            if arts is None:
                old = _load_saved().get(f"{provider}|{query}")
                if not old:
                    raise first
                return {**result, "articles": old["articles"][:limit], "cached": True,
                        "saved_at": old["saved_at"], "notice": str(first)}
        arts = dedupe(arts, limit)
        if arts:
            _save(f"{result['provider']}|{query}", arts)
            if result["fallback_from"]:
                _save(f"{provider}|{query}", arts)  # also usable if both sources fail later
        log.info("fetched %d articles from %s", len(arts), result["provider"])
        result["articles"] = arts
        _cache[ck] = (time.time() + ttl, result)
        if len(_cache) > 200:
            _cache.pop(next(iter(_cache)))
    return {**result, "cached": False}