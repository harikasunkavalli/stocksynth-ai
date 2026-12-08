"""Text cleaning, keywords and sentiment. No network access and no large models."""
from __future__ import annotations

import html
import re
from collections import Counter
from functools import lru_cache

from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

_TAG = re.compile(r"<(script|style)\b.*?</\1>|<[^>]+>", re.I | re.S)
_URL = re.compile(r"https?://\S+|www\.\S+", re.I)
_SPACE = re.compile(r"\s+")
_WORD = re.compile(r"[a-z][a-z'\-]{2,}")
_SENT = re.compile(r"(?<=[.!?])\s+")
_STOP = set(ENGLISH_STOP_WORDS) | {"said", "says", "say", "will", "new", "year", "years", "week",
                                   "month", "according", "reported", "told", "mr", "ms", "also"}


def clean_text(text: str | None) -> str:
    text = html.unescape(text or "")
    text = _TAG.sub(" ", text)
    text = _URL.sub(" ", text)
    return _SPACE.sub(" ", text).strip()


def keywords(headline: str, body: str = "", top: int = 10) -> list[dict]:
    """Frequency keywords; headline words count three times."""
    counts: Counter[str] = Counter()
    for text, weight in ((headline, 3), (body, 1)):
        words = [w.strip("'-") for w in _WORD.findall(text.lower())]
        keep = [w for w in words if w not in _STOP and len(w) > 2]
        for w in keep:
            counts[w] += weight
        for a, b in zip(words, words[1:]):
            if a not in _STOP and b not in _STOP:
                counts[f"{a} {b}"] += weight
    # A two-word phrase replaces its own words only when it is as frequent as they are.
    ranked = sorted(counts.items(), key=lambda kv: (-kv[1], -len(kv[0])))
    out: list[dict] = []
    for term, n in ranked:
        # Skip terms that share a word with a stronger one already chosen.
        if any(set(term.split()) & set(o["term"].split()) for o in out):
            continue
        out.append({"term": term, "score": n})
        if len(out) == top:
            break
    return out


@lru_cache(maxsize=1)
def _vader() -> SentimentIntensityAnalyzer:
    return SentimentIntensityAnalyzer()


def sentiment(headline: str, body: str = "") -> dict:
    """VADER compound score: headline 50%, mean of the body's sentences 50%."""
    head = _vader().polarity_scores(headline)["compound"]
    sents = [s for s in _SENT.split(body) if s.strip()][:60]
    if sents:
        mean = sum(_vader().polarity_scores(s)["compound"] for s in sents) / len(sents)
        score = 0.5 * head + 0.5 * mean
    else:
        score = head
    label = "Positive" if score >= 0.05 else "Negative" if score <= -0.05 else "Neutral"
    return {"label": label, "score": round(score, 4), "method": "VADER"}
