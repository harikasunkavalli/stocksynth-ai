"""News text -> sentiment, topic, categories, numeric features and a demand SCENARIO."""
from __future__ import annotations

from app.services import artifacts
from app.services.news_rules import (DIRECT_EFFECT, INTENSE, RELIEF, TOPIC_EFFECTS, TOPICS,
                                     WEAKNESS, combine_topics, matched_categories, topic_hits)
from app.services.text_features import clean_text, keywords, sentiment
from training.preprocess import CENSUS_CATEGORIES

LOW_CONFIDENCE = 0.35
STABLE_BELOW = 0.10  # share of a category's typical unexplained monthly movement
DISCLAIMER = ("Estimated news-impact scenario, not a validated sales prediction. No dataset used here "
              "pairs news with sales, so the direction and size come from stated assumptions.")
CONFIDENCE_NOTE = ("Topic confidence is the classifier's own probability. It is not the chance that the "
                   "demand scenario comes true.")


def classify(text: str) -> dict:
    saved = artifacts.topic_model()
    model, hits = saved["model"], topic_hits(text)
    p = combine_topics(model.classes_, model.predict_proba([text])[0], hits, saved["weight"])
    ranked = sorted(zip(model.classes_, p), key=lambda kv: -kv[1])
    return {"code": ranked[0][0], "label": TOPICS[ranked[0][0]], "confidence": round(float(ranked[0][1]), 4),
            "low_confidence": bool(ranked[0][1] < LOW_CONFIDENCE),
            "event_words": hits.get(ranked[0][0], []),
            "alternatives": [{"label": TOPICS[c], "probability": round(float(v), 4)} for c, v in ranked[1:4]]}


def event_flags(text: str) -> dict:
    return {"relief": bool(RELIEF.search(text)), "weakness": bool(WEAKNESS.search(text)),
            "intense": bool(INTENSE.search(text))}


def impacts(topic: dict, sent: dict, flags: dict, matched: dict[str, list[str]],
            sigma: dict[str, float]) -> list[dict]:
    # An uncertain topic must not decide anything: only categories the story names remain.
    unsure = topic["low_confidence"]
    code = "general_retail" if unsure else topic["code"]
    table = TOPIC_EFFECTS[code]
    out = []
    for cat, name in CENSUS_CATEGORIES.items():
        hits = matched.get(cat, [])
        if hits:
            base = table.get(cat, 0.0)
            why = f"Story mentions {', '.join(hits[:4])}"
            if code in DIRECT_EFFECT:
                base = DIRECT_EFFECT[code]
            elif base == 0.0:
                base = 0.4 * sent["score"]
                why += "; direction follows the story's sentiment"
            relevance = 1.0
        elif cat in table:
            base, relevance = table[cat], 0.5
            why = f"Usual assumption for {topic['label'].lower()}"
        else:
            continue
        flipped = (flags["relief"] and code in {"inflation", "economy", "weather", "supply_chain", "transport"}) \
            or (flags["weakness"] and code in {"festival", "product_launch", "consumer_trend"})
        if flipped:
            base = -0.6 * base
            why += "; reversed because the wording describes easing or weakness"
        strength = base * relevance * (1.25 if flags["intense"] else 1.0) * (0.8 + 0.4 * abs(sent["score"]))
        strength *= min(1.0, 0.4 + topic["confidence"])  # shrink when the topic is uncertain
        pct = 100 * strength * sigma[cat]
        direction = "Stable" if abs(strength) < STABLE_BELOW else "Increase" if strength > 0 else "Decrease"
        out.append({"code": cat, "category": name, "direction": direction,
                    "impact_pct": round(pct, 2),
                    "range_pct": sorted([round(0.5 * pct, 2), round(1.5 * pct, 2)]),
                    "relevance": "direct" if hits else "topic", "matched_terms": hits,
                    "typical_monthly_variation_pct": round(100 * sigma[cat], 2), "reason": why + "."})
    return sorted(out, key=lambda r: (r["relevance"] != "direct", -abs(r["impact_pct"])))


def overall(rows: list[dict]) -> str:
    if not rows:
        return "Unclear"
    use = [r for r in rows if r["relevance"] == "direct"] or rows
    dirs = {r["direction"] for r in use} - {"Stable"}
    return "Stable" if not dirs else dirs.pop() if len(dirs) == 1 else "Mixed"


def analyze(headline: str, article: str) -> dict:
    head, body = clean_text(headline), clean_text(article)
    if not head:  # article only: use its opening as the headline
        head = body.split(". ")[0][:300]
    text = f"{head}. {body}".strip()
    if len(text) < 10:
        raise ValueError("No readable text is left after removing HTML and links.")
    # The classifier was trained on headlines, so it reads the headline and the opening only.
    topic = classify(f"{head}. {body[:400]}")
    sent, flags = sentiment(head, body), event_flags(text)
    matched = matched_categories(text)
    rows = impacts(topic, sent, flags, matched, artifacts.forecaster_info()["monthly"]["residual_sigma"])
    result = overall(rows)
    features = {"sentiment_score": sent["score"], "topic_confidence": topic["confidence"],
                "words": len(text.split()), "direct_category_matches": len(matched),
                **{f"event_{k}": int(v) for k, v in flags.items()},
                **{f"topic_{c}": int(c == topic["code"]) for c in TOPICS}}
    lines = [f"The topic model read this as {topic['label'].lower()} with {topic['confidence']:.0%} confidence"
             + (", which is low, so treat the scenario with extra caution." if topic["low_confidence"] else "."),
             f"VADER scored the sentiment {sent['label'].lower()} ({sent['score']:+.2f})."]
    if rows:
        top = rows[0]
        lines.append(f"Most affected under the assumptions: {top['category']} "
                     f"({top['direction'].lower()}, {top['impact_pct']:+.1f}%). {top['reason']}")
        lines.append("Sizes are scaled by how much each category's real Census sales vary beyond the forecast.")
    else:
        lines.append("No retail category was mentioned, and the topic is uncertain or has no default effect, "
                     "so no impact is estimated.")
    return {"headline": head, "sentiment": sent, "topic": topic, "keywords": keywords(head, body),
            "event_flags": flags, "features": features, "affected_categories": rows,
            "overall_direction": result, "explanation": lines,
            "disclaimer": DISCLAIMER, "confidence_note": CONFIDENCE_NOTE}
