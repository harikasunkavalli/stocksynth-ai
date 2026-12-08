"""Phase 5 - train the news topic classifier on the small seed dataset.

Usage (from backend/):  python -m training.train_news
"""
from __future__ import annotations

import json
from datetime import datetime

import joblib
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, log_loss
from sklearn.model_selection import train_test_split
from sklearn.pipeline import FeatureUnion, Pipeline

from app.services.news_rules import TOPICS, combine_topics, topic_hits
from app.services.text_features import clean_text
from training.load_raw import BACKEND
from training.train_vae import SAVED

SEED_CSV = BACKEND / "datasets" / "news_seed" / "news_seed.csv"


def build(c: float) -> Pipeline:
    return Pipeline([
        ("tfidf", FeatureUnion([
            ("word", TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, stop_words="english")),
            ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True)),
        ])),
        ("clf", LogisticRegression(C=c, max_iter=2000)),
    ])


def main() -> None:
    df = pd.read_csv(SEED_CSV)
    if df["text"].duplicated().any():
        raise ValueError("Duplicate headlines would leak between splits")
    unknown = set(df["label"]) - set(TOPICS)
    if unknown:
        raise ValueError(f"Unknown labels: {unknown}")
    x, y = df["text"].map(clean_text), df["label"]
    x_tr, x_tmp, y_tr, y_tmp = train_test_split(x, y, test_size=0.4, stratify=y, random_state=42)
    x_va, x_te, y_va, y_te = train_test_split(x_tmp, y_tmp, test_size=0.5, stratify=y_tmp, random_state=42)

    scores = {}
    for c in (0.3, 1, 3, 10, 30):
        m = build(c).fit(x_tr, y_tr)
        scores[c] = float(log_loss(y_va, m.predict_proba(x_va), labels=m.classes_))
    best_c = min(scores, key=scores.get)
    def combined(m, texts, w):
        return np.array([combine_topics(m.classes_, p, topic_hits(t), w)
                         for p, t in zip(m.predict_proba(texts), texts)])

    first = build(best_c).fit(x_tr, y_tr)
    w_scores = {w: float(log_loss(y_va, combined(first, x_va, w), labels=first.classes_))
                for w in (0.0, 0.5, 1.0, 1.5, 2.0, 3.0)}
    weight = min(w_scores, key=w_scores.get)
    val_acc = float(accuracy_score(y_va, first.classes_[combined(first, x_va, weight).argmax(axis=1)]))
    # Choices are fixed now, so the final model may also learn from the validation headlines.
    model = build(best_c).fit(pd.concat([x_tr, x_va]), pd.concat([y_tr, y_va]))
    model_only = float(accuracy_score(y_te, model.predict(x_te)))
    probs = combined(model, x_te, weight)
    pred, conf = model.classes_[probs.argmax(axis=1)], probs.max(axis=1)
    n, acc = len(y_te), accuracy_score(y_te, pred)
    z = 1.96  # Wilson interval: the test set is small, so the range matters
    mid, half = (acc + z * z / (2 * n)) / (1 + z * z / n), \
        z * np.sqrt(acc * (1 - acc) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    labels = list(TOPICS)
    out = {
        "trained_at": datetime.now().isoformat(timespec="seconds"),
        "model": "TF-IDF (word + character) + logistic regression, combined with event words",
        "term_weight": weight, "val_log_loss_by_term_weight": {str(k): v for k, v in w_scores.items()},
        "test_accuracy_classifier_only": model_only, "test_accuracy_first_version": 0.625,
        "rows": {"total": len(df), "train": len(x_tr), "val": len(x_va), "test": n},
        "best_c": best_c, "val_log_loss_by_c": {str(k): v for k, v in scores.items()},
        "val_accuracy": val_acc,
        "test_accuracy": float(acc), "test_accuracy_95ci": [float(mid - half), float(mid + half)],
        "test_macro_f1": float(f1_score(y_te, pred, average="macro")),
        "majority_baseline": float(DummyClassifier(strategy="most_frequent").fit(x_tr, y_tr).score(x_te, y_te)),
        "mean_test_confidence": float(conf.mean()),
        "labels": labels, "confusion": confusion_matrix(y_te, pred, labels=labels).tolist(),
        "limitations": [
            "Seed headlines were written for this project and labelled by an AI assistant; they are not real news.",
            "Training and test headlines share one author, so this accuracy is optimistic for real articles.",
            f"The test set has only {n} headlines.",
            "The event-word list was written by the author of the seed headlines, after a first test result "
            "(62.5%) was seen, so this score is favourable to it.",
            "Model confidence is the classifier's probability, not proven accuracy on real news.",
        ],
    }
    SAVED.mkdir(exist_ok=True)
    joblib.dump({"model": model, "weight": weight}, SAVED / "news_topic.joblib")
    (SAVED / "news_metrics.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in out.items() if k != "confusion"}, indent=2))


if __name__ == "__main__":
    main()
