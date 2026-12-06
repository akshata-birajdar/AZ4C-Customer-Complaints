
"""Theme and sentiment for TiffinRocket reviews, and the weekly report.

Write `classify` and `weekly_report` so they do exactly what their docstrings say.
"""

from __future__ import annotations

import csv
from pathlib import Path
from functools import lru_cache
from datetime import date, timedelta

import joblib
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression


THEMES = (
    "late_delivery",
    "cold_food",
    "wrong_item",
    "rude_staff",
    "price",
    "app_issue",
    "other"
)

SENTIMENTS = ("positive", "negative", "neutral")

DATA = Path(__file__).resolve().parents[1] / "data" / "reviews.csv"

# A pre-trained copy of the two models, used only if reviews.csv is missing.
# Create it with `python train_model.py`.
MODEL_FILE = Path(__file__).resolve().parents[1] / "models" / "classifier.joblib"


def load_reviews(path: str | Path = DATA) -> list[dict]:
    """Load every review from reviews.csv."""
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def build_pipeline() -> Pipeline:
    """TF-IDF on words and on characters, then logistic regression.

    Word features learn the usual vocabulary ("late", "cold", "rude").
    Character n-grams (2 to 5 letters inside words) also give partial
    credit to typos and spelling variants such as "thanda", "thandaa",
    "dinnr", which plain word features treat as unrelated tokens.
    """
    features = FeatureUnion([
        ("words", TfidfVectorizer(
            lowercase=True,
            ngram_range=(1, 2),
            sublinear_tf=True,
        )),
        ("chars", TfidfVectorizer(
            lowercase=True,
            analyzer="char_wb",
            ngram_range=(2, 5),
            sublinear_tf=True,
        )),
    ])
    return Pipeline([
        ("features", features),
        ("classifier", LogisticRegression(
            C=5,
            max_iter=2000,
            class_weight="balanced",
        )),
    ])


def labelled_rows(rows: list[dict]) -> list[dict]:
    """Keep only reviews that have both a valid theme and a valid sentiment."""
    return [
        row for row in rows
        if row["theme"] in THEMES and row["sentiment"] in SENTIMENTS
    ]


def train_models(rows: list[dict]):
    """Fit one theme model and one sentiment model on the labelled rows."""
    labelled = labelled_rows(rows)

    if not labelled:
        raise ValueError(
            "No labelled reviews found. Generate data/reviews.csv first."
        )

    texts = [row["text"] for row in labelled]

    theme_model = build_pipeline().fit(texts, [r["theme"] for r in labelled])
    sentiment_model = build_pipeline().fit(
        texts, [r["sentiment"] for r in labelled]
    )
    return theme_model, sentiment_model


@lru_cache(maxsize=1)
def _get_models():
    """Train (or load) the theme and sentiment models, once per process."""
    if DATA.exists():
        return train_models(load_reviews())

    if MODEL_FILE.exists():
        return joblib.load(MODEL_FILE)

    raise FileNotFoundError(
        f"{DATA} not found and no saved model at {MODEL_FILE}. "
        "Run: python data/generate.py --me your.email@example.com"
    )


def classify(texts: list[str]) -> list[dict]:
    """Predict theme and sentiment for each review."""

    if not texts:
        return []

    theme_model, sentiment_model = _get_models()

    theme_predictions = theme_model.predict(texts)
    sentiment_predictions = sentiment_model.predict(texts)

    results = []

    for theme, sentiment in zip(
        theme_predictions,
        sentiment_predictions
    ):
        results.append({
            "theme": str(theme),
            "sentiment": str(sentiment)
        })

    return results


def weekly_report(reviews: list[dict], week_start: str) -> list[dict]:
    """Return the top three negative complaint themes for a week."""

    start = date.fromisoformat(week_start)
    end = start + timedelta(days=6)

    # Select reviews belonging to the requested seven-day period.
    selected = []

    for index, review in enumerate(reviews):
        review_date = date.fromisoformat(review["date"])

        if start <= review_date <= end:
            selected.append((index, review, review_date))

    # Find reviews that do not already have both labels.
    missing = [
        (index, review, review_date)
        for index, review, review_date in selected
        if not (review.get("theme") and review.get("sentiment"))
    ]

    # Classify only reviews with missing labels.
    predictions = classify([
        review["text"]
        for _, review, _ in missing
    ])

    # Match each prediction to its original review.
    prediction_by_index = {
        index: prediction
        for (index, _, _), prediction in zip(missing, predictions)
    }

    grouped = {}

    for index, review, review_date in selected:

        # Use existing labels when both are available.
        if review.get("theme") and review.get("sentiment"):
            theme = review["theme"]
            sentiment = review["sentiment"]

        # Otherwise, use the model's predictions.
        else:
            prediction = prediction_by_index[index]
            theme = prediction["theme"]
            sentiment = prediction["sentiment"]

        # Count only negative complaints.
        # Ignore the "other" theme.
        if sentiment != "negative" or theme == "other":
            continue

        if theme not in grouped:
            grouped[theme] = {
                "count": 0,
                "example": review["text"],
                "earliest": (review_date, index)
            }

        grouped[theme]["count"] += 1

        # Keep the earliest review as the example.
        current_order = (review_date, index)

        if current_order < grouped[theme]["earliest"]:
            grouped[theme]["earliest"] = current_order
            grouped[theme]["example"] = review["text"]

    # Sort by count (highest first).
    # If counts are equal, sort alphabetically by theme.
    ranked = sorted(
        grouped.items(),
        key=lambda item: (-item[1]["count"], item[0])
    )

    # Return only the top three themes.
    return [
        {
            "theme": theme,
            "count": details["count"],
            "example": details["example"]
        }
        for theme, details in ranked[:3]
    ]
