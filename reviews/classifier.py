
"""Theme and sentiment for TiffinRocket reviews, and the weekly report.

Write `classify` and `weekly_report` so they do exactly what their docstrings say.
"""

from __future__ import annotations

import csv
from pathlib import Path
from functools import lru_cache
from datetime import date, timedelta

from sklearn.pipeline import Pipeline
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


def load_reviews(path: str | Path = DATA) -> list[dict]:
    """Load every review from reviews.csv."""
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


@lru_cache(maxsize=1)
def _get_models():
    """Train and cache theme and sentiment models."""

    rows = load_reviews()

    # Keep only reviews that have both valid labels.
    labelled = [
        row for row in rows
        if row["theme"] in THEMES
        and row["sentiment"] in SENTIMENTS
    ]

    if not labelled:
        raise ValueError(
            "No labelled reviews found. Generate data/reviews.csv first."
        )

    texts = [row["text"] for row in labelled]
    themes = [row["theme"] for row in labelled]
    sentiments = [row["sentiment"] for row in labelled]

    # Create a TF-IDF + Logistic Regression pipeline.
    def create_model():
        return Pipeline([
            (
                "tfidf",
                TfidfVectorizer(
                    lowercase=True,
                    ngram_range=(1, 2),
                    sublinear_tf=True
                )
            ),
            (
                "classifier",
                LogisticRegression(
                    max_iter=1000,
                    class_weight="balanced"
                )
            )
        ])

    # Train separate models for theme and sentiment.
    theme_model = create_model()
    sentiment_model = create_model()

    theme_model.fit(texts, themes)
    sentiment_model.fit(texts, sentiments)

    return theme_model, sentiment_model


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
