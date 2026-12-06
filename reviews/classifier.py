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
        try:
            return joblib.load(MODEL_FILE)
        except Exception as error:
            raise RuntimeError(
                f"Could not load the saved model {MODEL_FILE}: {error}. "
                "It was probably saved with a different scikit-learn version. "
                "Run `python data/generate.py --me your.email@example.com` "
                "or re-create it with `python train_model.py`."
            ) from error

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


def _clean_label(value, allowed):
    """Tidy a saved label (trim spaces, lower case). Return None if it is not an allowed label."""
    if not isinstance(value, str):
        return None
    value = value.strip().lower()
    return value if value in allowed else None


def _parse_date(value):
    """Read 'YYYY-MM-DD'. Text after the date, such as a time, is ignored. Return None if unreadable."""
    try:
        return date.fromisoformat(str(value).strip()[:10])
    except ValueError:
        return None


def weekly_report(reviews: list[dict], week_start: str) -> list[dict]:
    """Return the top three negative complaint themes for a week.

    The week is seven days, starting on week_start. A saved label is used only
    when both theme and sentiment are valid after tidying; otherwise the model
    predicts both. Reviews with no readable date or no text are skipped.
    """
    start = _parse_date(week_start)
    if start is None:
        raise ValueError(f"week_start must look like YYYY-MM-DD, got {week_start!r}")
    end = start + timedelta(days=6)

    # Select reviews in the seven-day period, with tidied saved labels.
    selected = []

    for index, review in enumerate(reviews):
        review_date = _parse_date(review.get("date"))
        text = review.get("text")

        if review_date is None or not isinstance(text, str) or not text.strip():
            continue

        if start <= review_date <= end:
            theme = _clean_label(review.get("theme"), THEMES)
            sentiment = _clean_label(review.get("sentiment"), SENTIMENTS)
            selected.append((index, text, review_date, theme, sentiment))

    # Reviews without two valid saved labels go to the model.
    missing = [item for item in selected if item[3] is None or item[4] is None]
    predictions = classify([item[1] for item in missing]) if missing else []
    prediction_by_index = {
        item[0]: prediction for item, prediction in zip(missing, predictions)
    }

    grouped = {}

    for index, text, review_date, theme, sentiment in selected:
        if theme is None or sentiment is None:
            prediction = prediction_by_index[index]
            theme = prediction["theme"]
            sentiment = prediction["sentiment"]

        # Count only negative complaints, and ignore the "other" theme.
        if sentiment != "negative" or theme == "other":
            continue

        order = (review_date, index)

        if theme not in grouped:
            grouped[theme] = {"count": 0, "example": text, "earliest": order}

        grouped[theme]["count"] += 1

        # Keep the earliest review as the example.
        if order < grouped[theme]["earliest"]:
            grouped[theme]["earliest"] = order
            grouped[theme]["example"] = text

    # Highest count first; ties are sorted alphabetically by theme.
    ranked = sorted(grouped.items(), key=lambda item: (-item[1]["count"], item[0]))

    return [
        {"theme": theme, "count": details["count"], "example": details["example"]}
        for theme, details in ranked[:3]
    ]