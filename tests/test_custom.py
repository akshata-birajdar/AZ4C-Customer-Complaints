"""Extra tests for the complaint classifier and the weekly report.

These sit beside the starter tests in test_sample.py. They do not replace them.
"""

import pytest

from reviews import SENTIMENTS, THEMES, classify, weekly_report


def test_classify_empty_input():
    """No reviews in, no labels out.

    An empty list should come back as an empty list, without an error.
    """
    assert classify([]) == []


@pytest.mark.parametrize(
    ("text", "theme", "sentiment"),
    [
        ("rider ne badtameezi ki", "rude_staff", "negative"),
        ("khana bilkul thanda tha", "cold_food", "negative"),
        ("bahut mehenga hai", "price", "negative"),
        ("great, only 90 minutes late", "late_delivery", "negative"),
        ("Loved the biryani", "other", "positive"),
        ("average taste will see next time", "other", "neutral"),
    ],
)
def test_classify_known_phrases(text, theme, sentiment):
    """Each phrase has one expected theme and one expected sentiment.

    "rider ne badtameezi ki" means the rider was rude.
    "khana bilkul thanda tha" means the food was completely cold.
    "bahut mehenga hai" means the order was too expensive.
    "great, only 90 minutes late" starts with praise, but the customer
    means the order was late, so the sentiment is negative.
    "Loved the biryani" is praise, so the theme is other and the
    sentiment is positive. "average taste will see next time" is neither
    praise nor a complaint, so it is other and neutral.
    """
    assert classify([text]) == [{"theme": theme, "sentiment": sentiment}]


def test_classify_very_short_review_is_a_valid_label():
    """A very short review such as "ok" still returns one real label pair.

    There is not enough text to demand one exact theme or sentiment.
    The result only has to be a theme from the list and a sentiment
    from the list.
    """
    got = classify(["ok"])

    assert len(got) == 1
    assert got[0]["theme"] in THEMES
    assert got[0]["sentiment"] in SENTIMENTS


def test_classify_two_problems_picks_one_main_complaint():
    """A review that names two problems still has one main complaint.

    The sentence mentions cold food and a rude rider. classify() must return
    one theme, not both. Either of those two themes is accepted, because they
    are the two problems in the text. The wording is a complaint, so the
    sentiment is negative.
    """
    got = classify(["food was cold and the rider was rude"])

    assert len(got) == 1
    assert got[0]["theme"] in {"cold_food", "rude_staff"}
    assert got[0]["sentiment"] == "negative"


def test_weekly_report_ignores_positive_and_neutral_reviews():
    """The weekly report lists negative complaints only.

    Positive and neutral reviews stay out of the report, even when they
    already have a theme filled in.
    """
    reviews = [
        {"date": "2026-10-05", "text": "worth every rupee", "theme": "price", "sentiment": "positive"},
        {"date": "2026-10-05", "text": "price felt normal", "theme": "price", "sentiment": "neutral"},
        {"date": "2026-10-06", "text": "dal was cold", "theme": "cold_food", "sentiment": "negative"},
        {"date": "2026-10-07", "text": "rider was so polite", "theme": "rude_staff", "sentiment": "positive"},
        {"date": "2026-10-08", "text": "arrived whenever", "theme": "late_delivery", "sentiment": "neutral"},
    ]

    assert weekly_report(reviews, "2026-10-05") == [
        {"theme": "cold_food", "count": 1, "example": "dal was cold"},
    ]


def test_weekly_report_sorts_tied_themes_alphabetically():
    """When two themes have the same count, alphabetical order breaks the tie.

    app_issue and wrong_item both have 2 complaints. app_issue is listed
    first because the name comes earlier in the alphabet, even though
    wrong_item appears first in the input.

    cold_food, price, and rude_staff each have 1 complaint. Only three rows
    are returned, so cold_food takes the last place and the other two drop off.
    """
    reviews = [
        {"date": "2026-10-05", "text": "wrong a", "theme": "wrong_item", "sentiment": "negative"},
        {"date": "2026-10-06", "text": "wrong b", "theme": "wrong_item", "sentiment": "negative"},
        {"date": "2026-10-07", "text": "app a", "theme": "app_issue", "sentiment": "negative"},
        {"date": "2026-10-08", "text": "app b", "theme": "app_issue", "sentiment": "negative"},
        {"date": "2026-10-09", "text": "rude", "theme": "rude_staff", "sentiment": "negative"},
        {"date": "2026-10-10", "text": "cold", "theme": "cold_food", "sentiment": "negative"},
        {"date": "2026-10-11", "text": "pricey", "theme": "price", "sentiment": "negative"},
    ]

    assert weekly_report(reviews, "2026-10-05") == [
        {"theme": "app_issue", "count": 2, "example": "app a"},
        {"theme": "wrong_item", "count": 2, "example": "wrong a"},
        {"theme": "cold_food", "count": 1, "example": "cold"},
    ]


def test_weekly_report_keeps_the_earliest_example():
    """The example for a theme is the earliest matching review.

    Earliest means the oldest date. If two reviews share that date, the one
    that appears first in the list is kept. A later date does not win just
    because it was written earlier in the list.
    """
    reviews = [
        {
            "date": "2026-10-07",
            "text": "listed first, but a later day",
            "theme": "late_delivery",
            "sentiment": "negative",
        },
        {
            "date": "2026-10-05",
            "text": "earliest day, second in the list",
            "theme": "late_delivery",
            "sentiment": "negative",
        },
        {
            "date": "2026-10-05",
            "text": "same earliest day, third in the list",
            "theme": "late_delivery",
            "sentiment": "negative",
        },
    ]

    assert weekly_report(reviews, "2026-10-05") == [
        {
            "theme": "late_delivery",
            "count": 3,
            "example": "earliest day, second in the list",
        },
    ]


def test_weekly_report_ignores_reviews_outside_the_seven_days():
    """Only the seven days from week_start are counted.

    5 October is the first day and 11 October is the seventh day, so both count.
    4 October is the day before and 12 October is the day after, so both are left out.
    """
    reviews = [
        {"date": "2026-10-04", "text": "day before", "theme": "price", "sentiment": "negative"},
        {"date": "2026-10-05", "text": "first day", "theme": "cold_food", "sentiment": "negative"},
        {"date": "2026-10-11", "text": "seventh day", "theme": "rude_staff", "sentiment": "negative"},
        {"date": "2026-10-12", "text": "day after", "theme": "price", "sentiment": "negative"},
    ]

    assert weekly_report(reviews, "2026-10-05") == [
        {"theme": "cold_food", "count": 1, "example": "first day"},
        {"theme": "rude_staff", "count": 1, "example": "seventh day"},
    ]


@pytest.mark.parametrize("theme_count", [1, 4, 6])
def test_weekly_report_returns_at_most_three_items(theme_count):
    """The report never lists more than three themes.

    One complaint stays as one row. Four or six different complaints in the
    same week still come back as at most three rows.
    """
    themes = [
        "late_delivery",
        "cold_food",
        "wrong_item",
        "rude_staff",
        "price",
        "app_issue",
    ]
    reviews = [
        {
            "date": f"2026-10-{5 + index:02d}",
            "text": theme,
            "theme": theme,
            "sentiment": "negative",
        }
        for index, theme in enumerate(themes[:theme_count])
    ]

    assert len(weekly_report(reviews, "2026-10-05")) <= 3


@pytest.mark.parametrize(
    "reviews",
    [
        [],
        [
            {"date": "2026-10-04", "text": "day before", "theme": "price", "sentiment": "negative"},
            {"date": "2026-10-12", "text": "day after", "theme": "cold_food", "sentiment": "negative"},
        ],
    ],
    ids=["no reviews", "reviews outside the week"],
)
def test_weekly_report_empty_when_no_review_is_in_the_week(reviews):
    """The report is empty when the week has no reviews to count.

    That covers a completely empty list, and a list whose reviews all fall
    on the day before the week or the day after it.
    """
    assert weekly_report(reviews, "2026-10-05") == []


def test_weekly_report_uses_existing_labels_without_reclassification(monkeypatch):
    """Saved labels are kept. Only unlabelled reviews are sent to classify().

    The first review says the biryani was ice cold, which reads like cold food,
    but its saved labels say price and negative. The report must keep price.
    The second review has no labels, so it is the only text classify() should see.
    """
    seen = []

    def spy(texts):
        seen.append(list(texts))
        return [{"theme": "cold_food", "sentiment": "negative"} for _ in texts]

    monkeypatch.setattr("reviews.classifier.classify", spy)

    reviews = [
        {
            "date": "2026-10-05",
            "text": "the biryani was ice cold",
            "theme": "price",
            "sentiment": "negative",
        },
        {"date": "2026-10-06", "text": "please look at this unlabelled one"},
    ]

    assert weekly_report(reviews, "2026-10-05") == [
        {"theme": "cold_food", "count": 1, "example": "please look at this unlabelled one"},
        {"theme": "price", "count": 1, "example": "the biryani was ice cold"},
    ]
    assert seen == [["please look at this unlabelled one"]]


@pytest.mark.parametrize(
    ("text", "theme"),
    [
        ("khana bilkul thandaa tha", "cold_food"),
        ("delivry was very latee", "late_delivery"),
    ],
)
def test_classify_handles_misspelt_words(text, theme):
    """Spelling variants still reach the right theme.

    "thandaa" and "latee" are not in the training data as written. The
    character n-gram features share letters with "thanda" and "late", so
    the model should still pick the right theme.
    """
    assert classify([text])[0]["theme"] == theme


def test_classify_falls_back_to_the_saved_model_without_the_csv(monkeypatch):
    """If data/reviews.csv is missing, models/classifier.joblib is used.

    This protects against a machine where the CSV was never generated.
    The model cache is cleared before and after, so other tests are not
    affected by the pretend-missing file.
    """
    from pathlib import Path

    from reviews import classifier

    classifier._get_models.cache_clear()
    monkeypatch.setattr(classifier, "DATA", Path("does_not_exist.csv"))

    try:
        got = classify(["the biryani was ice cold"])
    finally:
        classifier._get_models.cache_clear()

    assert got == [{"theme": "cold_food", "sentiment": "negative"}]


def test_classify_without_csv_or_saved_model_explains_what_to_do(monkeypatch):
    """With neither the CSV nor the saved model, the error says how to fix it."""
    from pathlib import Path

    from reviews import classifier

    classifier._get_models.cache_clear()
    monkeypatch.setattr(classifier, "DATA", Path("does_not_exist.csv"))
    monkeypatch.setattr(classifier, "MODEL_FILE", Path("no_model.joblib"))

    try:
        with pytest.raises(FileNotFoundError, match="generate.py"):
            classify(["anything"])
    finally:
        classifier._get_models.cache_clear()




def test_weekly_report_tidies_labels_and_dates():
    """Labels like ' Late_Delivery ' and dates with a time are accepted."""
    reviews = [
        {"date": "2026-10-05 12:30", "text": "late one", "theme": " Late_Delivery ", "sentiment": "NEGATIVE"},
    ]
    assert weekly_report(reviews, "2026-10-05") == [
        {"theme": "late_delivery", "count": 1, "example": "late one"}
    ]


def test_weekly_report_skips_reviews_it_cannot_read():
    """A missing date, a bad date or a missing text skips that review; the rest still count."""
    reviews = [
        {"text": "no date", "theme": "price", "sentiment": "negative"},
        {"date": "not a date", "text": "bad date", "theme": "price", "sentiment": "negative"},
        {"date": "2026-10-06", "theme": "price", "sentiment": "negative"},
        {"date": "2026-10-06", "text": "good one", "theme": "price", "sentiment": "negative"},
    ]
    assert weekly_report(reviews, "2026-10-05") == [
        {"theme": "price", "count": 1, "example": "good one"}
    ]


def test_weekly_report_asks_the_model_when_a_saved_label_is_invalid(monkeypatch):
    """An unknown theme such as 'tasty' is not trusted, so classify() decides both labels."""
    def fake(texts):
        return [{"theme": "cold_food", "sentiment": "negative"} for _ in texts]

    monkeypatch.setattr("reviews.classifier.classify", fake)
    reviews = [{"date": "2026-10-05", "text": "bad label", "theme": "tasty", "sentiment": "negative"}]
    assert weekly_report(reviews, "2026-10-05") == [
        {"theme": "cold_food", "count": 1, "example": "bad label"}
    ]


def test_weekly_report_rejects_a_bad_week_start():
    with pytest.raises(ValueError):
        weekly_report([], "next monday")



def test_unreadable_saved_model_gives_a_clear_error(monkeypatch, tmp_path):
    """With no CSV and a broken model file, the error says what to do."""
    from reviews import classifier as module

    broken = tmp_path / "broken.joblib"
    broken.write_text("this is not a model")
    monkeypatch.setattr(module, "DATA", tmp_path / "missing.csv")
    monkeypatch.setattr(module, "MODEL_FILE", broken)
    module._get_models.cache_clear()
    try:
        with pytest.raises(RuntimeError, match="Could not load the saved model"):
            module.classify(["late"])
    finally:
        module._get_models.cache_clear()