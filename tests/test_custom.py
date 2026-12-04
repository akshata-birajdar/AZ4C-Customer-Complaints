"""Extra tests for the complaint classifier and the weekly report.

These sit beside the starter tests in test_sample.py. They do not replace them.
"""

from reviews import SENTIMENTS, THEMES, classify, weekly_report


def test_classify_empty_input():
    """No reviews in, no labels out.

    An empty list should come back as an empty list, without an error.
    """
    assert classify([]) == []


def test_classify_hinglish_complaints():
    """Hinglish complaints still get one valid label each.

    "bahut mehenga hai" means the order was too expensive.
    "rider ne badtameezi ki" means the rider was rude.
    Informal Hindi-English can be easy to misread, so the test checks that
    each result is a real theme and a real sentiment, and does not demand
    one exact pair.
    """
    texts = ["bahut mehenga hai", "rider ne badtameezi ki"]
    got = classify(texts)

    assert len(got) == len(texts)
    for item in got:
        assert item["theme"] in THEMES
        assert item["sentiment"] in SENTIMENTS


def test_classify_sarcasm():
    """A sarcastic review still returns one valid theme and one valid sentiment.

    "great, only 90 minutes late" opens with praise, then names a long delay.
    That mix can look positive to the model, so this test does not require
    one exact label.
    """
    got = classify(["great, only 90 minutes late"])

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


def test_classify_positive_and_neutral_reviews():
    """Praise and a middling review each get one valid label.

    "Loved the biryani" is praise. "average taste will see next time" is
    neither strong praise nor a complaint. Short lines are easy to misread,
    so the exact sentiment is not locked here.
    """
    texts = ["Loved the biryani", "average taste will see next time"]
    got = classify(texts)

    assert len(got) == len(texts)
    for item in got:
        assert item["theme"] in THEMES
        assert item["sentiment"] in SENTIMENTS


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
