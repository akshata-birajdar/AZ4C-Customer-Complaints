
import csv
import re
import time

from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score


# 3. Define keyword patterns for each theme
THEME_RULES = {
    "late_delivery": [
        "late", "delay", "delayed", "waiting",
        "waited", "90 mins", "too long"
    ],
    "cold_food": [
        "cold", "thanda", "thandi", "thande",
        "ice cold", "microwave"
    ],
    "wrong_item": [
        "wrong item", "wrong order", "missing",
        "forgot", "instead of", "no onion",
        "asked for no"
    ],
    "rude_staff": [
        "rude", "shouted", "unfriendly",
        "refused", "behaved badly"
    ],
    "price": [
        "expensive", "price", "costly", "overpriced",
        "delivery charge", "packing charge",
        "too much", "itna paisa", "rs "
    ],
    "app_issue": [
        "app", "payment", "refund", "crashed",
        "crash", "coupon", "login", "failed"
    ]
}


NEGATIVE_WORDS = [
    "worst", "bad", "bekaar", "bakwas", "terrible",
    "disappointed", "uninstalling", "never ordering",
    "not good", "cold", "rude", "late", "angry",
    "😡", "😞", "🤬", "😤"
]

POSITIVE_WORDS = [
    "amazing", "excellent", "tasty", "delicious",
    "recommended", "good", "great", "badhiya",
    "awesome", "love", "loved", "😋", "🔥"
]

NEUTRAL_WORDS = [
    "average", "alright", "okay", " ok ",
    "chalega", "fine", "🤷", "😐"
]


def contains_keyword(text, keywords):
    return any(keyword in text for keyword in keywords)


def predict_theme(text):
    text = text.lower()

    # Find the earliest matching theme keyword.
    matches = []

    for theme, keywords in THEME_RULES.items():
        for keyword in keywords:
            position = text.find(keyword)

            if position >= 0:
                matches.append((position, theme))
                
    if not matches:
        return "other"

    matches.sort(key=lambda item: item[0])
    return matches[0][1]


def predict_sentiment(text):
    text = " " + text.lower() + " "

    negative = contains_keyword(text, NEGATIVE_WORDS)
    positive = contains_keyword(text, POSITIVE_WORDS)

    # Basic sarcasm handling
    sarcasm = (
        "only" in text and negative
        or "thanks a lot" in text and negative
    )

    if sarcasm:
        return "negative"

    if negative and not positive:
        return "negative"

    if positive and not negative:
        return "positive"

    if negative and positive:
        return "negative"

    if contains_keyword(text, NEUTRAL_WORDS):
        return "neutral"

    return "neutral"



def main():
    """Evaluate the keyword rules on the same 450/150 split as the ML model."""
    # 1. Load the same labelled dataset
    with open("data/reviews.csv", encoding="utf-8", newline="") as file:
        rows = list(csv.DictReader(file))

    labelled = [
        row for row in rows
        if row["theme"] and row["sentiment"]
    ]

    texts = [row["text"] for row in labelled]
    themes = [row["theme"] for row in labelled]
    sentiments = [row["sentiment"] for row in labelled]


    # 2. Use exactly the same train/test split
    (
        X_train, X_test,
        theme_train, theme_test,
        sentiment_train, sentiment_test
    ) = train_test_split(
        texts,
        themes,
        sentiments,
        test_size=0.25,
        random_state=42,
        stratify=themes
    )


    # 4. Predict the test reviews
    start = time.perf_counter()

    theme_predictions = [
        predict_theme(text) for text in X_test
    ]

    sentiment_predictions = [
        predict_sentiment(text) for text in X_test
    ]

    prediction_time = time.perf_counter() - start


    # 5. Evaluate the keyword baseline
    print("\n========== KEYWORD BASELINE RESULTS ==========")

    print(
        "Theme accuracy:",
        round(accuracy_score(theme_test, theme_predictions), 4)
    )

    print(
        "Theme macro F1:",
        round(f1_score(theme_test, theme_predictions, average="macro"), 4)
    )

    print(
        "Sentiment accuracy:",
        round(accuracy_score(sentiment_test, sentiment_predictions), 4)
    )

    print(
        "Sentiment macro F1:",
        round(f1_score(sentiment_test, sentiment_predictions, average="macro"), 4)
    )

    print("\n========== COST ESTIMATE ==========")

    print("Training time: 0 seconds")
    print("Prediction time:", round(prediction_time, 4), "seconds")
    print(
        "Time per 1000 reviews:",
        round(prediction_time / len(X_test) * 1000, 4),
        "seconds"
    )
    print("External API cost: ₹0")


    # 6. Display errors for analysis
    print("\n========== INCORRECT THEME PREDICTIONS ==========")

    for text, actual, predicted in zip(
        X_test, theme_test, theme_predictions
    ):
        if actual != predicted:
            print("\nReview:", text)
            print("Actual:", actual)
            print("Predicted:", predicted)

    print("\n========== EXPERIMENT COMPLETED ==========")


if __name__ == "__main__":
    main()
