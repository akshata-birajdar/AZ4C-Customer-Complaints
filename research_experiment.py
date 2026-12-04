
import csv
import time

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score


# 1. Load labelled reviews
with open("data/reviews.csv", encoding="utf-8", newline="") as file:
    rows = list(csv.DictReader(file))

labelled = [
    row for row in rows
    if row["theme"] and row["sentiment"]
]

texts = [row["text"] for row in labelled]
themes = [row["theme"] for row in labelled]
sentiments = [row["sentiment"] for row in labelled]

print("Total labelled reviews:", len(texts))


# 2. Split data into training and testing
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

print("Training reviews:", len(X_train))
print("Testing reviews:", len(X_test))


# 3. Build two machine learning models
def create_model():
    return Pipeline([
        ("tfidf", TfidfVectorizer(
            lowercase=True,
            ngram_range=(1, 2),
            sublinear_tf=True
        )),
        ("classifier", LogisticRegression(
            max_iter=1000,
            class_weight="balanced"
        ))
    ])


theme_model = create_model()
sentiment_model = create_model()


# 4. Train models
start = time.perf_counter()

theme_model.fit(X_train, theme_train)
sentiment_model.fit(X_train, sentiment_train)

training_time = time.perf_counter() - start


# 5. Predict unseen reviews
start = time.perf_counter()

theme_predictions = theme_model.predict(X_test)
sentiment_predictions = sentiment_model.predict(X_test)

prediction_time = time.perf_counter() - start


# 6. Calculate accuracy
print("\n========== MACHINE LEARNING RESULTS ==========")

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


# 7. Calculate local processing time
seconds_per_1000 = prediction_time / len(X_test) * 1000

print("\n========== COST ESTIMATE ==========")
print("Training time:", round(training_time, 4), "seconds")
print("Prediction time:", round(prediction_time, 4), "seconds")
print("Estimated inference time per 1000 reviews:",
      round(seconds_per_1000, 4), "seconds")
print("External API cost: ₹0 (local model)")


# 8. Display sample predictions
print("\n========== SAMPLE PREDICTIONS ==========")

for i in range(min(10, len(X_test))):
    print("\nReview:", X_test[i])
    print("Actual theme:", theme_test[i])
    print("Predicted theme:", theme_predictions[i])
    print("Actual sentiment:", sentiment_test[i])
    print("Predicted sentiment:", sentiment_predictions[i])
