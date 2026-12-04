
import csv
from collections import Counter
from pathlib import Path

# Load the generated dataset
file_path = Path("data/reviews.csv")

with open(file_path, "r", encoding="utf-8", newline="") as file:
    reviews = list(csv.DictReader(file))

print("\n========== DATASET OVERVIEW ==========")

# Total reviews
print("Total reviews:", len(reviews))

# Columns
print("Columns:", list(reviews[0].keys()))

# Labelled and unlabelled reviews
labelled = [
    row for row in reviews
    if row["theme"] and row["sentiment"]
]

unlabelled = [
    row for row in reviews
    if not row["theme"] or not row["sentiment"]
]

print("Labelled reviews:", len(labelled))
print("Unlabelled reviews:", len(unlabelled))

# Theme distribution
print("\n========== THEME DISTRIBUTION ==========")

theme_counts = Counter(row["theme"] for row in labelled)

for theme, count in theme_counts.most_common():
    print(f"{theme}: {count}")

# Sentiment distribution
print("\n========== SENTIMENT DISTRIBUTION ==========")

sentiment_counts = Counter(
    row["sentiment"] for row in labelled
)

for sentiment, count in sentiment_counts.most_common():
    print(f"{sentiment}: {count}")

# Weekly distribution
print("\n========== WEEKLY DISTRIBUTION ==========")

week_counts = Counter(row["date"][:7] for row in reviews)

for month, count in sorted(week_counts.items()):
    print(f"{month}: {count} reviews")

# Sample reviews
print("\n========== SAMPLE REVIEWS ==========")

for row in reviews[:10]:
    print({
        "text": row["text"],
        "theme": row["theme"],
        "sentiment": row["sentiment"]
    })

print("\n========== EDA COMPLETED ==========")
