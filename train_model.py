"""Save the trained theme and sentiment models to models/classifier.joblib.

`reviews.classify` trains from data/reviews.csv when that file exists. The
saved copy is only a fallback for machines where the CSV is missing.
Re-run this script whenever the labelled data or the model settings change.
"""

from pathlib import Path

import joblib

from reviews.classifier import MODEL_FILE, load_reviews, train_models


def main() -> None:
    models = train_models(load_reviews())
    Path(MODEL_FILE).parent.mkdir(exist_ok=True)
    joblib.dump(models, MODEL_FILE, compress=3)
    print(f"Saved models to {MODEL_FILE}")


if __name__ == "__main__":
    main()
