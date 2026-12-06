"""Compare ways to label reviews, using only labelled reviews as the answer key.

Methods
  A. Keywords and rules        (keyword_baseline.py, no training)
  B. TF-IDF words + LogReg     (the first model I built)
  C. TF-IDF words+chars + LogReg  (the model in reviews/classifier.py)
  D. C plus self-training on the unlabelled reviews

Two ways of measuring, both on reviews a method did not learn from:
  1. The original single split: 450 train / 150 test (random_state=42).
  2. 5-fold stratified cross-validation over all 600 labelled reviews.
     Each score is the mean over 5 test folds, with the spread shown as +-.

Self-training (D): fit C on the training fold, label the unlabelled reviews,
keep predictions with confidence >= THRESHOLD, then refit on real + pseudo
labels. The test fold is never used for any of this.

Run:  python research_experiment.py
"""

import time

import numpy as np
from sklearn.base import clone
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline

import keyword_baseline
from reviews.classifier import build_pipeline, labelled_rows, load_reviews

THRESHOLD = 0.80
SEED = 42


def words_only_pipeline():
    return Pipeline([
        ("tfidf", TfidfVectorizer(lowercase=True, ngram_range=(1, 2), sublinear_tf=True)),
        ("classifier", LogisticRegression(max_iter=1000, class_weight="balanced")),
    ])


def fit_predict_plain(make, X_train, y_train, X_test, **_):
    return make().fit(X_train, y_train).predict(X_test)


def fit_predict_self_train(make, X_train, y_train, X_test, unlabelled=()):
    model = make().fit(X_train, y_train)
    proba = model.predict_proba(list(unlabelled))
    keep = proba.max(axis=1) >= THRESHOLD
    extra_X = [t for t, k in zip(unlabelled, keep) if k]
    extra_y = model.classes_[proba.argmax(axis=1)][keep]
    again = make().fit(list(X_train) + extra_X, list(y_train) + list(extra_y))
    fit_predict_self_train.last_kept = int(keep.sum())
    return again.predict(X_test)


def keyword_predict(label):
    fn = keyword_baseline.predict_theme if label == "theme" else keyword_baseline.predict_sentiment
    return lambda make, X_train, y_train, X_test, **_: [fn(t) for t in X_test]


def score(y_true, y_pred):
    return (accuracy_score(y_true, y_pred),
            f1_score(y_true, y_pred, average="macro"))


def main():
    rows = load_reviews()
    lab = labelled_rows(rows)
    unlabelled = [r["text"] for r in rows if not (r["theme"] and r["sentiment"])]
    X = np.array([r["text"] for r in lab], dtype=object)
    print(f"{len(rows)} reviews: {len(lab)} labelled, {len(unlabelled)} unlabelled\n")

    methods = {
        "A keywords":            (None, keyword_predict),
        "B words+LogReg":        (words_only_pipeline, lambda _l: fit_predict_plain),
        "C words+chars+LogReg":  (build_pipeline, lambda _l: fit_predict_plain),
        "D C + self-training":   (build_pipeline, lambda _l: fit_predict_self_train),
    }

    for label in ("theme", "sentiment"):
        y = np.array([r[label] for r in lab])
        print(f"===== {label.upper()} =====")
        print(f"{'method':<24}{'split acc':>10}{'split F1':>10}"
              f"{'CV acc':>10}{'  +-':>7}{'CV F1':>8}")

        idx = np.arange(len(X))
        tr, te = train_test_split(idx, test_size=0.25, random_state=SEED,
                                  stratify=[r["theme"] for r in lab])
        folds = list(StratifiedKFold(5, shuffle=True, random_state=SEED).split(X, y))

        for name, (make, runner_factory) in methods.items():
            run = runner_factory(label)

            pred = run(make, X[tr], y[tr], X[te], unlabelled=unlabelled)
            split_acc, split_f1 = score(y[te], pred)

            accs, f1s = [], []
            for a, b in folds:
                p = run(make, X[a], y[a], X[b], unlabelled=unlabelled)
                acc, f1 = score(y[b], p)
                accs.append(acc)
                f1s.append(f1)

            print(f"{name:<24}{split_acc:>10.2%}{split_f1:>10.3f}"
                  f"{np.mean(accs):>10.2%}{np.std(accs):>7.1%}{np.mean(f1s):>8.3f}")
        print()

    print_cost(X, [r["theme"] for r in lab], unlabelled)


def print_cost(X, themes, unlabelled):
    """Prediction time per 1,000 reviews, measured on the 150-review test split.

    Training time is shown too, because the models train when the program
    starts. Self-training (D) costs one extra fit and one extra scoring pass
    over the unlabelled reviews, but predicts exactly like C afterwards.
    """
    tr, te = train_test_split(np.arange(len(X)), test_size=0.25,
                              random_state=SEED, stratify=themes)
    print("===== COST (theme model, 450 train / 150 test) =====")
    print(f"{'method':<24}{'train s':>9}{'predict s/1000':>16}{'API cost':>10}")

    t0 = time.perf_counter()
    for text in X[te]:
        keyword_baseline.predict_theme(text)
    print(f"{'A keywords':<24}{0:>9.2f}"
          f"{(time.perf_counter() - t0) / len(te) * 1000:>16.4f}{'Rs 0':>10}")

    for name, make in [("B words+LogReg", words_only_pipeline),
                       ("C words+chars+LogReg", build_pipeline)]:
        t0 = time.perf_counter()
        model = make().fit(X[tr], np.array(themes)[tr])
        train_s = time.perf_counter() - t0
        t0 = time.perf_counter()
        model.predict(X[te])
        pred_s = (time.perf_counter() - t0) / len(te) * 1000
        print(f"{name:<24}{train_s:>9.2f}{pred_s:>16.4f}{'Rs 0':>10}")

    t0 = time.perf_counter()
    fit_predict_self_train(build_pipeline, X[tr], np.array(themes)[tr], X[te],
                           unlabelled=unlabelled)
    print(f"{'D C + self-training':<24}{time.perf_counter() - t0:>9.2f}"
          f"{'same as C':>16}{'Rs 0':>10}")
    print(f"\n(D kept {fit_predict_self_train.last_kept} of {len(unlabelled)} "
          f"unlabelled reviews at confidence >= {THRESHOLD})")


if __name__ == "__main__":
    main()
