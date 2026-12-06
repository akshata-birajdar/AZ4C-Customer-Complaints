"""Find labelled reviews where the model confidently disagrees with the intern's theme label.

Every prediction comes from a model that never saw that review (5-fold CV),
so a confident disagreement is a hint that the label may be wrong.
Writes label_check.csv so you can check the reviews by hand.
"""
import csv

import numpy as np
from sklearn.model_selection import StratifiedKFold, cross_val_predict

from reviews.classifier import build_pipeline, labelled_rows, load_reviews

THRESHOLD = 0.6

rows = labelled_rows(load_reviews())
X = np.array([r["text"] for r in rows], dtype=object)
y = np.array([r["theme"] for r in rows])

folds = StratifiedKFold(5, shuffle=True, random_state=42)
proba = cross_val_predict(build_pipeline(), X, y, cv=folds, method="predict_proba")
classes = np.array(sorted(set(y)))
pred = classes[proba.argmax(axis=1)]
conf = proba.max(axis=1)
wrong = pred != y

print(f"Model disagrees with the label for {wrong.sum()} of {len(y)} reviews (CV).")
for t in (0.5, 0.6, 0.7, 0.8, 0.9):
    print(f"  ...with confidence >= {t}: {(wrong & (conf >= t)).sum()}")

order = np.argsort(-conf)
picked = [i for i in order if wrong[i] and conf[i] >= THRESHOLD][:20]

with open("label_check.csv", "w", newline="", encoding="utf-8-sig") as f:
    writer = csv.writer(f)
    writer.writerow(["text", "intern_label", "model_says", "confidence", "my_verdict"])
    for i in picked:
        writer.writerow([X[i], y[i], pred[i], f"{conf[i]:.2f}", ""])

print(f"\nWrote {len(picked)} reviews to label_check.csv (most confident first).")
for n, i in enumerate(picked, 1):
    print(f"{n:>2}. intern={y[i]:<14} model={pred[i]:<14} conf={conf[i]:.2f}  {X[i]}")