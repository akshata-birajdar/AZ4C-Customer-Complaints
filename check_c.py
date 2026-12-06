"""How much does theme accuracy depend on C? (5-fold CV, labelled reviews only)"""
import numpy as np
from sklearn.model_selection import StratifiedKFold, cross_val_score

from reviews.classifier import build_pipeline, labelled_rows, load_reviews

rows = labelled_rows(load_reviews())
X = np.array([r["text"] for r in rows], dtype=object)
y = np.array([r["theme"] for r in rows])
folds = StratifiedKFold(5, shuffle=True, random_state=42)

for c in (0.5, 1, 2, 5, 10, 20):
    model = build_pipeline().set_params(classifier__C=c)
    scores = cross_val_score(model, X, y, cv=folds)
    print(f"C={c:<5} theme CV accuracy {scores.mean():.2%} (+-{scores.std():.1%})")