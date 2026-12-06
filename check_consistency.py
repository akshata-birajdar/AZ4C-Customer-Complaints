"""Do the theme and sentiment models contradict each other? (5-fold CV predictions)"""
from collections import Counter

import numpy as np
from sklearn.model_selection import StratifiedKFold, cross_val_predict

from reviews.classifier import build_pipeline, labelled_rows, load_reviews

rows = labelled_rows(load_reviews())
X = np.array([r["text"] for r in rows], dtype=object)
theme = np.array([r["theme"] for r in rows])
sent = np.array([r["sentiment"] for r in rows])
folds = StratifiedKFold(5, shuffle=True, random_state=42)

pred_theme = cross_val_predict(build_pipeline(), X, theme, cv=folds)
pred_sent = cross_val_predict(build_pipeline(), X, sent, cv=folds)

print("In the intern's labels (theme is 'other' or a problem, by sentiment):")
truth = Counter((s, "other" if t == "other" else "problem") for t, s in zip(theme, sent))
for s in ("negative", "neutral", "positive"):
    print(f"  {s:<9} other={truth[(s, 'other')]:>3}   problem theme={truth[(s, 'problem')]:>3}")

contra = (pred_sent == "positive") & (pred_theme != "other")
print(f"\nModel predicts positive AND a problem theme: {contra.sum()} of {len(rows)} reviews")

# Candidate fix: if the model says positive, force the theme to 'other'.
fixed_theme = np.where(pred_sent == "positive", "other", pred_theme)
print(f"\nTheme accuracy before fix: {np.mean(pred_theme == theme):.2%}")
print(f"Theme accuracy after fix:  {np.mean(fixed_theme == theme):.2%}")

# What the weekly report really counts: negative reviews with a problem theme.
def counted(t, s):
    return (s == "negative") & (t != "other")

truly = counted(theme, sent)
for name, t in (("before fix", pred_theme), ("after fix ", fixed_theme)):
    got = counted(t, pred_sent)
    correct = (got & truly & (t == theme)).sum()
    print(f"Report-relevant ({name}): counted {got.sum()}, truly {truly.sum()}, correct {correct}")