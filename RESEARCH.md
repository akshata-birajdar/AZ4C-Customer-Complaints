# Research note (one page)

## 1. What I compared

I compared four ways to give a review a theme and a sentiment. Every score below comes from reviews the method did **not** learn from.

| Label | Method | How it works |
|---|---|---|
| A | Keywords and rules | Hand-written phrase lists per theme and per tone. The theme is the first phrase found; otherwise `other`. No training. |
| B | TF-IDF words + Logistic Regression | Counts words and word pairs, weights rare-but-telling words higher, then a linear classifier. One model for theme, one for sentiment. |
| C | TF-IDF words **and characters** + Logistic Regression | B plus letter groups of 2 to 5 characters inside each word, so "thandaa" or "dinnr" share features with "thanda" or "dinner". This is the shipped model. |
| D | C + self-training on the 948 unlabelled reviews | Fit C, label the unlabelled reviews, keep predictions with confidence of at least 0.80, refit on real plus pseudo labels. |

I did not try an AI model (LLM). Everything runs on my laptop, so the cost is time only.

**Data.** 1,548 reviews: 600 labelled (theme and sentiment), 948 unlabelled. The labels came from an intern, so a few may be wrong; I did not correct them, which puts a ceiling on every accuracy figure below.

**Two ways of measuring** (code: `research_experiment.py`):

1. **One split**: 450 train / 150 test, stratified by theme, `random_state=42`. This is what I first used.
2. **5-fold cross-validation** over all 600 labelled reviews. Every review is tested once by a model that never saw it. I report the mean, and the standard deviation across folds (`±`).

I added the second because 150 test reviews is small: one review is 0.67 points, and the folds themselves vary by 2 to 3 points. **Differences smaller than about 3 points between two methods should be read as noise.**

## 2. Results

**Theme**

| Method | Split accuracy | Split macro F1 | CV accuracy (±) | CV macro F1 |
|---|---:|---:|---:|---:|
| A Keywords | 70.67% | 0.655 | 69.00% (±1.9) | 0.641 |
| B Words + LogReg | 88.67% | 0.863 | 89.00% (±2.7) | 0.871 |
| C Words + chars + LogReg | 90.00% | 0.879 | 91.83% (±2.3) | 0.894 |
| D C + self-training | 88.67% | 0.866 | 92.00% (±3.0) | 0.899 |

**Sentiment**

| Method | Split accuracy | Split macro F1 | CV accuracy (±) | CV macro F1 |
|---|---:|---:|---:|---:|
| A Keywords | 67.33% | 0.651 | 64.33% (±3.0) | 0.601 |
| B Words + LogReg | 87.33% | 0.844 | 89.00% (±2.7) | 0.860 |
| C Words + chars + LogReg | 86.00% | 0.832 | 89.17% (±1.5) | 0.859 |
| D C + self-training | 86.00% | 0.832 | 91.00% (±1.2) | 0.882 |

**Cost per 1,000 reviews** (measured on the 150-review test set; timings change a little from run to run):

| Method | Training time | Prediction time per 1,000 reviews | Money |
|---|---:|---:|---:|
| A Keywords | none | about 0.006 s | ₹0 |
| B Words + LogReg | 0.02 s | about 0.013 s | ₹0 |
| C Words + chars + LogReg | 0.17 s | about 0.09 s | ₹0 |
| D C + self-training | 0.41 s | same as C | ₹0 |

## 3. What I chose and why

I ship **C (words + characters + Logistic Regression)**.

- Keywords (A) are clearly worse: about 20 points lower on both labels in every measurement. They are fast, but the speed is not needed for a weekly batch.
- C beats B on theme in both measurements (+1.3 on the split, +2.8 in cross-validation) and ties it on sentiment. The theme gain is small and close to the noise level, but it points the same way twice, and it is the change aimed at the weakness I can see in the data (misspellings and Hinglish spellings). It costs about 0.08 seconds more per 1,000 reviews.
- **Self-training (D) is not adopted.** Theme is unchanged (92.00% against 91.83%). Sentiment rises by 1.8 points in cross-validation (91.00% against 89.17%), but on the single split D is no better than C. One result is inside the noise, and the other shows no gain, so I cannot claim it helps. It also adds a second training step to explain. It is the first thing I would test again with more labelled data.

## 4. How I used the 948 unlabelled reviews

Only in experiment D, and only as pseudo-labelled extra training data (404 of 948 passed the 0.80 confidence bar for the theme model in the last run). They are never used to measure accuracy, and the shipped model trains on the 600 labelled reviews alone. At report time a review that already has both labels keeps them; a review missing either label gets the model's prediction.

## 5. The final model versus the experiments

The scores above come from models trained on 450 reviews (split) or 480 reviews (each CV fold). The shipped model trains on all 600, so it should be about as good as or slightly better than the cross-validation figures. I have no score on a separate hand-checked set, so treat 91 to 92% theme and 89% sentiment as estimates for similar data, not a promise.

**How I chose `C=5`.** I tried a few values with the same 5-fold cross-validation I report, so the scores above are
slightly optimistic. A check across C = 0.5 to 20 (`check_c.py`) gave theme accuracy between 89.83% and 92.00%.
Only the smallest value, C = 0.5, was noticeably lower; from C = 2 upward the scores are flat at about 92%, so the
result does not depend on a lucky setting.

**These numbers are not a promise.** The five folds alone varied by about ±2.3 points on theme, and the hidden
test uses reviews I have not seen. I treat 91 to 92% theme accuracy as an estimate, with a realistic range of
roughly 89 to 94%.

## 6. Where it goes wrong

I did **not** run a separate test per problem type. The scores above are overall. From reading the keyword baseline's mistakes and probing the final model with a handful of sentences:

- **Hinglish and spelling variants.** Keyword lists miss any phrase not on the list. Character features help with small spelling changes ("thandaa", "latee"), but a Hindi word never seen in training still gets no signal. Two unit tests cover the cases I checked.
- **Sarcasm** ("great, only 90 minutes late 👏"). The final model gets this one right, but I tested only a few sentences. I do not know how it does on sarcasm in general.
- **Two problems in one review.** The rule is "the one complained about first and most". The model has no notion of order, only which words are strongly linked to a theme, so it can pick the second problem.
- **Borderline sentiment** ("a little late but ok") is a coin flip even for people, and noisy intern labels make it worse.
- **Small classes.** `rude_staff` (39 labelled) and `late_delivery` (51) have the fewest examples. `class_weight="balanced"` helps, but these are the themes most likely to be wrong.
- **Theme and sentiment can disagree.** The two models are independent, so a review could get a problem theme
  and a positive sentiment. I checked this with 5-fold cross-validation (`check_consistency.py`): it happened
  for 1 of 600 reviews, and forcing "positive means other" changed theme accuracy by 0.2 points and the report
  counts not at all, so I did not add the rule. In the weekly report, 288 of the 328 reviews counted were
  correct (341 are truly negative problem reviews), so counts are a little low and some are filed under the
  wrong theme.

- **Noisy labels.** I trained on the intern's labels without correcting them. To see how noisy they are, I used
  5-fold cross-validation, so each prediction comes from a model that never saw that review
  (`check_labels.py`). The model disagrees with the theme label for 49 of 600 reviews, and for 17 of them it is
  at least 60% confident. I read all 17 by hand: 11 looked like wrong intern labels (for example praise labelled
  `price`, or "Thanda" labelled `app_issue`), 4 were model mistakes (mostly two-problem reviews where the model
  picked the second problem), and 2 were unclear. So accuracy figures measured against these labels slightly
  understate the model's real accuracy. I did not correct any labels, and this is a hand check of the most
  confident cases only, not an estimate of the noise in all 600.