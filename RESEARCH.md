# Research note (one page)

## 1. What I compared

I compared two ways to assign a theme and a sentiment to a customer review.

**Keyword and rules.** This approach uses lists of words and short phrases written in advance. Each theme has its own list, covering ideas such as lateness, cold food, price, and rude staff. Other lists mark positive, negative, and neutral tone. The theme is the one whose phrase appears first in the review. If none of the theme phrases appear, the theme is `other`. This approach has no training step.

**TF-IDF + Logistic Regression.** TF-IDF turns the review into numbers. Words and word pairs that help tell reviews apart count for more, and words that show up everywhere count for less. Logistic Regression uses those numbers to pick a label. I trained two models of this kind: one for theme and one for sentiment. Both run on this computer. Neither calls an external AI service.

### Train-test split

The dataset has 1,548 reviews. 600 of them have both a theme and a sentiment. The other 948 are unlabelled. Only the 600 labelled reviews were used to compare the two approaches.

Those 600 reviews were split once into 450 training reviews (75%) and 150 test reviews (25%), using `random_state=42`. The split was stratified by theme. Both approaches were scored on that same set of 150 test reviews. In this experiment, the logistic regression models were fit only on the 450 training reviews.

### Evaluation metrics

Accuracy is the share of the 150 test reviews where the predicted label matched the saved label. I calculated it separately for theme and for sentiment.

Macro F1 scores each class on its own, then averages those scores. A rare theme counts as much as a common one. I report macro F1 separately for theme and for sentiment.

Prediction time per 1,000 reviews is scaled from the time taken to predict the 150 test reviews. External API cost is the money charged by an outside model service.

## 2. Comparison

| Approach | Theme accuracy | Theme macro F1 | Sentiment accuracy | Sentiment macro F1 | Time per 1,000 reviews | External API cost |
|---|---:|---:|---:|---:|---:|---:|
| Keywords and rules | 70.67% | 0.6549 | 67.33% | 0.6509 | 0.0271 seconds | ₹0 |
| TF-IDF + Logistic Regression | 88.67% | 0.8631 | 87.33% | 0.8436 | 0.0902 seconds | ₹0 |

These figures describe the shared experiment only. They are not a score for the final weekly-report model, which is trained later on all 600 labelled reviews.

Keywords and rules are the faster option, at 0.0271 seconds per 1,000 reviews. TF-IDF + Logistic Regression takes 0.0902 seconds per 1,000 reviews. Both have an external API cost of ₹0. The machine-learning results are higher on every accuracy and macro F1 number in the table: theme accuracy 88.67% against 70.67%, theme macro F1 0.8631 against 0.6549, sentiment accuracy 87.33% against 67.33%, and sentiment macro F1 0.8436 against 0.6509.

## 3. What I chose and why

I selected TF-IDF + Logistic Regression for the classifier. On the 150 held-out reviews it was more accurate, and its macro F1 was higher, for both theme and sentiment. The extra prediction time is still a fraction of a second per 1,000 reviews, and the external API cost stays ₹0. That is a better trade-off for a weekly batch of reviews than the faster keyword rules, which miss more of the saved labels.

## 4. Labels and the final model

The experiment and the final program are different training runs.

The comparison in sections 1 and 2 trained on 450 labelled reviews and evaluated on 150 labelled reviews. The final classifier trains on all 600 labelled reviews. It then predicts a theme and a sentiment when a weekly report meets a review that does not already have both labels.

The 948 unlabelled reviews are not given new hand-written labels, and they are not used as training examples. They stay unlabelled in the dataset. During a weekly report, a review that already has a theme and a sentiment keeps those saved labels. A review missing either label is sent to the final model, which fills in the prediction. Using that program on this dataset produced a weekly report for four weeks. All 14 tests passed.

## 5. Where it goes wrong

The scores above are overall results on the 150 test reviews. They are not a separate test of the cases below. I did not run an extra experiment on these cases.

- **Hinglish.** Reviews mix Hindi and English, as in "bahut mehenga hai" or "rider ne badtameezi ki". Keyword rules miss a phrase that is not on their lists. TF-IDF can also give a rare spelling little weight.
- **Spelling variations.** Typos and stretched spellings often fail an exact keyword match. The same change makes the text look like a different feature to TF-IDF.
- **Sarcasm.** A sentence such as "great, only 90 minutes late" uses a positive word for a complaint. Those positive words can draw both the word lists and the learned model away from the complaint.

## 6. One number that shows it works

On the 150 held-out reviews, TF-IDF + Logistic Regression reached 88.67% theme accuracy and 87.33% sentiment accuracy. Those two results come from the experiment that trained on 450 labelled reviews and tested on 150 labelled reviews. They are not scores for the final weekly-report model, which is trained on all 600 labelled reviews.
