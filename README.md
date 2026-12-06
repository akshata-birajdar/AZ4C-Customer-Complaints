# AZ4C Campus Assignment, Level 2: What are customers complaining about?

This is a Level 2 assignment for AZ4C's campus drive. It should take **about 8 to 10 hours**, and you have
**3 days** to submit it. You only need free tools: Python 3.10 or newer, Git and a GitHub account. An AI model is
optional.

> **Keep the `reviews` folder and its function names as they are.** Our hidden tests run your code through
> them, so a renamed or moved folder can't be graded. Add your own files and modules around them. We grade
> one problem: if you started another level first, delete that level's folder before you hand in.

## The business

TiffinRocket (a made-up company) delivers food from local restaurants. Customers leave about 2,000 reviews a
week. Nobody has time to read them, so the same problems come back week after week: late riders, cold food,
missing items.

The operations manager wants two things:

1. Every review tagged with a **theme** (what it is about) and a **sentiment** (how the customer feels).
2. A **weekly report**: the top 3 problems this week, how many reviews complained about each, and one example
   review for each, so she knows what to fix first.

## The labels

| Theme | What it means | Example |
| --- | --- | --- |
| `late_delivery` | The order came late | "waited 90 mins for my food" |
| `cold_food` | The food arrived cold | "biryani was ice cold" |
| `wrong_item` | Wrong or missing items | "ordered momos, got fries" |
| `rude_staff` | Rude rider, restaurant or support staff | "rider shouted at me" |
| `price` | Prices, fees, value for money | "delivery charge is more than the food" |
| `app_issue` | The app, payments, coupons, refunds | "payment deducted but order not placed" |
| `other` | No problem from the list: praise, "it was ok", or a different complaint (such as the taste) | "loved the dosa 😋" |

Sentiment is `positive`, `negative` or `neutral`. Sarcasm counts as what the customer means:
"great, only 90 minutes late 👏" is `late_delivery`, `negative`. When a review has two problems, the theme is the
one the customer complains about first and most.

Real reviews are messy, and yours are too: typos, Hinglish ("khana bilkul thanda tha"), emojis, sarcasm, very short
reviews and reviews with two problems. Some reviews are honestly borderline (is "a little late but ok" neutral or
negative?), so nobody gets 100%.

## Get started

```bash
python data/generate.py --me your.email@example.com   # use the email your invitation was sent to
pip install -r requirements.txt
python -m pytest            # the sample tests: they fail until you write your code
```

`generate.py` makes **your own** `data/reviews.csv`: about 1,500 reviews over four weeks (a sample of the real volume). Only **600 are labelled**
(theme and sentiment filled in); the rest are blank. The labels were made by a busy intern, so a few may be wrong.
Please don't edit the file: we regenerate the same file from your email. If you label more reviews yourself, keep
them in a file of your own and say so in RESEARCH.md.

## Step 1: Research first (RESEARCH.md)

Before you build, compare at least two of these on your labelled data, and fill in `RESEARCH.md` (one page):

- **Keywords and rules**: lists of words per theme ("late", "thanda", "rude"...) and simple rules.
- **A small trained model**: for example Naive Bayes or logistic regression on word counts (scikit-learn is fine,
  or write it yourself).
- **An AI model** (optional): `reviews/llm.py` is ready to call any OpenAI-compatible model, such as Ollama on
  your laptop (free) or Azure for Students.

For each one, report **theme accuracy**, **sentiment accuracy** and the **cost per 1,000 reviews** (time and money).
Measure accuracy on labelled reviews the method did **not** learn from (keep some aside). Also say how you used the
900 unlabelled reviews, if you did: that is part of the research.

## Step 2: Build it

Write the two functions in `reviews/classifier.py`. Each docstring says exactly what it must do.

| Function | What it does |
| --- | --- |
| `classify(texts)` | One `{"theme": ..., "sentiment": ...}` per text, same order |
| `weekly_report(reviews, week_start)` | The top 3 negative themes in that week: `[{"theme", "count", "example"}, ...]` |

`from reviews import classify, weekly_report` must keep working: we call these on reviews you have never seen.
Your code may train when it starts (from `data/reviews.csv`) or load a model file you commit. If you use an AI model,
read the settings from the environment (`llm.py` does): we run it with our own model, so every student is scored
the same way. Write **your own tests** in `tests/` for the cases you found tricky. We read them.

Then add a small script or notebook that prints the weekly report for each week of your data.

## Deliverables

1. A **public GitHub repository** with your code, `RESEARCH.md` and this README.
2. Replace "Your notes" below with: how to run your code; what was hard and how you solved it; what you would
   improve with more time; and an honest note on **how you used AI tools** (ChatGPT, Copilot or others). Using them
   is allowed. Be honest: it counts.
3. A **video of at most 5 minutes** (screen and voice): run your code, show this week's report, and explain one design
   choice in your own words (for example why you picked your method, or how you handle sarcasm). Upload it unlisted to
   YouTube, Loom or Google Drive.

Send the repository link and the video link with the submit link in your invitation email, before the deadline.

## How we score

| Part | Points |
| --- | --- |
| Hidden checks on 300 reviews you have not seen: theme accuracy (20), sentiment accuracy (15), the weekly report (15) | 50 |
| RESEARCH.md: a fair comparison, a clear choice, honest numbers | 15 |
| Video | 15 |
| Code quality | 10 |
| Your own tests | 5 |
| README and AI note | 5 |

Accuracy points come in steps, so a partial solution still earns points. Level 2 adds a bonus of 5.
Working code you understand beats clever code you can't explain. Good luck.

## Your notes

## Project Notes and Implementation

### 1. What I built

I implemented a customer review classification system for TiffinRocket.

The system identifies two things from each review:

- **Theme:** The main complaint, such as late delivery, cold food, wrong items, rude staff, price, app issues, or other.
- **Sentiment:** Whether the customer is positive, negative, or neutral.

It also generates a weekly report showing the top three negative complaint themes, their counts, and one example review for each theme.

### 2. Technology Used

- Python
- Scikit-learn
- TF-IDF on words and on characters (typo-friendly)
- Logistic Regression
- Joblib (a saved copy of the trained models, used only if the CSV is missing)
- Pytest

### 3. How to Run the Project

**Step 1: Clone the repository**

```bash
git clone https://github.com/akshata-birajdar/AZ4C-Customer-Complaints.git
cd AZ4C-Customer-Complaints
```

**Step 2: Create and activate a virtual environment (Windows)**

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
```

**Step 3: Install dependencies**

```bash
python -m pip install -r requirements.txt
```

**Step 4: Generate the dataset (required: the data file is not stored in the repo).**

Use the email address associated with the assignment invitation:

```bash
python data/generate.py --me your.email@example.com
```

**Step 5: Run the tests**

```bash
python -m pytest -v
```

**Step 6: Generate weekly reports**

```bash
python generate_weekly_report.py
```

**Optional**

```bash
python research_experiment.py   # reproduces every number in RESEARCH.md
python train_model.py           # refreshes models/classifier.joblib (the fallback copy)
```

### 4. Approach and Design Decisions

I compared four approaches (full numbers in `RESEARCH.md`), measured on reviews the method had not learned from, using both a 450/150 split and 5-fold cross-validation:

1. **Keywords and rules:** hand-written word lists. Theme accuracy about 69 to 71%.
2. **TF-IDF words + Logistic Regression:** about 89% theme and 89% sentiment.
3. **TF-IDF words + characters + Logistic Regression (chosen):** about 92% theme and 89% sentiment in cross-validation. The character features let "thandaa" or "latee" share signal with "thanda" or "late".
4. **Approach 3 plus self-training on the unlabelled reviews:** no clear gain, so I did not adopt it.

The test set is small (150 reviews), so differences under about 3 points are noise. I chose approach 3 because it was the best or tied-best model that is still simple to explain.

The final classifier trains separate theme and sentiment models on all 600 labelled reviews. It uses the existing labels in weekly reports when both are present and predicts labels for reviews that lack them. If `data/reviews.csv` is missing, it loads the committed `models/classifier.joblib` instead.

The 948 unlabelled reviews were not hand-labelled and are not used by the final model; they were only used in the self-training experiment.

Detailed experimental results are available in `RESEARCH.md`.

### 5. Challenges and How I Solved Them

- **Messy customer reviews:** Reviews contain spelling mistakes, short expressions, emojis, and Hinglish. My first model (words only) learned just the spellings it saw in the 600 labelled reviews, so "thandaa" meant nothing to it. I added character n-grams, which raised theme accuracy in cross-validation from 89.0% to 91.8%. I did not measure typos, Hinglish or sarcasm as separate groups; I only have a few unit tests for them, so I still treat them as weaknesses.
- **Too little test data:** 150 test reviews moves in steps of 0.67 points, so I added 5-fold cross-validation and stopped treating differences under about 3 points as real.
- **Multiple complaints:** The assignment requires selecting the main complaint. I followed the assignment's rule of prioritising the problem complained about first and most.
- **Weekly filtering and messy input:** The report uses the seven days starting on the given date. It tidies saved
  labels (spaces, capitals), falls back to the model when a saved label is invalid, accepts dates with a time
  after them and skips reviews with no readable date or text instead of crashing.
- **Reliable output:** I added custom tests for empty input, weekly filtering, existing labels, sorting, and other important cases.

### 6. What I Would Improve

With more time, I would:

- Build a small hand-checked test set for Hinglish, typos and sarcasm, and score each group separately.
- Re-check the noisy intern labels (find reviews where the model confidently disagrees with the label).
- Add more labelled examples for underrepresented themes.
- Explore advanced text-classification models.
- Improve sarcasm detection and handling of multiple complaints.
- Evaluate the final model on a larger, independently labelled dataset.

### 7. Testing

The project currently passes all 32 tests:

- 4 starter tests.
- 28 custom tests (some are parametrized). They cover empty input, sarcasm, Hinglish, misspellings, two-problem
  reviews, weekly filtering and ordering, saved labels, messy labels and dates (`" Late_Delivery "`, a date with a
  time, a missing date), invalid saved labels, the saved-model fallback and a broken model file.

The tests that call the trained model assert exact answers for a few phrases. A model trained on another
generated dataset can get one borderline phrase different, so I treat those as a sanity check, not a guarantee.

```bash
python -m pytest -v
```
### 7b. Extra scripts

| File | What it does |
| --- | --- |
| `generate_weekly_report.py` | Prints the weekly report for every week in the data |
| `research_experiment.py` | Reproduces every number in `RESEARCH.md` (methods A to D) |
| `keyword_baseline.py` | Method A, hand-written keyword rules |
| `explore_data.py` | Quick look at the data (label counts, lengths) |
| `train_model.py` | Saves `models/classifier.joblib`, the fallback copy |
| `check_c.py` | How much accuracy changes with the logistic regression setting `C` |
| `check_consistency.py` | How often the theme and sentiment models contradict each other |
| `check_labels.py` | Lists reviews where the model confidently disagrees with the intern's label |

### 8. AI Tools Usage

I used ChatGPT and Cursor AI as development assistants during this assignment. They helped me understand the requirements, explore implementation approaches, draft and improve code, identify possible edge cases, and prepare documentation and tests.

In a later round I also used Claude (Anthropic) to review the code. It suggested the character n-gram features, cross-validation, the self-training experiment, the saved-model fallback and the extra tests, and helped rewrite `RESEARCH.md`. I re-ran the experiment and the tests and checked that every number in `RESEARCH.md` matches the script output.

I ran the code locally, checked the outputs, executed the tests, and reviewed the implementation. AI tools were used for assistance, not as a replacement for testing and understanding the solution.


