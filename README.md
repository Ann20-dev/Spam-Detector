# Spam Detector

A beginner-friendly Jupyter notebook that builds an SMS spam classifier step by step. It starts from Python basics and ends with three trained machine-learning models, a tuned decision threshold and a saved model you can reuse.

## What's inside

| File | Purpose |
|---|---|
| `Spam Detector.ipynb` | The notebook. |
| `spam_features.py` | Helper functions used by the notebook. A saved model needs them to load. |
| `requirements.txt` | Pinned package versions. |

The notebook works through these steps:

1. **Python warm-up**: variables, lists, loops, `if` statements and functions, using a toy keyword rule (a message containing "FREE" is spam).
2. **Load and explore the data**: the [SMS Spam Collection](https://archive.ics.uci.edu/dataset/228/sms+spam+collection), 5,572 labelled messages (4,825 ham, 747 spam). The first run downloads it to `data/sms.tsv`, and later runs work offline.
3. **Fair splits**: stratified train/validation/test splits that keep near-duplicate messages together. Before grouping, messages are compared ignoring case, spacing and numbers, so spam templates that differ only in a phone number cannot leak across splits.
4. **Turn text into numbers**: bag-of-words with `CountVectorizer`, shown first on a tiny example.
5. **Model 1, Multinomial Naive Bayes**, built as a scikit-learn pipeline, with a confusion matrix, classification report and its mistakes.
6. **Model 2, TF-IDF + Logistic Regression**: unigrams and bigrams, `min_df=2`, `class_weight="balanced"`.
7. **What the models learned**: the most spam-like and ham-like words for each model, and why a fake parcel-delivery message slips through.
8. **Model 3, TF-IDF + extra features + Logistic Regression**: adds yes/no flags for URLs, phone numbers and money amounts.
9. **Cross-validation**: compares the three models with 5-fold group-aware cross-validation (mean ± std).
10. **Decision threshold**: picks, for each model, the threshold that catches the most spam while keeping at least 95% precision. It uses out-of-fold probabilities, so the test set stays untouched.
11. **Final evaluation**: each model is retrained on training + validation data and scored once on the test set, next to an always-ham baseline.
12. **Try your own messages.**
13. **Save and reload** the chosen model and its threshold with `joblib`.

## Results

### Cross-validation (training + validation data, 4,457 messages)

| Model | Spam precision | Spam recall | Spam F1 |
|---|---|---|---|
| Naive Bayes | 0.967 ± 0.022 | 0.904 ± 0.033 | 0.934 ± 0.013 |
| TF-IDF + LR | 0.925 ± 0.027 | 0.933 ± 0.030 | 0.928 ± 0.016 |
| TF-IDF + extra features + LR | 0.939 ± 0.027 | 0.893 ± 0.006 | 0.915 ± 0.014 |

The ranges overlap, so the three models perform about equally well. Naive Bayes gives the fewest false alarms, and TF-IDF + LR catches the most spam. At the 95% precision target, Naive Bayes had the highest recall, so the notebook saves it as the final model.

### Test set (1,115 messages, 150 spam)

| Model (threshold) | Accuracy | Spam precision | Spam recall | Spam F1 | False alarms | Missed spam |
|---|---|---|---|---|---|---|
| Always-ham baseline | 0.865 | 0.000 | 0.000 | 0.000 | 0 | 150 |
| Naive Bayes (0.5) | 0.987 | 0.972 | 0.927 | 0.949 | 4 | 11 |
| Naive Bayes (tuned, 0.373) | 0.986 | 0.965 | 0.927 | 0.946 | 5 | 11 |
| TF-IDF + LR (0.5) | 0.983 | 0.923 | 0.953 | 0.938 | 12 | 7 |
| TF-IDF + LR (tuned, 0.574) | 0.987 | 0.953 | 0.947 | 0.950 | 7 | 8 |
| TF-IDF + extra features + LR (0.5) | 0.987 | 0.947 | 0.953 | 0.950 | 8 | 7 |
| TF-IDF + extra features + LR (tuned, 0.627) | 0.985 | 0.959 | 0.927 | 0.942 | 6 | 11 |

The always-ham baseline reaches 86.5% accuracy just because most messages are ham. That is why the notebook focuses on spam precision and recall. With the tuned thresholds, test precision stayed close to the 95% target.

These numbers come from the package versions in `requirements.txt`. Other versions may give slightly different results.

**Known weakness:** the word-based models miss spam that avoids typical spam words. For example, *"Your parcel could not be delivered. Pay the 1.99 fee at the link"* is marked ham by Naive Bayes and plain TF-IDF + LR. The model with extra features catches it because of the link and the price. However, it then misses *"Congrats! You won a FREE iPhone, click now to claim"*, which has neither.

## Getting started

Requirements: Python 3.11+ and an internet connection for the first run, which downloads the dataset.

```bash
cd spam-detector
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt jupyter
jupyter notebook "Spam Detector.ipynb"
```

Run the cells from top to bottom. You can also open the notebook in VS Code with the Python and Jupyter extensions. In that case you don't need `jupyter`.

To use the saved model from another script in this folder (after running the notebook):

```python
import joblib

saved = joblib.load("models/spam_detector.joblib")
probability = saved["model"].predict_proba(["WIN cash now, call 09061743810"])[0, 1]
print("spam" if probability >= saved["threshold"] else "ham")
```

`data/` and `models/` are not committed. The notebook recreates them.

When you experiment with thresholds or model settings, tune with cross-validation on the training + validation data. Keep the test set for one final evaluation.

## Ideas for next steps

- Serve the saved model from a small web API, for example with FastAPI.
- Try character n-grams (`TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5))`), which cope better with misspellings like "wining" and "xafter".
- Give the extra features less influence (for example by scaling them down) so that messages without a link or number aren't pushed towards ham.
- Calibrate probabilities with `CalibratedClassifierCV`, so a "0.8 spam probability" means roughly 80%.
