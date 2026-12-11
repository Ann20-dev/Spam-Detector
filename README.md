# Spam Detector

A beginner-friendly Jupyter notebook that builds an SMS spam classifier step by step. It starts from Python basics and ends with two trained machine-learning models.

## What's inside

`Spam Detector.ipynb` works through these steps:

1. **Python warm-up**: variables, lists, loops, `if` statements and functions, using a toy keyword rule (a message containing "FREE" is spam).
2. **Load the data**: the [SMS Spam Collection](https://raw.githubusercontent.com/justmarkham/pycon-2016-tutorial/master/data/sms.tsv) dataset, 5,572 labelled messages (4,825 ham, 747 spam).
3. **Prepare labels**: add an `is_spam` column (1 = spam, 0 = ham).
4. **Train/validation/test split**: stratified, group-aware splits keep normalized duplicate messages together; the validation set is for model comparisons and the test set is reserved for final evaluation.
5. **Turn text into numbers**: a bag-of-words model with `CountVectorizer`, shown first on a tiny example.
6. **Model 1, Multinomial Naive Bayes**: train it and inspect validation metrics and errors.
7. **Model 2, TF-IDF + Logistic Regression**: unigrams and bigrams, `min_df=2`, `class_weight="balanced"`; compare validation metrics.
8. **Try your own messages**: compare predictions from both models.
9. **Final evaluation**: compare both models on the held-out test set against an always-ham baseline, with precision, recall, F1 and confusion matrices.

## Results (test set, 1,114 messages)

| Model | Accuracy | Spam precision | Spam recall | Spam F1 |
|---|---|---|---|---|
| Always-ham baseline | 0.866 | 0.00 | 0.00 | 0.00 |
| CountVectorizer + MultinomialNB | 0.982 | 0.95 | 0.92 | 0.93 |
| TF-IDF (1–2 grams) + LogisticRegression | 0.975 | 0.87 | 0.95 | 0.91 |

The always-ham baseline gets 86.6% accuracy because ham messages are much more common. Spam recall is the fraction of spam messages caught: Naive Bayes catches 137 of 149, while Logistic Regression catches 142 of 149, at the cost of more false alarms.

Confusion matrices (rows: actual ham/spam; columns: predicted ham/spam):

```
Always-ham baseline:
[[965   0]
 [149   0]]

CountVectorizer + MultinomialNB:
[[957   8]
 [ 12 137]]

TF-IDF + Logistic Regression:
[[944  21]
 [  7 142]]
```

**Known weakness:** both models miss some spam that doesn't use typical spam words. For example, *"Your parcel could not be delivered. Pay the 1.99 fee at the link"* is classified as ham.

## Getting started

Requirements: Python 3.9+ and an internet connection (the notebook downloads the dataset when it runs).

```bash
cd spam-detector
python3 -m venv .venv
source .venv/bin/activate
pip install pandas scikit-learn jupyter
jupyter notebook "Spam Detector.ipynb"
```

Run the cells from top to bottom. You can also open the notebook in VS Code with the Python and Jupyter extensions.

For any future threshold or parameter experiments, use the validation set and keep the test set for one final evaluation.

## Ideas for next steps

- Tune the decision threshold on the validation set to catch more spam.
- Save the trained vectorizer and model with `joblib`, then serve predictions from a small API.
- Add features such as phone numbers, URLs and currency symbols, which the missed spam often contains.
