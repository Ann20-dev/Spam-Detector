# Spam Detector

A beginner-friendly Jupyter notebook that builds an SMS spam classifier step by step. It starts from Python basics and ends with two trained machine-learning models.

## What's inside

`Spam Detector.ipynb` works through these steps:

1. **Python warm-up**: variables, lists, loops, `if` statements and functions, using a toy keyword rule (a message containing "FREE" is spam).
2. **Load the data**: the [SMS Spam Collection](https://raw.githubusercontent.com/justmarkham/pycon-2016-tutorial/master/data/sms.tsv) dataset, 5,572 labelled messages (4,825 ham, 747 spam).
3. **Prepare labels**: add an `is_spam` column (1 = spam, 0 = ham).
4. **Train/test split**: 80/20, stratified, `random_state=42`, giving 4,457 training and 1,115 test messages.
5. **Turn text into numbers**: a bag-of-words model with `CountVectorizer`, shown first on a tiny example.
6. **Model 1, Multinomial Naive Bayes**: train, predict and evaluate it.
7. **Error analysis**: print the misclassified messages (missed spam and false alarms).
8. **Try your own messages**: classify new example texts.
9. **Model 2, TF-IDF + Logistic Regression**: unigrams and bigrams, `min_df=2`, `class_weight="balanced"`.

## Results (test set, 1,115 messages)

| Model | Accuracy | Spam precision | Spam recall | Spam F1 |
|---|---|---|---|---|
| CountVectorizer + MultinomialNB | 0.987 | 0.99 | 0.92 | 0.95 |
| TF-IDF (1–2 grams) + LogisticRegression | 0.98 | 0.95 | 0.93 | 0.94 |

Naive Bayes confusion matrix:

```
            predicted ham  predicted spam
actual ham        964             2
actual spam        12           137
```

**Known weakness:** spam that doesn't use typical spam words gets through. For example, *"Your parcel could not be delivered. Pay the 1.99 fee at the link"* is classified as ham.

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

## Ideas for next steps

- Add a confusion matrix and classification report for Model 2 so the two models can be compared side by side.
- Tune the decision threshold to catch more spam.
- Save the trained vectorizer and model with `joblib`, then serve predictions from a small API.
- Add features such as phone numbers, URLs and currency symbols, which the missed spam often contains.
