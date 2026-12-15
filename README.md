# SMS Spam Detection: leakage-safe evaluation and cost-aware thresholds

An SMS spam classifier built with scikit-learn. The project focuses on measuring performance honestly: duplicate-aware data splits, cross-validated model comparison, a decision threshold chosen for the real cost of mistakes, and confidence intervals on the final test results.

**Result:** the selected model catches **92.7% of spam at 96.5% precision** on an untouched test set (5 false alarms and 11 missed spam out of 1,115 messages). An always-ham baseline scores 86.5% accuracy and catches no spam.

![Out-of-fold precision-recall curves](images/precision_recall_curves.png)

## Approach

| Step | What I did | Why |
|---|---|---|
| Splits | Grouped messages after ignoring case, spacing and digits, then used `StratifiedGroupKFold` for train / validation / test | 5,572 messages collapse to 5,135 groups: spam templates differing only in a phone number would otherwise leak between splits and inflate scores |
| Metrics | Spam precision and recall, not accuracy | Only 13.4% of messages are spam |
| Models | Naive Bayes (bag of words); TF-IDF (1–2 grams) + logistic regression; TF-IDF + URL/phone/money flags + logistic regression | A strong simple baseline, a discriminative model, and a test of whether hand-made features help |
| Comparison | 5-fold group-aware cross-validation, mean ± std | A single 900-message validation set is too noisy to rank models |
| Threshold | Maximise recall subject to precision ≥ 95%, chosen on out-of-fold probabilities | Blocking a real message costs more than missing a spam; the test set stays untouched |
| Final evaluation | One scoring pass on the test set, with bootstrap 95% confidence intervals | With 150 test spam messages, one message moves recall by 0.7 points |

## Results

Test set (1,115 messages, 150 spam), each model at its tuned threshold:

| Model | Precision (95% CI) | Recall (95% CI) | False alarms | Missed spam |
|---|---|---|---|---|
| Always-ham baseline | – | 0.000 | 0 | 150 |
| **Naive Bayes** (selected) | **0.965** (0.93–0.99) | **0.927** (0.88–0.97) | 5 | 11 |
| TF-IDF + LR | 0.953 (0.92–0.99) | 0.947 (0.91–0.98) | 7 | 8 |
| TF-IDF + extra features + LR | 0.959 (0.92–0.99) | 0.927 (0.88–0.97) | 6 | 11 |

![Test-set confusion matrices](images/test_confusion_matrices.png)

## Key findings

- **The models are statistically tied.** Cross-validation ranges and test confidence intervals overlap, and the simplest model does as well as the others. Naive Bayes was selected *before* the test set was used, because it had the highest recall at the target precision in cross-validation.
- **The cost-based threshold carried over to unseen data.** A threshold set for ≥95% precision on training data gave 95–97% precision on the test set. For TF-IDF + LR it cut false alarms from 12 to 7 for one extra missed spam.
- **Hand-made features fix one blind spot and open another.** URL/phone/money flags catch a fake parcel-delivery scam that the word-based models miss, but they push ordinary-language spam without those signals towards ham.

## Limitations and ethics

- **Personal data:** SMS messages are personal data. A real system would need a legal basis under the GDPR, data minimisation (such as on-device scoring) and a retention policy.
- **Language and time:** the data is English SMS from around 2012 (UK and Singapore). It would not transfer to German messages or to modern phishing without new labelled data.
- **Small test set:** the differences between the models are within the confidence intervals.
- **Drift:** spammers adapt to filters, so a deployed model would need monitoring and retraining.

The notebook covers these points in more detail.

## What I learned

- **A high score can be a sign of a mistake.** My first version used a random 80/20 split and reported 98.7% accuracy. I then found that the dataset is full of repeated messages and spam templates, so the model was partly being tested on messages it had already seen. Grouping near-duplicates before splitting made the evaluation honest.
- **Accuracy hid the real problem.** A model that never predicts spam is 86.5% accurate. Switching to precision and recall made me think about which mistake actually matters to a user.
- **The threshold is a decision, not a default.** Choosing "at least 95% precision" forced me to state the cost of errors explicitly, and checking it on the test set showed the choice held up.
- **Simple models are hard to beat.** Naive Bayes matched logistic regression, and my hand-made features fixed one type of error while causing another. Without confidence intervals I would have over-read small differences.

I used an AI coding assistant to help refactor the notebook. I reviewed every change and re-ran the experiments to make sure I understood each decision.

## Repository

| Path | Contents |
|---|---|
| [`spam_detector.ipynb`](spam_detector.ipynb) | Full analysis, with outputs |
| [`spam_features.py`](spam_features.py) | Grouping key and URL/phone/money features. Kept in a module so a saved model loads outside the notebook |
| [`learning/python_basics.ipynb`](learning/python_basics.ipynb) | The Python warm-up I worked through before this project |
| [`requirements.txt`](requirements.txt) | Pinned package versions that reproduce the results |

## Run it

Python 3.11+ is required. The dataset downloads on the first run.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt jupyter
jupyter notebook spam_detector.ipynb
```

The notebook saves the selected model to `models/spam_detector.joblib`. To use it from another script in this folder:

```python
import joblib

saved = joblib.load("models/spam_detector.joblib")
probability = saved["model"].predict_proba(["WIN cash now, call 09061743810"])[0, 1]
print("spam" if probability >= saved["threshold"] else "ham")
```

## Next steps

- Character n-grams (`analyzer="char_wb"`), which handle misspellings like "wining" and "xafter".
- Probability calibration (`CalibratedClassifierCV`), so scores can be read as probabilities.
- A German-language or multilingual version, trained on current spam.

## Data

SMS Spam Collection: T. A. Almeida, J. M. Gómez Hidalgo and A. Yamakami, "Contributions to the Study of SMS Spam Filtering: New Collection and Results", *Proceedings of the 2011 ACM Symposium on Document Engineering (DocEng '11)*. Available from the [UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/228/sms+spam+collection).
