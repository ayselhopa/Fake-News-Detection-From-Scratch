# Fake News Detection: Naive Bayes from Scratch

![tests](https://github.com/ayselhopa/Fake-News-Detection-From-Scratch/actions/workflows/tests.yml/badge.svg)

A **Multinomial Naive Bayes** classifier for fake news detection, written from scratch with NumPy. It does not use `sklearn.naive_bayes`. The goal is to show the math behind a classic NLP classifier and to check it against a reference implementation.

**Result:** 94.2% accuracy and 0.985 ROC-AUC on 8,977 held-out articles. Predictions match scikit-learn's `MultinomialNB` 100% on both datasets.

## Results

Stratified 80/20 split (`random_state=42`), TF-IDF with 5,000 features (unigrams and bigrams), `alpha = 1.0`.

| Dataset | Test samples | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---:|---:|---:|---:|---:|---:|
| Main (`merged_labeled.zip`, 44,889 articles) | 8,977 | **0.942** | 0.947 | 0.942 | 0.944 | **0.985** |
| Secondary (`data_cleaned.csv`, 4,009 articles) | 801 | 0.920 | 0.874 | 0.968 | 0.919 | 0.980 |

Confusion matrix (main dataset):

|  | Predicted 0 | Predicted 1 |
|---|---:|---:|
| **Actual 0** | 4,036 | 247 |
| **Actual 1** | 274 | 4,420 |

**Correctness check:** on both datasets, the from-scratch model's predictions agree 100% with scikit-learn's `MultinomialNB` fitted on the same features.

## How it works

For each class *c*, the model learns:

- **Class prior:** `log P(c)` = log of the share of training documents in class *c*
- **Word likelihoods with Laplace smoothing:** `P(w | c) = (count(w, c) + α) / (total_count(c) + α · V)`

To predict, it scores every document in a single matrix product, `log P(c) + X · log P(w | c)ᵀ`, and picks the highest score. Working in log space avoids numerical underflow. `predict_proba` turns the scores into probabilities with the **log-sum-exp** trick.

**Hand-written (no `sklearn.metrics`):** stratified train/test split, accuracy, precision, recall, F1, confusion matrix and ROC-AUC (trapezoidal rule).

**From scikit-learn:** only `TfidfVectorizer` for feature extraction.

## Project structure

```
naive_bayes.py          # classifier, metrics and the training/evaluation script
test_naive_bayes.py     # tests against scikit-learn's reference implementation
merged_labeled.zip      # main dataset (zipped CSV, read directly by pandas)
data_cleaned.csv        # secondary dataset
requirements.txt
```

Both datasets have two columns: `label` (0/1) and `title_text` (preprocessed title and body).

## How to run

```bash
pip install -r requirements.txt

python naive_bayes.py                          # main dataset
python naive_bayes.py --data data_cleaned.csv  # secondary dataset
python naive_bayes.py --alpha 0.5              # try another smoothing value

pytest                                         # run the tests
```

## Tests

`test_naive_bayes.py` checks that:

- predictions and probabilities match `sklearn.naive_bayes.MultinomialNB` for several `alpha` values
- predicted probabilities sum to 1
- the hand-written precision, recall, F1 and ROC-AUC match `sklearn.metrics`

The tests run on every push with GitHub Actions.

## Tech stack

Python 3 · NumPy · pandas · SciPy (sparse matrices) · scikit-learn (TF-IDF only, plus the test reference) · pytest · GitHub Actions
