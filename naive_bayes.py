"""Multinomial Naive Bayes for fake news detection, implemented from scratch with NumPy.

Usage:
    python naive_bayes.py                       # main dataset (merged_labeled.zip)
    python naive_bayes.py --data data_cleaned.csv
"""
import argparse

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer


class NaiveBayesClassifier:
    """Multinomial Naive Bayes with Laplace (additive) smoothing."""

    def __init__(self, alpha=1.0):
        self.alpha = alpha
        self.classes = None
        self.log_priors = None        # shape: (n_classes,)
        self.log_feature_probs = None  # shape: (n_classes, n_features)

    def fit(self, X, y):
        self.classes = np.unique(y)
        n_samples, n_features = X.shape

        log_priors, log_probs = [], []
        for c in self.classes:
            X_c = X[y == c]
            log_priors.append(np.log(X_c.shape[0] / n_samples))

            feature_counts = np.asarray(X_c.sum(axis=0)).flatten()
            total_count = feature_counts.sum()
            probs = (feature_counts + self.alpha) / (total_count + self.alpha * n_features)
            log_probs.append(np.log(probs))

        self.log_priors = np.array(log_priors)
        self.log_feature_probs = np.vstack(log_probs)
        return self

    def _joint_log_likelihood(self, X):
        # log P(c) + sum_i x_i * log P(w_i | c), computed for all documents at once
        return np.asarray(X @ self.log_feature_probs.T) + self.log_priors

    def predict(self, X):
        return self.classes[np.argmax(self._joint_log_likelihood(X), axis=1)]

    def predict_proba(self, X):
        scores = self._joint_log_likelihood(X)
        # log-sum-exp trick: subtract the row max before exponentiating to avoid underflow
        scores -= scores.max(axis=1, keepdims=True)
        exp_scores = np.exp(scores)
        return exp_scores / exp_scores.sum(axis=1, keepdims=True)


def train_test_split_custom(X, y, test_size=0.2, random_state=42):
    """Stratified train/test split."""
    rng = np.random.RandomState(random_state)
    indices = np.arange(len(X))
    train_indices, test_indices = [], []

    for c in np.unique(y):
        class_indices = indices[y == c]
        rng.shuffle(class_indices)
        n_test = int(len(class_indices) * test_size)
        test_indices.extend(class_indices[:n_test])
        train_indices.extend(class_indices[n_test:])

    train_indices = np.array(train_indices)
    test_indices = np.array(test_indices)
    rng.shuffle(train_indices)
    rng.shuffle(test_indices)

    X_train = X.iloc[train_indices].reset_index(drop=True)
    X_test = X.iloc[test_indices].reset_index(drop=True)
    return X_train, X_test, y[train_indices], y[test_indices]


# ---------- Metrics (hand-written, no sklearn.metrics) ----------

def calculate_confusion_matrix(y_true, y_pred):
    tp = np.sum((y_true == 1) & (y_pred == 1))
    tn = np.sum((y_true == 0) & (y_pred == 0))
    fp = np.sum((y_true == 0) & (y_pred == 1))
    fn = np.sum((y_true == 1) & (y_pred == 0))
    return tn, fp, fn, tp


def calculate_accuracy(y_true, y_pred):
    return np.mean(y_true == y_pred)


def calculate_precision(y_true, y_pred):
    _, fp, _, tp = calculate_confusion_matrix(y_true, y_pred)
    return 0.0 if tp + fp == 0 else tp / (tp + fp)


def calculate_recall(y_true, y_pred):
    _, _, fn, tp = calculate_confusion_matrix(y_true, y_pred)
    return 0.0 if tp + fn == 0 else tp / (tp + fn)


def calculate_f1_score(precision, recall):
    return 0.0 if precision + recall == 0 else 2 * precision * recall / (precision + recall)


def calculate_roc_auc(y_true, y_proba):
    """Area under the ROC curve via the trapezoidal rule."""
    n_pos = np.sum(y_true == 1)
    n_neg = np.sum(y_true == 0)
    if n_pos == 0 or n_neg == 0:
        return 0.5

    y_true_sorted = y_true[np.argsort(-y_proba)]
    tpr = np.concatenate([[0], np.cumsum(y_true_sorted == 1) / n_pos])
    fpr = np.concatenate([[0], np.cumsum(y_true_sorted == 0) / n_neg])
    return np.sum((fpr[1:] - fpr[:-1]) * (tpr[1:] + tpr[:-1]) / 2)


def main():
    parser = argparse.ArgumentParser(description="Fake news detection with from-scratch Naive Bayes")
    parser.add_argument("--data", default="merged_labeled.zip",
                        help="CSV (or zipped CSV) with 'label' and 'title_text' columns")
    parser.add_argument("--alpha", type=float, default=1.0, help="Laplace smoothing parameter")
    args = parser.parse_args()

    print("=" * 70)
    print("FAKE NEWS CLASSIFICATION - NAIVE BAYES (FROM SCRATCH)")
    print("=" * 70)

    df = pd.read_csv(args.data).dropna()
    print(f"\nDataset: {args.data} | {df.shape[0]} samples")
    print(f"Class distribution: {df['label'].value_counts().to_dict()}")

    X, y = df["title_text"], df["label"].values
    X_train, X_test, y_train, y_test = train_test_split_custom(X, y, test_size=0.2, random_state=42)
    print(f"Train/Test split: {len(X_train)}/{len(X_test)} samples")

    tfidf = TfidfVectorizer(max_features=5000, min_df=2, ngram_range=(1, 2))
    X_train_tfidf = tfidf.fit_transform(X_train)
    X_test_tfidf = tfidf.transform(X_test)
    print(f"TF-IDF features: {X_train_tfidf.shape[1]} (max_features=5000, min_df=2, ngram_range=(1,2))")

    model = NaiveBayesClassifier(alpha=args.alpha).fit(X_train_tfidf, y_train)
    y_pred = model.predict(X_test_tfidf)
    y_proba = model.predict_proba(X_test_tfidf)[:, 1]

    precision = calculate_precision(y_test, y_pred)
    recall = calculate_recall(y_test, y_pred)

    print("\n" + "=" * 70)
    print("RESULTS")
    print("=" * 70)
    print(f"\nAccuracy: {calculate_accuracy(y_test, y_pred):.4f} | Precision: {precision:.4f} | "
          f"Recall: {recall:.4f} | F1-Score: {calculate_f1_score(precision, recall):.4f} | "
          f"ROC-AUC: {calculate_roc_auc(y_test, y_proba):.4f}")

    tn, fp, fn, tp = calculate_confusion_matrix(y_test, y_pred)
    print(f"\nConfusion Matrix:\n  [[TN={tn}, FP={fp}], [FN={fn}, TP={tp}]]")
    print("\n" + "=" * 70)


if __name__ == "__main__":
    main()
