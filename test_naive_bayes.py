"""Tests: the from-scratch implementation must match scikit-learn's reference results."""
import numpy as np
import pytest
from scipy.sparse import csr_matrix
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score
from sklearn.naive_bayes import MultinomialNB

from naive_bayes import (
    NaiveBayesClassifier,
    calculate_f1_score,
    calculate_precision,
    calculate_recall,
    calculate_roc_auc,
)


@pytest.fixture
def data():
    rng = np.random.RandomState(0)
    X = csr_matrix(rng.poisson(1.0, size=(300, 50)).astype(float))
    y = rng.randint(0, 2, size=300)
    return X, y


@pytest.mark.parametrize("alpha", [0.1, 1.0, 5.0])
def test_matches_sklearn_predictions(data, alpha):
    X, y = data
    ours = NaiveBayesClassifier(alpha=alpha).fit(X, y)
    ref = MultinomialNB(alpha=alpha).fit(X, y)
    np.testing.assert_array_equal(ours.predict(X), ref.predict(X))
    np.testing.assert_allclose(ours.predict_proba(X), ref.predict_proba(X), rtol=1e-6)


def test_probabilities_sum_to_one(data):
    X, y = data
    proba = NaiveBayesClassifier().fit(X, y).predict_proba(X)
    np.testing.assert_allclose(proba.sum(axis=1), 1.0)


def test_metrics_match_sklearn():
    rng = np.random.RandomState(1)
    y_true = rng.randint(0, 2, size=500)
    y_score = rng.rand(500)
    y_pred = (y_score > 0.5).astype(int)

    p, r = calculate_precision(y_true, y_pred), calculate_recall(y_true, y_pred)
    assert p == pytest.approx(precision_score(y_true, y_pred))
    assert r == pytest.approx(recall_score(y_true, y_pred))
    assert calculate_f1_score(p, r) == pytest.approx(f1_score(y_true, y_pred))
    assert calculate_roc_auc(y_true, y_score) == pytest.approx(roc_auc_score(y_true, y_score))
