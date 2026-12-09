import numpy as np
import pytest

from stackoverflow_tags.metrics import evaluate, predict_with_threshold


def test_predict_with_threshold_applies_threshold():
    scores = np.array([[0.9, 0.6, 0.1]])
    assert predict_with_threshold(scores, 0.5).tolist() == [[1, 1, 0]]


def test_predict_with_threshold_always_returns_at_least_one_tag():
    scores = np.array([[0.1, 0.3, 0.2]])
    assert predict_with_threshold(scores, 0.5).tolist() == [[0, 1, 0]]


def test_evaluate_perfect_prediction():
    y = np.array([[1, 0, 0], [0, 1, 1]])
    m = evaluate(y, y, scores=y.astype(float), k=1)
    assert m["micro_f1"] == m["macro_f1"] == m["precision@1"] == 1.0
    assert m["hamming_loss"] == 0.0


def test_evaluate_known_values():
    y_true = np.array([[1, 0], [0, 1]])
    y_pred = np.array([[1, 0], [1, 0]])
    m = evaluate(y_true, y_pred, scores=y_pred.astype(float), k=1)
    assert m["hamming_loss"] == pytest.approx(0.5)   # 2 erreurs sur 4 cases
    assert m["precision@1"] == pytest.approx(0.5)
