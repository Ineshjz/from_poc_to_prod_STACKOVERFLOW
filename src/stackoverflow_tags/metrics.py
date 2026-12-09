"""Règle de décision et métriques d'évaluation multi-label."""
import numpy as np
from sklearn.metrics import f1_score, hamming_loss


def predict_with_threshold(scores, threshold):
    """Tags au-dessus du seuil ; au moins 1 tag (le meilleur score) par post."""
    pred = (scores >= threshold).astype(int)
    empty = pred.sum(1) == 0
    pred[empty, scores[empty].argmax(1)] = 1
    return pred


def evaluate(y_true, y_pred, scores, k=3):
    topk = np.argsort(-scores, axis=1)[:, :k]
    hits = np.take_along_axis(y_true, topk, axis=1).sum(1)
    return {
        "micro_f1": float(f1_score(y_true, y_pred, average="micro", zero_division=0)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        f"precision@{k}": float(np.mean(hits / k)),
        f"recall@{k}": float(np.mean(hits / y_true.sum(1))),
        "hamming_loss": float(hamming_loss(y_true, y_pred)),
    }
