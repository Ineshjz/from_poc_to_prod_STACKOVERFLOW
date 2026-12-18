"""Entraînement et évaluation d'une version du modèle (utilisé par train.py et par l'API /train).

Recette identique pour toutes les versions, pour qu'elles restent comparables :
1. ajustement sur le train seul -> métriques de validation (et seuil recalé si threshold == "tuned") ;
2. ajustement sur train + validation -> modèle final, évalué sur le jeu de test.
"""
import hashlib
import os
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from sklearn.metrics import f1_score, hamming_loss, precision_recall_fscore_support
from sklearn.preprocessing import MultiLabelBinarizer

from src.tagger import FEATURE_SETS, TagSuggester, fit_one_vs_rest, load_posts, make_features, predict_with_threshold

ROOT = Path(__file__).parent.parent
DATA = ROOT / "stackoverflow_posts.csv"
SPLIT = ROOT / "artifacts" / "split.csv"
THRESHOLDS = np.round(np.arange(0.30, 0.801, 0.025), 3)


class Dataset:
    """Titres, tags binarisés et découpage train / validation / test (artifacts/split.csv)."""

    def __init__(self, data=DATA, split=SPLIT):
        posts = load_posts(data)
        self.titles = posts.title.str.lower().values
        self.mlb = MultiLabelBinarizer(classes=sorted({t for ts in posts.tags for t in ts}))
        self.Y = self.mlb.fit_transform(posts.tags)
        s = posts.post_id.map(pd.read_csv(split).set_index("post_id")["split"]).values
        self.masks = {name: s == name for name in ("train", "val", "test")}
        self.info = {"file": Path(data).name, "sha256": hashlib.sha256(Path(data).read_bytes()).hexdigest()[:12],
                     "n_posts": len(posts), "n_tags": len(self.mlb.classes_), "n_test": int(self.masks["test"].sum())}

    def rows(self, parts):
        return np.logical_or.reduce([self.masks[p] for p in parts])


def evaluate(Y, proba, threshold, k=3):
    pred = predict_with_threshold(proba, threshold)
    hits = np.take_along_axis(Y, np.argsort(-proba, axis=1)[:, :k], axis=1).sum(1)
    return {"micro_f1": f1_score(Y, pred, average="micro"),
            "macro_f1": f1_score(Y, pred, average="macro", zero_division=0),
            "precision@3": hits.mean() / k, "recall@3": (hits / Y.sum(1)).mean(),
            "hamming_loss": hamming_loss(Y, pred), "tags_per_post": pred.sum(1).mean()}


def per_tag_metrics(Y, proba, threshold, classes):
    p, r, f, s = precision_recall_fscore_support(Y, predict_with_threshold(proba, threshold), zero_division=0)
    return [{"tag": str(t), "precision": round(float(pi), 4), "recall": round(float(ri), 4),
             "f1": round(float(fi), 4), "support": int(si)} for t, pi, ri, fi, si in zip(classes, p, r, f, s)]


def tune_threshold(proba_val, Y_val):
    """Seuil dont le nombre moyen de tags suggérés en validation est le plus proche du vrai nombre moyen.
    (Le seuil qui maximise le micro-F1 ne suggère qu'un seul tag pour ~80 % des posts.)"""
    true_mean = Y_val.sum(1).mean()
    gaps = [abs(predict_with_threshold(proba_val, t).sum(1).mean() - true_mean) for t in THRESHOLDS]
    return float(THRESHOLDS[int(np.argmin(gaps))])


def fit(ds, parts, kind, C, progress=None):
    """Ajuste variables + classifieurs sur les lignes `parts`. Renvoie (features, clf, secondes)."""
    start = time.perf_counter()
    rows = ds.rows(parts)
    features = make_features(kind).fit(ds.titles[rows])
    if progress:
        progress(0.05)
    clf = fit_one_vs_rest(features.transform(ds.titles[rows]), ds.Y[rows], C,
                          progress=(lambda f: progress(0.05 + 0.95 * f)) if progress else None)
    return features, clf, time.perf_counter() - start


def git_commit():
    if os.getenv("RENDER_GIT_COMMIT"):
        return os.environ["RENDER_GIT_COMMIT"][:7]
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, text=True,
                                       stderr=subprocess.DEVNULL).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def round_metrics(m):
    return {k: round(float(v), 4) for k, v in m.items()}


def train_version(ds, spec, cache=None, progress=None):
    """Entraîne une version décrite par spec = {description, features, C, threshold (nombre ou "tuned")}.

    cache : dict partagé entre versions pour ne pas réajuster deux fois la même recette (train.py).
    progress(fraction, étape) : suivi de l'avancement (API).
    Renvoie (TagSuggester, métadonnées)."""
    cache = {} if cache is None else cache
    kind, C = spec["features"], float(spec["C"])
    report = progress or (lambda f, step: None)

    def get_fit(parts, lo, hi, label):
        key = (tuple(parts), kind, C)
        if key not in cache:
            report(lo, label)
            cache[key] = fit(ds, parts, kind, C, progress=lambda f: report(lo + (hi - lo) * f, label))
        return cache[key]

    # 1. Train seul : métriques de validation et seuil
    f_tr, clf_tr, _ = get_fit(["train"], 0.0, 0.45, "Entraînement sur le train (validation)")
    report(0.46, "Évaluation sur la validation")
    va = ds.masks["val"]
    proba_val = clf_tr.predict_proba(f_tr.transform(ds.titles[va]))
    threshold = tune_threshold(proba_val, ds.Y[va]) if spec["threshold"] == "tuned" else float(spec["threshold"])
    metrics_val = evaluate(ds.Y[va], proba_val, threshold)

    # 2. Train + validation : modèle final, évalué sur le test
    features, clf, seconds = get_fit(["train", "val"], 0.5, 0.95, "Entraînement final (train + validation)")
    report(0.96, "Évaluation sur le test")
    te = ds.masks["test"]
    proba_test = clf.predict_proba(features.transform(ds.titles[te]))
    model = TagSuggester(features, clf, ds.mlb.classes_, threshold)
    meta = {
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"), "git_commit": git_commit(),
        "sklearn_version": sklearn.__version__, "data": ds.info, "description": spec["description"],
        "algorithm": f"{FEATURE_SETS[kind]} + régression logistique one-vs-rest",
        "hyperparameters": {"features": kind, "C": C, "threshold": threshold, "class_weight": "balanced",
                            "threshold_mode": "tuned" if spec["threshold"] == "tuned" else "manual"},
        "train_on": ["train", "val"], "n_train": int(ds.rows(["train", "val"]).sum()),
        "train_seconds": round(seconds, 1),
        "metrics_val": round_metrics(metrics_val),
        "metrics_test": round_metrics(evaluate(ds.Y[te], proba_test, threshold)),
        "per_tag_test": per_tag_metrics(ds.Y[te], proba_test, threshold, ds.mlb.classes_),
    }
    return model, meta
