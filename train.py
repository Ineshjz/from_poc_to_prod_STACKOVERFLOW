"""Entraîne les versions du modèle TF-IDF et les enregistre dans le registre models/.

Usage : python train.py   (après 01_tfidf.ipynb, qui produit artifacts/split.csv et results_tfidf.json)

Chaque version est une recette reproductible (données d'entraînement, hyperparamètres, seuil),
évaluée sur le même jeu de test. La version de production est désignée par PRODUCTION.
"""
import hashlib
import json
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

from src.registry import save_version, write_registry
from src.tagger import FEATURE_SETS, TagSuggester, load_posts, make_classifier, make_features, predict_with_threshold

ROOT = Path(__file__).parent
DATA = ROOT / "stackoverflow_posts.csv"
MODELS_DIR = ROOT / "models"
THRESHOLDS = np.round(np.arange(0.30, 0.801, 0.025), 3)

# features : jeu de variables (src.tagger.FEATURE_SETS) ; C : régularisation ; threshold : nombre ou "tuned"
VERSIONS = {
    "v1": {"description": "Modèle du notebook 01 : seuil 0.625 qui maximise le micro-F1 de validation "
                          "(mais ne suggère souvent qu'un seul tag)",
           "features": "word+char", "C": 0.25, "train_on": ["train", "val"], "threshold": 0.625},
    "v2": {"description": "Même modèle, seuil recalé sur la validation pour suggérer autant de tags "
                          "par question que les vrais posts",
           "features": "word+char", "C": 0.25, "train_on": ["train", "val"], "threshold": "tuned"},
    "v3": {"description": "Expérience : n-grammes de caractères seuls (sans les mots), seuil recalé",
           "features": "char", "C": 0.25, "train_on": ["train", "val"], "threshold": "tuned"},
    "v4": {"description": "Expérience : régularisation plus faible (C = 1), seuil recalé",
           "features": "word+char", "C": 1.0, "train_on": ["train", "val"], "threshold": "tuned"},
}
PRODUCTION = "v2"


def fit(titles, Y, C, kind="word+char"):
    features = make_features(kind).fit(titles)
    return features, make_classifier(C).fit(features.transform(titles), Y)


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


def tune_threshold(features, clf, titles, Y, va):
    """Seuil dont le nombre moyen de tags suggérés en validation est le plus proche du vrai nombre moyen.
    (Le seuil qui maximise le micro-F1 ne suggère qu'un seul tag pour ~80 % des posts.)
    features / clf : modèle entraîné sur le train seul."""
    proba_val = clf.predict_proba(features.transform(titles[va]))
    true_mean = Y[va].sum(1).mean()
    gaps = [abs(predict_with_threshold(proba_val, t).sum(1).mean() - true_mean) for t in THRESHOLDS]
    return float(THRESHOLDS[int(np.argmin(gaps))])


def git_commit():
    if os.getenv("RENDER_GIT_COMMIT"):
        return os.environ["RENDER_GIT_COMMIT"][:7]
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, text=True).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def main():
    posts = load_posts(DATA)
    titles = posts.title.str.lower().values
    mlb = MultiLabelBinarizer(classes=sorted({t for ts in posts.tags for t in ts}))
    Y = mlb.fit_transform(posts.tags)
    split = posts.post_id.map(pd.read_csv(ROOT / "artifacts" / "split.csv").set_index("post_id")["split"]).values
    masks = {name: split == name for name in ("train", "val", "test")}
    te = masks["test"]
    common = {"created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"), "git_commit": git_commit(),
              "sklearn_version": sklearn.__version__,
              "data": {"file": DATA.name, "sha256": hashlib.sha256(DATA.read_bytes()).hexdigest()[:12],
                       "n_posts": len(posts), "n_tags": len(mlb.classes_),
                       "n_test": int(te.sum())}}

    # Une même recette (données, variables, C) n'est ajustée qu'une fois : v1 et v2 partagent le modèle
    fitted = {}

    def get_fit(train_on, kind, C):
        key = (tuple(train_on), kind, C)
        if key not in fitted:
            tr = np.logical_or.reduce([masks[s] for s in train_on])
            start = time.perf_counter()
            features, clf = fit(titles[tr], Y[tr], C, kind)
            fitted[key] = (features, clf, tr, time.perf_counter() - start)
            print(f"Modèle ajusté : {kind}, C={C}, {'+'.join(train_on)} ({tr.sum()} posts) en {fitted[key][3]:.0f} s")
        return fitted[key]

    for version, spec in VERSIONS.items():
        kind, C = spec["features"], spec["C"]
        threshold = spec["threshold"]
        if threshold == "tuned":
            threshold = tune_threshold(*get_fit(["train"], kind, C)[:2], titles, Y, masks["val"])
        # Validation : modèle ajusté sur le train seul (sert à choisir la version de production)
        f_tr, clf_tr = get_fit(["train"], kind, C)[:2]
        va = masks["val"]
        metrics_val = evaluate(Y[va], clf_tr.predict_proba(f_tr.transform(titles[va])), threshold)
        features, clf, tr, train_seconds = get_fit(spec["train_on"], kind, C)

        proba_test = clf.predict_proba(features.transform(titles[te]))
        metrics = {k: round(float(v), 4) for k, v in evaluate(Y[te], proba_test, threshold).items()}
        meta = save_version(MODELS_DIR, version, TagSuggester(features, clf, mlb.classes_, threshold), {
            **common, "description": spec["description"], "algorithm": f"{FEATURE_SETS[kind]} + régression logistique one-vs-rest",
            "hyperparameters": {"features": kind, "C": C, "threshold": threshold, "class_weight": "balanced"},
            "train_on": spec["train_on"], "n_train": int(tr.sum()), "train_seconds": round(train_seconds, 1),
            "metrics_val": {k: round(float(v), 4) for k, v in metrics_val.items()}, "metrics_test": metrics, "per_tag_test": per_tag_metrics(Y[te], proba_test, threshold, mlb.classes_),
        })
        print(f"{version} | entraîné sur {'+'.join(spec['train_on'])} ({tr.sum()} posts) | seuil {threshold} "
              f"| micro-F1 test {metrics['micro_f1']:.4f} | {meta['model_size_mb']} Mo")

    write_registry(MODELS_DIR, VERSIONS, PRODUCTION)
    print(f"Registre écrit : {MODELS_DIR / 'registry.json'} (production : {PRODUCTION})")


if __name__ == "__main__":
    main()
