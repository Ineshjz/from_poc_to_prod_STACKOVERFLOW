"""Entraîne le modèle TF-IDF final et le sauvegarde dans models/tfidf.joblib.

Usage : python train.py   (après 01_tfidf.ipynb, qui produit artifacts/split.csv et results_tfidf.json)
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score
from sklearn.preprocessing import MultiLabelBinarizer

from src.tagger import TagSuggester, load_posts, make_classifier, make_features, predict_with_threshold

ROOT = Path(__file__).parent
MODEL_PATH = ROOT / "models" / "tfidf.joblib"
THRESHOLDS = np.round(np.arange(0.30, 0.801, 0.025), 3)


def fit(titles, Y, C):
    features = make_features().fit(titles)
    return features, make_classifier(C).fit(features.transform(titles), Y)


def evaluate(Y, proba, threshold, k=3):
    pred = predict_with_threshold(proba, threshold)
    hits = np.take_along_axis(Y, np.argsort(-proba, axis=1)[:, :k], axis=1).sum(1)
    return {"micro_f1": f1_score(Y, pred, average="micro"), "macro_f1": f1_score(Y, pred, average="macro", zero_division=0),
            "precision@3": hits.mean() / k, "recall@3": (hits / Y.sum(1)).mean(),
            "tags_par_post": pred.sum(1).mean(), "posts_avec_2+_tags": (pred.sum(1) >= 2).mean()}


def main():
    posts = load_posts(ROOT / "stackoverflow_posts.csv")
    titles = posts.title.str.lower().values
    mlb = MultiLabelBinarizer(classes=sorted({t for ts in posts.tags for t in ts}))
    Y = mlb.fit_transform(posts.tags)
    split = posts.post_id.map(pd.read_csv(ROOT / "artifacts" / "split.csv").set_index("post_id")["split"]).values
    tr, va, te = split == "train", split == "val", split == "test"
    C = json.loads((ROOT / "artifacts" / "results_tfidf.json").read_text())["tfidf_logreg"]["C"]

    # Seuil choisi sur la validation : nombre moyen de tags suggérés le plus proche du vrai nombre moyen.
    # (Le seuil qui maximise le micro-F1 ne suggère qu'un seul tag pour ~80 % des posts.)
    features, clf = fit(titles[tr], Y[tr], C)
    proba_val = clf.predict_proba(features.transform(titles[va]))
    true_mean = Y[va].sum(1).mean()
    gaps = [abs(predict_with_threshold(proba_val, t).sum(1).mean() - true_mean) for t in THRESHOLDS]
    threshold = float(THRESHOLDS[int(np.argmin(gaps))])
    print(f"C={C} | seuil retenu sur la validation : {threshold} (vrais tags/post : {true_mean:.2f})")

    # Modèle final : train + val, contrôle sur le test
    features, clf = fit(titles[tr | va], Y[tr | va], C)
    proba_test = clf.predict_proba(features.transform(titles[te]))
    report = pd.DataFrame({f"seuil {t}": evaluate(Y[te], proba_test, t) for t in [threshold, 0.625]})
    print(f"Test (vrais tags/post : {Y[te].sum(1).mean():.2f})\n{report.round(3)}")

    TagSuggester(features, clf, mlb.classes_, threshold).save(MODEL_PATH)
    print(f"Modèle sauvegardé : {MODEL_PATH} ({MODEL_PATH.stat().st_size / 1e6:.1f} Mo)")


if __name__ == "__main__":
    main()
