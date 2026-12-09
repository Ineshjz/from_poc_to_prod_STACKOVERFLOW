"""Modèle TF-IDF + régression logistique One-vs-Rest, sauvegardable en un fichier."""
from pathlib import Path

import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.multiclass import OneVsRestClassifier
from sklearn.pipeline import FeatureUnion, Pipeline

from stackoverflow_tags.metrics import predict_with_threshold

# Garde les tokens techniques comme c#, c++, .net, asp.net-mvc...
TOKEN_PATTERN = r"(?u)\.?[a-z0-9][a-z0-9#+.\-]*[a-z0-9#+]|[a-z0-9#+]"


def make_pipeline(C):
    features = FeatureUnion([
        ("word", TfidfVectorizer(ngram_range=(1, 2), token_pattern=TOKEN_PATTERN, sublinear_tf=True)),
        ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), sublinear_tf=True)),
    ])
    clf = OneVsRestClassifier(
        LogisticRegression(C=C, class_weight="balanced", max_iter=2000), n_jobs=-1)
    return Pipeline([("features", features), ("clf", clf)])


class TagPredictor:
    """Pipeline + liste des tags + seuil de décision."""

    def __init__(self, C=1.0, threshold=0.5):
        self.C = C
        self.threshold = threshold
        self.pipeline = None
        self.classes = None

    def fit(self, titles, Y, classes):
        """titles : liste de titres ; Y : matrice binaire (n_posts, n_tags) ; classes : noms des tags."""
        self.classes = np.asarray(classes)
        self.pipeline = make_pipeline(self.C).fit(list(titles), Y)
        return self

    def predict_proba(self, titles):
        return self.pipeline.predict_proba(list(titles))

    def predict(self, titles):
        """Renvoie, pour chaque titre, la liste des tags prédits (au moins un)."""
        pred = predict_with_threshold(self.predict_proba(titles), self.threshold)
        return [list(self.classes[row.astype(bool)]) for row in pred]

    def suggest(self, title, top_k=5):
        """Tags prédits pour un titre + les top_k scores, pour l'API."""
        proba = self.predict_proba([title])[0]
        top = np.argsort(-proba)[:top_k]
        return {
            "tags": self.predict([title])[0],
            "scores": {str(self.classes[i]): round(float(proba[i]), 4) for i in top},
        }

    def save(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, path)

    @staticmethod
    def load(path):
        return joblib.load(path)
