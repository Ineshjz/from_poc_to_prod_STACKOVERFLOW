"""Préparation des données et modèle TF-IDF de suggestion de tags (utilisé par train.py et l'API)."""
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.multiclass import OneVsRestClassifier
from sklearn.pipeline import FeatureUnion

MIN_TAG_COUNT = 20
# Garde c#, c++, .net, vb.net, asp.net-mvc… comme un seul token
TOKEN_PATTERN = r"(?u)\.?[a-z0-9][a-z0-9#+.\-]*[a-z0-9#+]|[a-z0-9#+]"


def load_posts(csv_path, min_tag_count=MIN_TAG_COUNT):
    """Un post par ligne (title, tags), tags fréquents uniquement, posts sans tag retirés."""
    raw = pd.read_csv(csv_path).dropna(subset=["tag_name"])
    posts = (raw.sort_values(["post_id", "tag_position"])
                .groupby("post_id")
                .agg(title=("title", "first"), tags=("tag_name", list))
                .reset_index())
    counts = posts.explode("tags")["tags"].value_counts()
    kept = set(counts[counts >= min_tag_count].index)
    posts["tags"] = posts.tags.apply(lambda ts: [t for t in ts if t in kept])
    return posts[posts.tags.str.len() > 0].reset_index(drop=True)


def make_features():
    return FeatureUnion([
        ("word", TfidfVectorizer(ngram_range=(1, 2), token_pattern=TOKEN_PATTERN, sublinear_tf=True)),
        ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), sublinear_tf=True)),
    ])


def make_classifier(C):
    return OneVsRestClassifier(LogisticRegression(C=C, class_weight="balanced", max_iter=2000))


def predict_with_threshold(scores, threshold):
    """Tags au-dessus du seuil ; au moins 1 tag (le meilleur score) par post."""
    pred = (scores >= threshold).astype(int)
    empty = pred.sum(1) == 0
    pred[empty, scores[empty].argmax(1)] = 1
    return pred


class TagSuggester:
    """Modèle entraîné + seuil de décision, prêt à suggérer des tags pour un titre."""

    def __init__(self, features, classifier, classes, threshold, max_tags=5):
        self.features = features
        self.classifier = classifier
        self.classes = np.asarray(classes)
        self.threshold = float(threshold)
        self.max_tags = max_tags

    def predict_proba(self, titles):
        return self.classifier.predict_proba(self.features.transform([t.lower() for t in titles]))

    def suggest(self, title, top_k=5):
        """Tags suggérés (≥ seuil, au moins 1, au plus max_tags) et top_k des scores."""
        return self.suggest_many([title], top_k)[0]

    def suggest_many(self, titles, top_k=5):
        """Comme suggest, pour plusieurs titres en une seule passe du modèle."""
        results = []
        for proba in self.predict_proba(titles):
            order = np.argsort(-proba)
            n_tags = min(max(int((proba >= self.threshold).sum()), 1), self.max_tags)
            results.append({
                "tags": [str(self.classes[i]) for i in order[:n_tags]],
                "top_k": [{"tag": str(self.classes[i]), "score": round(float(proba[i]), 4)} for i in order[:top_k]],
            })
        return results

    def save(self, path):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        joblib.dump({"features": self.features, "classifier": self.classifier, "classes": self.classes,
                     "threshold": self.threshold, "max_tags": self.max_tags}, path, compress=3)

    @classmethod
    def load(cls, path):
        return cls(**joblib.load(path))
