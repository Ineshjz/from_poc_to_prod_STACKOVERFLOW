import json

import numpy as np

from stackoverflow_tags import train
from stackoverflow_tags.model import TagPredictor


def test_predicts_obvious_tags(predictor):
    assert predictor.predict(["python pandas dataframe"]) == [["python"]]
    assert predictor.predict(["java spring boot"]) == [["java"]]


def test_always_suggests_at_least_one_tag(predictor):
    predictor.threshold = 0.99
    assert all(len(tags) >= 1 for tags in predictor.predict(["something unrelated", "???"]))


def test_suggest_format(predictor):
    out = predictor.suggest("javascript promise", top_k=2)
    assert out["tags"] == ["javascript"]
    assert list(out["scores"])[0] == "javascript" and len(out["scores"]) == 2


def test_save_and_load_give_same_predictions(predictor, tmp_path):
    path = tmp_path / "model.joblib"
    predictor.save(path)
    loaded = TagPredictor.load(path)
    titles = ["python list", "java maven"]
    np.testing.assert_allclose(loaded.predict_proba(titles), predictor.predict_proba(titles))
    assert loaded.threshold == predictor.threshold


def test_training_script_end_to_end(posts_csv, tmp_path):
    metrics = train.run(posts_csv, tmp_path, min_tag_count=5, C=10, threshold=0.5)

    assert (tmp_path / "model.joblib").exists()
    assert json.loads((tmp_path / "metrics.json").read_text()) == metrics
    assert metrics["micro_f1"] > 0.8   # données triviales : le modèle doit être bon
    assert TagPredictor.load(tmp_path / "model.joblib").predict(["python pip"]) == [["python"]]
