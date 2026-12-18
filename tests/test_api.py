"""Tests de l'API (nécessite le registre models/ : lancer `python train.py` avant)."""
import io

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from api.main import app


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:  # le `with` déclenche le chargement du modèle
        yield c


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok" and r.json()["n_tags"] == 86
    assert r.json()["production"] in r.json()["versions"]


def test_models_registry(client):
    r = client.get("/models")
    assert r.status_code == 200
    body = r.json()
    assert [v["production"] for v in body["versions"]].count(True) == 1
    for v in body["versions"]:
        assert {"version", "created_at", "hyperparameters", "metrics_test", "data"} <= v.keys()
        assert "per_tag_test" not in v and 0 < v["metrics_test"]["micro_f1"] < 1


def test_model_detail_and_unknown_version(client):
    r = client.get("/models/v1")
    assert r.status_code == 200 and len(r.json()["per_tag_test"]) == 86
    assert client.get("/models/v99").status_code == 404


def test_predict_uses_production_by_default(client):
    body = client.post("/predict", json={"title": "python list comprehension"}).json()
    assert body["model_version"] == client.get("/health").json()["production"]
    assert body["inference_ms"] >= 0


def test_predict_with_explicit_version(client):
    title = "How to join two tables in MySQL with PHP"
    v1 = client.post("/predict", json={"title": title, "model_version": "v1"}).json()
    v2 = client.post("/predict", json={"title": title, "model_version": "v2"}).json()
    assert v1["model_version"] == "v1" and v2["model_version"] == "v2"
    assert v1["threshold"] != v2["threshold"]
    assert client.post("/predict", json={"title": title, "model_version": "v99"}).status_code == 404


def test_predict_returns_relevant_tags(client):
    r = client.post("/predict", json={"title": "How to join two tables in MySQL with PHP"})
    assert r.status_code == 200
    body = r.json()
    assert {"mysql", "php"} <= set(body["tags"])
    assert len(body["top_k"]) == 5
    scores = [t["score"] for t in body["top_k"]]
    assert scores == sorted(scores, reverse=True) and all(0 <= s <= 1 for s in scores)


def test_predict_always_returns_at_least_one_tag(client):
    r = client.post("/predict", json={"title": "hello world"})
    assert r.status_code == 200 and 1 <= len(r.json()["tags"]) <= 5


def test_predict_top_k(client):
    r = client.post("/predict", json={"title": "C# LINQ group by multiple columns", "top_k": 3})
    assert len(r.json()["top_k"]) == 3


@pytest.mark.parametrize("payload", [{"title": "   "}, {"title": "ab"}, {"title": "x" * 301}, {},
                                     {"title": "python list", "top_k": 0}])
def test_predict_invalid_input(client, payload):
    assert client.post("/predict", json=payload).status_code == 422


def post_csv(client, content, filename="questions.csv", **params):
    return client.post("/predict/csv", params=params, files={"file": (filename, content.encode("utf-8"), "text/csv")})


def test_predict_csv_example_file(client):
    with open("examples/questions.csv", "rb") as f:
        r = client.post("/predict/csv", files={"file": ("questions.csv", f, "text/csv")})
    assert r.status_code == 200 and r.headers["content-type"].startswith("text/csv")
    assert 'filename="questions_tags.csv"' in r.headers["content-disposition"]
    df = pd.read_csv(io.StringIO(r.text))
    assert list(df.columns) == ["id", "title", "suggested_tags", "top_5"]
    assert len(df) == 10 and df.suggested_tags.str.len().gt(0).all()
    assert {"mysql", "php"} <= set(df.loc[0, "suggested_tags"].split(", "))


def test_predict_csv_semicolon_and_empty_titles(client):
    r = post_csv(client, "Titre;auteur\nHow to parse JSON in Python;alice\n;bob\n", top_k=3)
    assert r.status_code == 200
    df = pd.read_csv(io.StringIO(r.text), sep=";", keep_default_na=False)
    assert list(df.columns) == ["Titre", "auteur", "suggested_tags", "top_3"]
    assert "python" in df.loc[0, "suggested_tags"] and df.loc[1, "suggested_tags"] == ""


def test_predict_csv_single_column_with_commas(client):
    r = post_csv(client, "title\nHow to read a file, line by line, in Java\n")
    df = pd.read_csv(io.StringIO(r.text))
    assert len(df) == 1 and "java" in df.loc[0, "suggested_tags"]


def test_predict_csv_model_version(client):
    r = post_csv(client, "title\nPython list sort\n", model_version="v1")
    assert r.status_code == 200 and r.headers["x-model-version"] == "v1"
    assert post_csv(client, "title\nPython list sort\n", model_version="v99").status_code == 404


@pytest.mark.parametrize("content", ["question,auteur\nhello,bob\n", "title\n", ""])
def test_predict_csv_invalid(client, content):
    assert post_csv(client, content).status_code == 422


def test_delete_reference_version_forbidden(client):
    assert client.delete("/models/v1").status_code == 403
    assert client.delete("/models/v99").status_code == 404


@pytest.mark.parametrize("payload", [{"threshold": 1.5}, {"features": "xyz"}, {"C": 0}, {"threshold": "max"}])
def test_train_invalid_params(client, payload):
    assert client.post("/train", json=payload).status_code == 422


def test_train_new_version_end_to_end(client):
    """Entraîne une version (mots seuls, le plus rapide), l'utilise, puis la supprime."""
    import time
    before = client.get("/health").json()["versions"]
    r = client.post("/train", json={"features": "word", "C": 0.5, "threshold": "auto", "note": "test"})
    assert r.status_code == 202
    job = r.json()
    assert job["version"] not in before and job["status"] == "running"
    assert client.post("/train", json={"features": "word"}).status_code == 409  # un seul entraînement à la fois

    deadline = time.time() + 300
    while job["status"] == "running" and time.time() < deadline:
        time.sleep(1)
        job = client.get(f"/train/{job['job_id']}").json()
        assert 0 <= job["progress"] <= 1
    assert job["status"] == "done", job

    version = job["version"]
    meta = client.get(f"/models/{version}").json()
    assert meta["custom"] and meta["hyperparameters"]["features"] == "word" and meta["hyperparameters"]["C"] == 0.5
    assert 0 < meta["metrics_val"]["micro_f1"] < 1 and 0 < meta["metrics_test"]["micro_f1"] < 1
    pred = client.post("/predict", json={"title": "How to join two tables in MySQL with PHP", "model_version": version})
    assert pred.status_code == 200 and pred.json()["model_version"] == version
    assert client.get("/health").json()["production"] == "v2"  # la production ne change pas

    assert client.delete(f"/models/{version}").status_code == 204
    assert client.get(f"/models/{version}").status_code == 404
