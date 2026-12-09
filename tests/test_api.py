"""Tests de l'API (nécessite models/tfidf.joblib : lancer `python train.py` avant)."""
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
