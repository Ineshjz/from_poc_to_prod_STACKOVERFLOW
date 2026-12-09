"""Tests de l'API (nécessite models/tfidf.joblib : lancer `python train.py` avant)."""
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


@pytest.mark.parametrize("content", ["question,auteur\nhello,bob\n", "title\n", ""])
def test_predict_csv_invalid(client, content):
    assert post_csv(client, content).status_code == 422
