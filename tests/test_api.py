import pytest

from stackoverflow_tags.api import create_app


@pytest.fixture
def client(predictor):
    return create_app(predictor).test_client()


def test_health(client):
    assert client.get("/health").get_json() == {"status": "ok"}


def test_predict(client):
    res = client.post("/predict", json={"title": "java arraylist error"})
    assert res.status_code == 200
    body = res.get_json()
    assert body["tags"] == ["java"]
    assert list(body["scores"])[0] == "java"   # trié par score décroissant


@pytest.mark.parametrize("payload", [{}, {"title": ""}, {"title": "   "}, {"title": 42}])
def test_predict_rejects_invalid_input(client, payload):
    assert client.post("/predict", json=payload).status_code == 400


def test_html_form(client):
    assert client.get("/").status_code == 200
    res = client.post("/", data={"title": "python pandas"})
    assert b"python" in res.data
