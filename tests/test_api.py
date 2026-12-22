import pytest
from fastapi.testclient import TestClient

from nids.api import MAX_FLOWS, app
from nids.predict import load_examples

EXAMPLES = load_examples()


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json() == {"status": "ok", "detector": "xgb", "threshold": 0.5, "n_features": 77, "attack_types": True}


def test_features(client):
    assert len(client.get("/features").json()) == 77


def test_predict_several_flows(client):
    flows = [e["features"] for e in EXAMPLES]
    r = client.post("/predict", json={"flows": flows})
    assert r.status_code == 200
    labels = [p["label"] for p in r.json()["predictions"]]
    assert labels == [e["prediction_attendue"] for e in EXAMPLES]


def test_attack_has_a_type(client):
    ddos = next(e for e in EXAMPLES if e["type_reel"] == "DDoS")
    p = client.post("/predict", json={"flows": [ddos["features"]]}).json()["predictions"][0]
    assert (p["label"], p["attack_type"]) == ("ATTACK", "DDoS")


def test_missing_feature_returns_422(client):
    flow = dict(EXAMPLES[0]["features"])
    del flow["Flow Duration"]
    r = client.post("/predict", json={"flows": [flow]})
    assert r.status_code == 422
    assert "manquante" in r.json()["detail"]


@pytest.mark.parametrize("body", [{}, {"flows": []}, {"flows": [{"Flow Duration": "abc"}]}])
def test_invalid_body_returns_422(client, body):
    assert client.post("/predict", json=body).status_code == 422


def test_too_many_flows_returns_422(client):
    flows = [EXAMPLES[0]["features"]] * (MAX_FLOWS + 1)
    assert client.post("/predict", json={"flows": flows}).status_code == 422
