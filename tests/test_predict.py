import math

import pytest

from nids.predict import Predictor, load_examples

EXAMPLES = load_examples()


@pytest.fixture(scope="module")
def predictor():
    return Predictor()


def test_models_are_loaded(predictor):
    assert len(predictor.features) == 77
    assert predictor.threshold == 0.5
    assert predictor.stage2 is not None


@pytest.mark.parametrize("example", EXAMPLES, ids=lambda e: f"{e['id']}-{e['type_reel']}")
def test_examples_give_the_recorded_prediction(predictor, example):
    result = predictor.predict([example["features"]])[0]
    assert result["label"] == example["prediction_attendue"]
    assert result["attack_score"] == pytest.approx(example["score_attendu"], abs=1e-4)
    assert ("attack_type" in result) == (result["label"] == "ATTACK")


def test_known_attacks_are_named(predictor):
    by_id = {e["id"]: e for e in EXAMPLES}
    for i in (3, 4, 9, 10):  # DDoS, DoS Hulk, SSH-Patator, PortScan
        assert predictor.predict([by_id[i]["features"]])[0]["attack_type"] == by_id[i]["type_reel"]


def test_missing_feature_is_rejected(predictor):
    flow = dict(EXAMPLES[0]["features"])
    del flow["Flow Duration"]
    with pytest.raises(ValueError, match="manquante"):
        predictor.predict([flow])


@pytest.mark.parametrize("value", [math.inf, math.nan, "12", True])
def test_invalid_value_is_rejected(predictor, value):
    flow = dict(EXAMPLES[0]["features"], **{"Flow Duration": value})
    with pytest.raises(ValueError, match="non numérique"):
        predictor.predict([flow])
