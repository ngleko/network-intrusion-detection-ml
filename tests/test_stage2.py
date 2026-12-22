from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from nids import stage2


@pytest.fixture(scope="module")
def attacks():
    """Trois types d'attaque séparables, et du trafic normal loin de tous."""
    rng = np.random.default_rng(0)
    centers = {"Benign": 0, "DDoS": 100, "PortScan": 200, "Bot": 300}
    X = pd.DataFrame(np.vstack([rng.normal(c, 1, size=(60, 3)) for c in centers.values()]), columns=["a", "b", "c"])
    t = np.repeat(list(centers), 60)
    return X, t


def test_constant_columns_are_dropped(ds):
    assert stage2.stage2_features(ds) == ds.features
    constant = SimpleNamespace(
        features=ds.features, train=SimpleNamespace(X=ds.train.X.assign(**{"Flow Duration": 1.0}))
    )
    assert "Flow Duration" not in stage2.stage2_features(constant)


def test_types_of(ds):
    t = stage2.types_of(ds.test)
    assert set(t[ds.test.y == 0]) == {"Benign"}
    assert "DDoS" in set(t)


def test_multiclass_names_the_attack(attacks):
    X, t = attacks
    att = t != "Benign"
    model = stage2.MultiClass("xgb_balanced").fit(X[att], t[att])
    assert (model.predict(X[att]) == t[att]).all()


def test_one_vs_rest_can_answer_unknown(attacks):
    X, t = attacks
    model = stage2.OneVsRest(n_estimators=20).fit(X, t)
    pred = model.predict(X)
    assert (pred[t != "Benign"] == t[t != "Benign"]).all()
    assert (pred[t == "Benign"] == "Unknown").all()


def test_pipeline_only_names_flagged_flows(attacks):
    X, t = attacks

    class Detector:
        def predict_proba(self, X):
            p = (X["a"] > 50).astype(float).to_numpy()
            return np.column_stack([1 - p, p])

    class Namer:
        def predict(self, X):
            return np.full(len(X), "DDoS")

    pred = stage2.pipeline_predict(Detector(), Namer(), X, X)
    assert (pred[t == "Benign"] == "Benign").all()
    assert (pred[t != "Benign"] == "DDoS").all()


def test_totals_and_per_type():
    true = np.array(["Benign", "Benign", "DDoS", "DDoS", "Bot", "Bot"])
    pred = np.array(["Benign", "DDoS", "DDoS", "Bot", "Benign", "Unknown"])
    s = stage2.totals(true, pred)
    assert (s["attacks"], s["right type"], s["missed by stage 1"], s["flagged, unknown"]) == (4, 1, 1, 1)
    assert s["flagged, wrong type"] == 1
    assert s["benign flagged and named"] == 1
    t = stage2.per_type(true, pred)
    assert t.loc["Bot", "missed"] == 1 and t.loc["Bot", "unknown"] == 1
    assert t.loc["DDoS", "right type"] == 0.5
