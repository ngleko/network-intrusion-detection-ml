import json

import numpy as np
import pandas as pd
import pytest
from xgboost import XGBClassifier

from nids import train


def grid_row(name, f1, per_type, false_alarms):
    return {
        "modele": name,
        "params": json.dumps({}),
        "f1_macro": f1,
        "recall_moyen_par_type": per_type,
        "taux_fausses_alertes": false_alarms,
    }


def test_selection_rule():
    results = pd.DataFrame(
        [
            grid_row("dummy", 0.999, 1.0, 0.0),  # la baseline n'est jamais retenue
            grid_row("rf", 0.99581, 0.886, 0.0005),
            grid_row("xgb", 0.99690, 0.913, 0.0010),  # égalité à 0,997 : départagée par le recall par type
            grid_row("xgb", 0.99670, 0.903, 0.0008),
            grid_row("xgb", 0.99660, 0.913, 0.0007),  # même recall par type : moins de fausses alertes
        ]
    )
    best = train.select_best(results)
    assert (best["f1_macro"], best["taux_fausses_alertes"]) == (0.99660, 0.0007)


def test_class_weight_balances_the_classes():
    assert train.spw_of([0, 0, 0, 0, 0, 0, 1, 1]) == 3.0


def test_xgboost_uses_the_class_ratio():
    model = train.make_model("xgb", {"max_depth": 6, "n_estimators": 300, "scale_pos_weight": "ratio"}, 5.71)
    assert isinstance(model, XGBClassifier)
    assert model.get_params()["scale_pos_weight"] == 5.71


def test_unknown_model():
    with pytest.raises(ValueError):
        train.make_model("svm", {}, 1.0)


def test_signed_log_transform():
    assert np.allclose(train.slog32([-np.e + 1, 0, np.e - 1]), [-1, 0, 1])


def test_test_set_is_evaluated_only_once(tmp_path, monkeypatch):
    (tmp_path / "test_evaluation.json").write_text("{}")
    monkeypatch.setattr(train, "MODELS_DIR", tmp_path)
    with pytest.raises(RuntimeError, match="déjà été évalué"):
        train.evaluate_test_once(ds=None)
