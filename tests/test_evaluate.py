import numpy as np
import pytest

from nids.evaluate import MIN_TYPE_SIZE, evaluate


def test_metrics_on_a_known_case():
    labels = np.array(["Benign"] * 8 + ["DDoS"] * 4)
    y_true = (labels != "Benign").astype(int)
    y_pred = np.array([0] * 7 + [1] + [1, 1, 1, 0])
    r = evaluate(y_true, y_pred, y_pred.astype(float), labels)
    assert (r["tn"], r["fp"], r["fn"], r["tp"]) == (7, 1, 1, 3)
    assert r["recall_attaques"] == pytest.approx(0.75)
    assert r["precision_attaques"] == pytest.approx(0.75)
    assert r["taux_fausses_alertes"] == pytest.approx(1 / 8)
    assert r["per_type"]["DDoS"] == {"n": 4, "detectees": 3, "recall": 0.75}


def test_rare_types_are_excluded_from_the_per_type_mean():
    labels = np.array(["Benign"] * 10 + ["DDoS"] * MIN_TYPE_SIZE + ["Heartbleed"] * 3)
    y_true = (labels != "Benign").astype(int)
    y_pred = np.where(labels == "Heartbleed", 0, y_true)
    r = evaluate(y_true, y_pred, None, labels)
    assert r["recall_moyen_par_type"] == 1.0
    assert r["per_type"]["Heartbleed"]["recall"] == 0.0
    assert np.isnan(r["pr_auc"])
