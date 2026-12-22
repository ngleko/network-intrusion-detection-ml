"""Le protocole complet sur données synthétiques : grille sur la validation, modèle final, test unique."""

import json

import pytest

from nids import train


@pytest.fixture
def workdir(tmp_path, monkeypatch):
    monkeypatch.setattr(train, "RESULTS_DIR", tmp_path / "results")
    monkeypatch.setattr(train, "MODELS_DIR", tmp_path / "models")
    monkeypatch.setitem(
        train.GRIDS,
        "small",
        [
            ("dummy", {}),
            ("logreg", {"C": 1.0}),
            ("xgb", {"max_depth": 3, "n_estimators": 20, "learning_rate": 0.1, "scale_pos_weight": "ratio"}),
        ],
    )
    return tmp_path


def test_grid_final_model_and_single_test(ds, workdir):
    grid = train.run_grid(ds)
    assert list(grid["modele"]) == ["dummy", "logreg", "xgb"]
    assert grid.set_index("modele").loc["dummy", "recall_attaques"] == 0

    meta = train.train_final(ds)
    assert meta["lignes_entrainement"] == len(ds.train) + len(ds.val)
    assert (workdir / "models" / "feature_columns.json").exists()

    result = train.evaluate_test_once(ds)
    assert result["recall_attaques"] > 0.9
    saved = json.loads((workdir / "models" / "metadata.json").read_text())
    assert saved["evaluation_test"]["f1_macro"] == pytest.approx(result["f1_macro"])

    with pytest.raises(RuntimeError, match="déjà été évalué"):
        train.evaluate_test_once(ds)


def test_grid_resumes_without_retraining(ds, workdir):
    train.run_grid(ds)
    assert len(train.run_grid(ds)) == 3
