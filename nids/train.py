"""
Entraînement et sélection des modèles.

Usage, depuis la racine du dépôt :

    python -m nids.train grid --size small    # baselines + candidats, petite grille, sur la VALIDATION
    python -m nids.train grid --size full     # grille complète (plus longue), sur la VALIDATION
    python -m nids.train final                # réentraîne la meilleure config sur train + validation
    python -m nids.train test                 # évaluation UNIQUE sur le test (verrouillée ensuite)

Règle : la grille ne regarde que la validation. Le test n'est évalué
qu'une fois, sur le modèle final. Un fichier verrou empêche de le refaire par
erreur.
"""

from __future__ import annotations

import argparse
import itertools
import json
import platform
import time
from datetime import UTC, datetime

import joblib
import numpy as np
import pandas as pd
import sklearn
import xgboost
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler
from xgboost import XGBClassifier

from . import config, data
from .evaluate import evaluate, summary_line

RESULTS_DIR = config.ROOT / "results"
MODELS_DIR = config.ROOT / "models"
N_JOBS = -1


# ----------------------------------------------------------------------
# Modèles
# ----------------------------------------------------------------------
def slog32(x):
    """Transformation log signée, en float32 pour limiter la mémoire."""

    x = np.asarray(x, dtype=np.float32)
    return np.sign(x) * np.log1p(np.abs(x))


def make_model(name: str, params: dict, spw: float):
    """Construit un modèle. `spw` = n_benign / n_attack calculé sur le jeu d'entraînement."""

    p = dict(params)
    if name == "dummy":
        # Baseline plancher : prédit toujours la classe majoritaire (Benign)
        return DummyClassifier(strategy="most_frequent")

    if name == "logreg":
        # Baseline simple : modèle linéaire. Transformation log + standardisation
        # car les features ont des queues très longues.
        return make_pipeline(
            FunctionTransformer(slog32),
            StandardScaler(),
            LogisticRegression(alpha=1 / p.get("C", 1.0), class_weight="balanced", max_iter=300),
        )

    if name == "rf":
        return RandomForestClassifier(random_state=config.RANDOM_STATE, n_jobs=N_JOBS, **p)

    if name == "xgb":
        if p.get("scale_pos_weight") == "ratio":
            p["scale_pos_weight"] = spw
        return XGBClassifier(
            random_state=config.RANDOM_STATE, n_jobs=N_JOBS, tree_method="hist", eval_metric="logloss", **p
        )
    raise ValueError(name)


def _grid(**axes):
    keys = list(axes)
    return [dict(zip(keys, v, strict=True)) for v in itertools.product(*axes.values())]


GRIDS = {
    # Exécutée pendant la préparation (1 processeur) : volontairement réduite
    "small": [
        ("dummy", {}),
        ("logreg", {"C": 1.0}),
        *[
            ("rf", p)
            for p in _grid(
                n_estimators=[100], max_depth=[None, 20], class_weight=["balanced_subsample"], max_samples=[0.25]
            )
        ],
        *[
            ("xgb", p)
            for p in _grid(
                max_depth=[6, 10], n_estimators=[100, 300], learning_rate=[0.1], scale_pos_weight=["ratio", 1]
            )
        ],
    ],
    # Grille complète
    "full": [
        ("dummy", {}),
        *[("logreg", {"C": c}) for c in [0.1, 1.0, 10.0]],
        *[
            ("rf", p)
            for p in _grid(
                n_estimators=[100, 300],
                max_depth=[None, 20],
                min_samples_leaf=[1, 5],
                class_weight=[None, "balanced_subsample"],
            )
        ],
        *[
            ("xgb", p)
            for p in _grid(
                max_depth=[6, 8, 10], n_estimators=[100, 300], learning_rate=[0.05, 0.1], scale_pos_weight=["ratio", 1]
            )
        ],
    ],
}


def spw_of(y) -> float:
    y = np.asarray(y)
    return float((y == 0).sum() / (y == 1).sum())


def fit_predict(name, params, X_tr, y_tr, X_ev):
    model = make_model(name, params, spw_of(y_tr))
    t0 = time.time()
    model.fit(X_tr, y_tr)
    fit_s = time.time() - t0
    score = model.predict_proba(X_ev)[:, 1]
    pred = (score >= 0.5).astype(np.int8)
    return model, pred, score, fit_s


# ----------------------------------------------------------------------
# Comparaison sur la VALIDATION
# ----------------------------------------------------------------------
def run_grid(ds: data.Datasets, size: str = "small") -> pd.DataFrame:
    RESULTS_DIR.mkdir(exist_ok=True)
    csv = RESULTS_DIR / f"grid_{size}.csv"
    jsonl = RESULTS_DIR / f"grid_{size}_per_type.jsonl"
    done = set(pd.read_csv(csv)["run_id"]) if csv.exists() else set()  # reprise possible
    labels_val = ds.val.meta[config.LABEL_COL].astype(str).to_numpy()

    for i, (name, params) in enumerate(GRIDS[size], start=1):
        run_id = f"{name}-{json.dumps(params, sort_keys=True)}"
        if run_id in done:
            continue
        _, pred, score, fit_s = fit_predict(name, params, ds.train.X, ds.train.y, ds.val.X)
        r = evaluate(ds.val.y, pred, score, labels_val)

        print(f"[{i}/{len(GRIDS[size])}] {summary_line(name, r)} | {fit_s:.0f} s", flush=True)

        row = {
            "run_id": run_id,
            "modele": name,
            "params": json.dumps(params, sort_keys=True),
            "fit_secondes": round(fit_s, 1),
            **{k: v for k, v in r.items() if k != "per_type"},
        }
        pd.DataFrame([row]).to_csv(csv, mode="a", header=not csv.exists(), index=False)
        with open(jsonl, "a") as f:
            f.write(json.dumps({"run_id": run_id, "per_type": r["per_type"]}) + "\n")

    return pd.read_csv(csv)


def select_best(results: pd.DataFrame) -> pd.Series:
    """
    Règle de sélection : F1 macro sur la validation, puis recall moyen
    par type en cas d'égalité (à 0,001 près), puis le moins de fausses alertes.
    """

    r = results[results["modele"] != "dummy"].copy()
    r["_f1"] = r["f1_macro"].round(3)
    r = r.sort_values(["_f1", "recall_moyen_par_type", "taux_fausses_alertes"], ascending=[False, False, True])
    return r.iloc[0]


# ----------------------------------------------------------------------
# Modèle final et test unique
# ----------------------------------------------------------------------
def _versions():
    return {
        "python": platform.python_version(),
        "pandas": pd.__version__,
        "numpy": np.__version__,
        "scikit-learn": sklearn.__version__,
        "xgboost": xgboost.__version__,
    }


def train_final(ds: data.Datasets, size: str = "small") -> dict:
    """Réentraîne la meilleure configuration de la grille sur train + validation."""

    results = pd.read_csv(RESULTS_DIR / f"grid_{size}.csv")
    best = select_best(results)
    name, params = best["modele"], json.loads(best["params"])

    X = pd.concat([ds.train.X, ds.val.X], ignore_index=True)
    y = np.concatenate([ds.train.y, ds.val.y])
    model = make_model(name, params, spw_of(y))
    t0 = time.time()
    model.fit(X, y)
    fit_s = time.time() - t0

    MODELS_DIR.mkdir(exist_ok=True)
    if name == "xgb":
        model.save_model(MODELS_DIR / "model.json")
        model_file = "model.json"
    else:
        joblib.dump(model, MODELS_DIR / "model.joblib")
        model_file = "model.joblib"
    (MODELS_DIR / "feature_columns.json").write_text(json.dumps(ds.features, indent=2))

    meta = {
        "date_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "modele": name,
        "params": params,
        "fichier_modele": model_file,
        "scale_pos_weight_train_plus_val": spw_of(y) if name == "xgb" else None,
        "seuil_de_decision": 0.5,
        "entraine_sur": "train + validation",
        "lignes_entrainement": int(len(y)),
        "protocole": "split séquentiel par (fichier, type) 64/16/20",
        "selection": f"meilleure config de grid_{size}.csv "
        "(F1 macro arrondi, puis recall moyen par type, puis fausses alertes)",
        "metriques_validation": {
            k: (None if pd.isna(best[k]) else float(best[k]))
            for k in [
                "f1_macro",
                "recall_attaques",
                "precision_attaques",
                "taux_fausses_alertes",
                "recall_moyen_par_type",
                "pr_auc",
            ]
        },
        "n_features": len(ds.features),
        "random_state": config.RANDOM_STATE,
        "versions": _versions(),
        "temps_entrainement_s": round(fit_s, 1),
        "evaluation_test": None,
    }

    (MODELS_DIR / "metadata.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False))
    print(f"Modèle final : {name} {params} | entraîné en {fit_s:.0f} s -> models/{model_file}")

    return meta


def load_final_model():
    meta = json.loads((MODELS_DIR / "metadata.json").read_text())
    if meta["fichier_modele"] == "model.json":
        m = XGBClassifier()
        m.load_model(MODELS_DIR / "model.json")
    else:
        m = joblib.load(MODELS_DIR / "model.joblib")

    return m, meta


def evaluate_test_once(ds: data.Datasets, force: bool = False) -> dict:
    """Évaluation unique du modèle final sur le test. Verrouillée ensuite."""

    lock = MODELS_DIR / "test_evaluation.json"
    if lock.exists() and not force:
        raise RuntimeError(
            "Le test a déjà été évalué (models/test_evaluation.json). Le refaire après avoir "
            "changé le modèle reviendrait à choisir sur le test. Utilisez force=True "
            "seulement si c'est justifié."
        )

    model, meta = load_final_model()
    score = model.predict_proba(ds.test.X[json.loads((MODELS_DIR / "feature_columns.json").read_text())])[:, 1]
    pred = (score >= meta["seuil_de_decision"]).astype(np.int8)
    r = evaluate(ds.test.y, pred, score, ds.test.meta[config.LABEL_COL].astype(str).to_numpy())
    r["date_utc"] = datetime.now(UTC).isoformat(timespec="seconds")
    lock.write_text(json.dumps(r, indent=2, ensure_ascii=False))
    meta["evaluation_test"] = {k: v for k, v in r.items() if k != "per_type"}
    (MODELS_DIR / "metadata.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False))

    print(summary_line("TEST (unique)", r))

    return r


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("etape", choices=["grid", "final", "test"])
    ap.add_argument("--size", default="small", choices=list(GRIDS))
    args = ap.parse_args()
    ds = data.build_datasets(verbose=False)
    if args.etape == "grid":
        print(run_grid(ds, args.size).drop(columns=["run_id"]).to_string())
    elif args.etape == "final":
        train_final(ds, args.size)
    else:
        evaluate_test_once(ds)
