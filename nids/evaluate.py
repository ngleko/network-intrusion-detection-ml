"""
Évaluation des modèles.

Une seule fonction, evaluate(), utilisée pour la validation comme pour le test.
Elle renvoie un dictionnaire plat, facile à enregistrer dans un CSV.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from . import config

MIN_TYPE_SIZE = 30  # en dessous, le recall d'un type n'est pas interprétable seul


def evaluate(y_true, y_pred, y_score, labels) -> dict:
    """
    y_true  : 0/1 réels
    y_pred  : 0/1 prédits (seuil 0,5)
    y_score : score d'attaque (probabilité prédite), pour PR-AUC et ROC-AUC
    labels  : type de trafic texte de chaque ligne (Benign, DDoS, ...)
    """
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    labels = np.asarray(labels).astype(str)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()

    per_type = {}
    for lab in sorted(pd.unique(labels)):
        if lab.strip().lower() == config.BENIGN_LABEL:
            continue
        m = labels == lab
        per_type[lab] = {"n": int(m.sum()), "detectees": int(y_pred[m].sum()), "recall": float(y_pred[m].mean())}
    interp = [v["recall"] for v in per_type.values() if v["n"] >= MIN_TYPE_SIZE]

    has_score = y_score is not None and len(np.unique(y_score)) > 1

    return {
        "f1_macro": f1_score(y_true, y_pred, average="macro"),
        "recall_attaques": recall_score(y_true, y_pred, zero_division=0),
        "precision_attaques": precision_score(y_true, y_pred, zero_division=0),
        "taux_fausses_alertes": fp / (fp + tn),
        "recall_moyen_par_type": float(np.mean(interp)) if interp else 0.0,
        "recall_min_par_type": float(np.min(interp)) if interp else 0.0,
        "pr_auc": average_precision_score(y_true, y_score) if has_score else float("nan"),
        "roc_auc": roc_auc_score(y_true, y_score) if has_score else float("nan"),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
        "per_type": per_type,
    }


def per_type_table(results: dict) -> pd.DataFrame:
    """Tableau type × modèle du recall, à partir de {nom_du_modèle: sortie de evaluate()}."""

    cols = {}
    for name, r in results.items():
        cols[name] = {t: v["recall"] for t, v in r["per_type"].items()}
    t = pd.DataFrame(cols)
    any_r = next(iter(results.values()))
    t.insert(0, "n", pd.Series({k: v["n"] for k, v in any_r["per_type"].items()}))

    return t.sort_values("n", ascending=False)


def summary_line(name: str, r: dict) -> str:
    return (
        f"{name:28s} F1 macro {r['f1_macro']:.4f} | recall {r['recall_attaques']:.4f} | "
        f"précision {r['precision_attaques']:.4f} | FA {r['taux_fausses_alertes']:.4%} | "
        f"recall moyen/type {r['recall_moyen_par_type']:.4f} (min {r['recall_min_par_type']:.3f}) | "
        f"PR-AUC {r['pr_auc']:.4f}"
    )
