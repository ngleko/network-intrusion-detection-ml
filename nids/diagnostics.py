"""
Diagnostics de fuite et de qualité des jeux.

- coverage_table()           -> chaque type d'attaque est-il présent partout ?
- class_balance()            -> proportions Benign / Attack par jeu
- label_conflicts()          -> mêmes features, label différent
- near_duplicates_by_type()  -> quasi-doublons des attaques
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

from . import config
from .data import SETS, Datasets


def slog(x):
    """
    Transformation log signée : sign(x) * log(1 + |x|).
    Les features ont des queues très longues (quelques valeurs énormes) :
    sans cette transformation, la standardisation écrase presque toutes les
    distances vers zéro et le diagnostic devient trompeur.
    """

    x = np.asarray(x, dtype=np.float64)
    return np.sign(x) * np.log1p(np.abs(x))


def coverage_table(ds: Datasets) -> pd.DataFrame:
    """
    Nombre de lignes de chaque type dans chaque jeu, avec un signal si un
    type est absent d'un jeu ou trop rare pour être interprété (< 30 lignes).
    """

    t = ds.report["per_type"].copy()
    t["absent_de"] = t[list(SETS)].apply(lambda r: ", ".join(s for s in SETS if r[s] == 0) or "-", axis=1)
    t["test_interpretable"] = np.where(t["test"] >= 30, "oui", "non (< 30)")

    return t


def class_balance(ds: Datasets) -> pd.DataFrame:
    rows = {}
    for s in SETS:
        y = ds[s].y
        rows[s] = {
            "lignes": len(y),
            "benign": int((y == 0).sum()),
            "attack": int((y == 1).sum()),
            "part_attack": round(float(y.mean()), 4),
        }
    t = pd.DataFrame(rows).T
    n_b, n_a = t.loc["train", "benign"], t.loc["train", "attack"]
    print(f"scale_pos_weight (train) = n_benign / n_attack = {n_b / n_a:.4f}")

    return t


def label_conflicts(ds: Datasets) -> pd.DataFrame:
    """
    Lignes de validation ou de test dont les features sont identiques à une
    ligne du train, mais avec un label différent. Ces lignes sont
    impossibles à classer correctement : c'est du bruit d'étiquetage.
    """

    tr = pd.DataFrame(
        {"h": ds.train.feature_hash, "label_train": ds.train.meta[config.LABEL_COL].astype(str).to_numpy()}
    ).drop_duplicates()
    rows = []
    for s in ("val", "test"):
        q = pd.DataFrame({"h": ds[s].feature_hash, "label": ds[s].meta[config.LABEL_COL].astype(str).to_numpy()})
        m = q.merge(tr, on="h", how="inner")
        m = m[m["label"] != m["label_train"]]
        for (a, b), n in m.groupby(["label", "label_train"]).size().items():
            rows.append({"jeu": s, "label_dans_ce_jeu": a, "label_dans_train": b, "lignes": int(n)})
    return pd.DataFrame(rows, columns=["jeu", "label_dans_ce_jeu", "label_dans_train", "lignes"])


def near_duplicates_by_type(
    ds: Datasets,
    which: str = "test",
    threshold: float = config.NEAR_DUP_THRESHOLD,
    max_per_type: int = 2000,
) -> pd.DataFrame:
    """
    Pour chaque type d'attaque du jeu `which` : part des lignes dont la plus
    proche attaque du TRAIN (toutes, pas un échantillon) est à une distance
    inférieure à `threshold`, dans l'espace log + standardisé.

    Interprétation : une part élevée ne prouve pas une
    erreur de découpage. Pour certains outils d'attaque, les flux sont presque
    identiques du début à la fin de l'attaque (redondance intrinsèque).
    """

    ref = slog(ds.train.X.to_numpy()[ds.train.y == 1])
    scaler = StandardScaler().fit(ref)
    nn = NearestNeighbors(n_neighbors=1, algorithm="brute").fit(scaler.transform(ref).astype(np.float32))

    target = ds[which]
    labels = target.meta[config.LABEL_COL].astype(str).to_numpy()
    X = target.X.to_numpy()
    rng = np.random.default_rng(config.RANDOM_STATE)
    rows = []
    for lab in sorted(pd.unique(labels[target.y == 1])):
        idx = np.where(labels == lab)[0]
        if len(idx) > max_per_type:
            idx = np.sort(rng.choice(idx, max_per_type, replace=False))
        d = nn.kneighbors(scaler.transform(slog(X[idx])).astype(np.float32))[0][:, 0]
        rows.append(
            {
                "type": lab,
                "lignes_mesurees": len(idx),
                f"part_quasi_doublons(<{threshold})": round(float((d < threshold).mean()), 4),
                "distance_mediane": round(float(np.median(d)), 4),
            }
        )

    return pd.DataFrame(rows)
