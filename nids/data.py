"""
Préparation des données CICIDS2017.

Pipeline :

1. load_raw()          : charge les 8 fichiers dans un ordre alphabétique
                         et ajoute deux colonnes de traçabilité : Source et Position.
2. assign_sets()       : découpe chaque (fichier, type de trafic) dans l'ordre
                         d'origine des lignes : 64 % train / 16 % validation / 20 % test.
3. build_datasets()    : nettoie chaque jeu (NaN/Infinity, doublons internes), puis
                         retire de la validation les lignes identiques au train,
                         et du test les lignes identiques au train ou à la validation.

L'objectif est de permettre que deux exécutions donnent le même résultat.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from . import config

SETS = ("train", "val", "test")


# ----------------------------------------------------------------------
# 1. Chargement
# ----------------------------------------------------------------------
def list_data_files(data_dir=None) -> list:
    """
    Liste triée des fichiers parquet. Le tri garantit le même ordre de
    lecture sur toutes les machines (glob seul renvoie un ordre variable).
    """

    data_dir = config.DATA_DIR if data_dir is None else data_dir

    files = sorted(Path(data_dir).glob(config.FILE_PATTERN))
    if len(files) != config.EXPECTED_N_FILES:
        raise FileNotFoundError(
            f"{len(files)} fichier(s) '{config.FILE_PATTERN}' trouvé(s) dans {data_dir}, "
            f"{config.EXPECTED_N_FILES} attendus. Lancez data/download.py ou vérifiez le chemin."
        )

    return files


def load_raw(data_dir=None, verbose: bool = True) -> pd.DataFrame:
    """
    Charge tous les fichiers, sans rien supprimer ni réordonner.

    Colonnes ajoutées (métadonnées, jamais utilisées comme features) :
    - Source   : nom court du fichier d'origine, ex. "DoS-Wednesday"
    - Position : numéro de la ligne dans son fichier (0, 1, 2...)
    """

    parts = []
    for f in list_data_files(data_dir):
        df = pd.read_parquet(f)
        df.columns = df.columns.str.strip()
        df[config.LABEL_COL] = df[config.LABEL_COL].astype(str).str.strip().str.replace("\ufffd", "-", regex=False)
        df[config.SOURCE_COL] = "-".join(f.name.split("-")[:2])
        df[config.POSITION_COL] = np.arange(len(df), dtype=np.int64)
        parts.append(df)

        if verbose:
            print(f"  {f.name:45s} {len(df):>9,} lignes".replace(",", " "))

    raw = pd.concat(parts, ignore_index=True)
    raw[config.SOURCE_COL] = raw[config.SOURCE_COL].astype("category")
    raw[config.LABEL_COL] = raw[config.LABEL_COL].astype("category")

    return raw


def feature_columns(df: pd.DataFrame) -> list:
    """
    Les features = toutes les colonnes sauf le label et les métadonnées.
    Liste explicite plutôt que select_dtypes : Position est numérique et
    serait sinon prise pour une feature (ce serait une fuite).
    """

    return [c for c in df.columns if c not in config.META_COLS]


def is_attack(labels) -> np.ndarray:
    """0 = Benign, 1 = n'importe quel type d'attaque."""

    lab = pd.Series(labels).astype(str).str.strip().str.lower()
    return (lab != config.BENIGN_LABEL).to_numpy(dtype=np.int8)


# ----------------------------------------------------------------------
# 2. Découpage
# ----------------------------------------------------------------------
def _cut_points(n: np.ndarray) -> tuple:
    """
    Pour un groupe de n lignes, renvoie (c1, c2) :
    rang < c1 -> train ; c1 <= rang < c2 -> validation ; rang >= c2 -> test.
    Garantit au moins 1 ligne dans chaque jeu dès que n >= 3.
    """

    c1 = np.floor(n * config.TRAIN_FRACTION).astype(np.int64)
    c2 = np.floor(n * (config.TRAIN_FRACTION + config.VAL_FRACTION)).astype(np.int64)
    big = n >= 3
    c1 = np.where(big, np.maximum(c1, 1), c1)
    c2 = np.where(big, np.clip(np.maximum(c2, c1 + 1), None, n - 1), c2)
    c1 = np.where(big, np.minimum(c1, c2 - 1), c1)
    # n == 2 : 1 train, 0 validation, 1 test ; n == 1 : train uniquement
    c1 = np.where(n == 2, 1, np.where(n == 1, 1, c1))
    c2 = np.where(n == 2, 1, np.where(n == 1, 1, c2))

    return c1, c2


def assign_sets(raw: pd.DataFrame) -> np.ndarray:
    """
    Attribue 'train', 'val' ou 'test' à chaque ligne.

    Le découpage se fait dans chaque groupe (fichier, type de trafic), dans
    l'ordre d'origine des lignes (Position croissante), sans mélange.
    """

    keys = [config.SOURCE_COL, config.LABEL_COL]
    grp = raw.groupby(keys, observed=True, sort=False)
    rank = grp.cumcount().to_numpy()  # rang dans le groupe (ordre d'origine)
    size = grp[config.POSITION_COL].transform("size").to_numpy()
    c1, c2 = _cut_points(size)
    out = np.where(rank < c1, "train", np.where(rank < c2, "val", "test"))

    return out


# ----------------------------------------------------------------------
# 3. Nettoyage et retrait des doublons
# ----------------------------------------------------------------------
def _hash_features(X: pd.DataFrame) -> np.ndarray:
    return pd.util.hash_pandas_object(X, index=False).to_numpy()


def _hash_rows(h_feat: np.ndarray, labels: pd.Series) -> np.ndarray:
    """Empreinte d'une ligne complète (features + label)."""

    h_lab = pd.util.hash_array(labels.astype(str).to_numpy(dtype=object))
    with np.errstate(over="ignore"):
        return h_feat ^ (h_lab * np.uint64(0x9E3779B97F4A7C15))


@dataclass
class Split:
    """Un jeu de données prêt à l'emploi."""

    X: pd.DataFrame  # les 77 features, rien d'autre
    y: np.ndarray  # 0 = Benign, 1 = Attack
    meta: pd.DataFrame  # Label (type précis), Source, Position : pour l'analyse uniquement
    feature_hash: np.ndarray = field(repr=False)  # empreinte des features (diagnostics)

    def __len__(self):
        return len(self.y)


@dataclass
class Datasets:
    train: Split
    val: Split
    test: Split
    features: list
    report: dict

    def __getitem__(self, name):
        return getattr(self, name)


def build_datasets(data_dir=None, verbose: bool = True, assign=None) -> Datasets:
    """
    Construit train / validation / test.

    `assign` permet d'utiliser un autre protocole de découpage (ex. holdout par
    épisode) : c'est une fonction qui reçoit les données brutes et renvoie
    'train', 'val' ou 'test' pour chaque ligne. Le nettoyage reste identique.
    """
    if verbose:
        print("Chargement des fichiers (ordre alphabétique) :")
    raw = load_raw(data_dir, verbose=verbose)
    feats = feature_columns(raw)
    sets = (assign or assign_sets)(raw)

    report = {
        "n_rows_raw": len(raw),
        "n_features": len(feats),
        "steps": {},
        "nan_removed_by_label": {},
        "within_dup_by_label": {},
        "cross_dup_by_label": {},
    }

    kept = {}
    for s in SETS:
        sub = raw.loc[sets == s]
        n0 = len(sub)

        # a) valeurs manquantes ou infinies
        bad = sub[feats].replace([np.inf, -np.inf], np.nan).isna().any(axis=1).to_numpy()
        report["nan_removed_by_label"][s] = sub.loc[bad, config.LABEL_COL].value_counts().loc[lambda v: v > 0].to_dict()
        sub = sub.loc[~bad]
        n1 = len(sub)

        # b) doublons exacts à l'intérieur du jeu (features + label identiques)
        h_feat = _hash_features(sub[feats])
        h_row = _hash_rows(h_feat, sub[config.LABEL_COL])
        dup = pd.Series(h_row).duplicated().to_numpy()
        report["within_dup_by_label"][s] = sub.loc[dup, config.LABEL_COL].value_counts().loc[lambda v: v > 0].to_dict()
        kept[s] = {"df": sub.loc[~dup], "h_feat": h_feat[~dup], "h_row": h_row[~dup]}
        report["steps"][s] = {"initial": n0, "apres_nan": n1, "apres_doublons_internes": n1 - int(dup.sum())}

    # c) doublons entre jeux : la validation ne doit rien contenir du train,
    #    le test ne doit rien contenir du train ni de la validation
    seen = kept["train"]["h_row"]
    for s in ("val", "test"):
        cross = np.isin(kept[s]["h_row"], seen)
        report["cross_dup_by_label"][s] = (
            kept[s]["df"].loc[cross, config.LABEL_COL].value_counts().loc[lambda v: v > 0].to_dict()
        )
        for k in ("h_feat", "h_row"):
            kept[s][k] = kept[s][k][~cross]
        kept[s]["df"] = kept[s]["df"].loc[~cross]
        report["steps"][s]["apres_doublons_entre_jeux"] = len(kept[s]["df"])
        seen = np.concatenate([seen, kept[s]["h_row"]])  # le test est aussi comparé à la validation
    report["steps"]["train"]["apres_doublons_entre_jeux"] = len(kept["train"]["df"])
    del raw

    splits = {}
    for s in SETS:
        df = kept[s]["df"].reset_index(drop=True)
        splits[s] = Split(
            X=df[feats],
            y=is_attack(df[config.LABEL_COL]),
            meta=df[config.META_COLS].copy(),
            feature_hash=kept[s]["h_feat"],
        )

    per_type = (
        pd.DataFrame({s: splits[s].meta[config.LABEL_COL].astype(str).value_counts() for s in SETS})
        .fillna(0)
        .astype(int)
    )
    per_type["total"] = per_type.sum(axis=1)
    report["per_type"] = per_type.sort_values("total", ascending=False)
    report["steps"] = pd.DataFrame(report["steps"]).T

    if verbose:
        print("\nTailles des jeux à chaque étape :")
        print(report["steps"].to_string())

    return Datasets(train=splits["train"], val=splits["val"], test=splits["test"], features=feats, report=report)
