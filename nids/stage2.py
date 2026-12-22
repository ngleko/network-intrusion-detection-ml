"""
Étape 2 : nommer l'attaque.

Le détecteur (étape 1, modèle final de nids/train.py) dit Benign ou Attack.
Chaque flux signalé comme attaque passe ensuite à l'étape 2, qui donne le type
d'attaque. Deux versions de l'étape 2 sont comparées :

- multi-classe : un seul modèle, entraîné uniquement sur les flux malveillants,
  qui choisit parmi les 13 types connus (version retenue) ;
- un-contre-tous : un modèle binaire par type (« ce type / pas ce type »),
  entraîné sur tous les flux. Si aucun modèle n'atteint 0,5, la réponse est
  « Unknown » (malveillant, type non reconnu).

Usage, depuis la racine du dépôt (après `python -m nids.train final`) :

    python -m nids.stage2 select    # compare les candidats sur la VALIDATION
    python -m nids.stage2 final     # réentraîne le modèle multi-classe retenu sur train + validation
    python -m nids.stage2 test      # évaluation UNIQUE du pipeline sur le test (verrouillée ensuite)
    python -m nids.stage2 unseen    # diagnostic : DDoS retiré de tout l'entraînement

Mêmes règles que pour le détecteur : même découpage, tous les choix sur la
validation, test évalué une seule fois. Si le verrou du test existe, `test`
ne choisit rien : il recalcule les prédictions et vérifie qu'elles redonnent
exactement le résultat verrouillé.
"""

from __future__ import annotations

import argparse
import json
import time

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score, precision_score, recall_score
from sklearn.preprocessing import LabelEncoder
from sklearn.utils.class_weight import compute_sample_weight
from xgboost import XGBClassifier

from . import config, data
from .evaluate import MIN_TYPE_SIZE
from .train import MODELS_DIR, RESULTS_DIR, load_final_model, make_model, spw_of

STAGE2_MODEL = MODELS_DIR / "stage2_model.json"
STAGE2_META = MODELS_DIR / "stage2_metadata.json"
LOCK_MULTI = MODELS_DIR / "test_evaluation_etape2.json"
LOCK_OVR = MODELS_DIR / "test_evaluation_etape2_un_contre_tous.json"
THRESHOLD = 0.5
OVR_CAP = 100  # plafond de scale_pos_weight retenu sur la validation (voir select)


# ----------------------------------------------------------------------
# Données
# ----------------------------------------------------------------------
def stage2_features(ds: data.Datasets) -> list:
    """
    Features de l'étape 2 : les 77 features moins les colonnes constantes sur le
    train (8 colonnes). Sans effet pour XGBoost, qui ne coupe jamais sur une
    colonne constante, mais cela change le tirage des features de RandomForest.
    """
    return [c for c in ds.features if ds.train.X[c].nunique() > 1]


def types_of(split: data.Split) -> np.ndarray:
    """Type de trafic de chaque ligne : le nom de l'attaque, ou « Benign »."""
    lab = split.meta[config.LABEL_COL].astype(str).to_numpy()
    return np.where(split.y == 1, lab, "Benign")


# ----------------------------------------------------------------------
# Modèles
# ----------------------------------------------------------------------
def _xgb(**kw):
    return XGBClassifier(
        max_depth=6, learning_rate=0.1, tree_method="hist", n_jobs=-1, random_state=config.RANDOM_STATE, **kw
    )


class MultiClass:
    """Un modèle, 13 sorties. Entraîné sur les flux malveillants seulement."""

    def __init__(self, kind: str = "xgb_balanced"):
        self.kind = kind

    def fit(self, X, t):
        self.le = LabelEncoder().fit(t)
        y = self.le.transform(t)
        if self.kind == "rf_balanced":
            self.m = RandomForestClassifier(
                n_estimators=100, class_weight="balanced", n_jobs=-1, random_state=config.RANDOM_STATE
            ).fit(X, y)
        elif self.kind == "xgb_balanced":
            self.m = _xgb(n_estimators=300).fit(X, y, sample_weight=compute_sample_weight("balanced", y))
        elif self.kind == "xgb_unweighted":
            self.m = _xgb(n_estimators=300).fit(X, y)
        else:
            raise ValueError(self.kind)
        return self

    def predict(self, X):
        return self.le.inverse_transform(self.m.predict(X))


class OneVsRest:
    """
    Un modèle binaire par type d'attaque, entraîné sur TOUS les flux :
    positif = ce type ; négatif = Benign + tous les autres types.
    Si le meilleur score est sous le seuil, la réponse est « Unknown ».
    """

    def __init__(self, max_spw=None, thr: float = THRESHOLD, n_estimators: int = 150):
        self.max_spw, self.thr, self.n_estimators = max_spw, thr, n_estimators

    def fit(self, X, t):
        self.types = sorted(set(t) - {"Benign"})
        self.models = {}
        for k in self.types:
            y = (t == k).astype(int)
            spw = 1.0 if self.max_spw is None else min((y == 0).sum() / (y == 1).sum(), self.max_spw)
            self.models[k] = _xgb(n_estimators=self.n_estimators, scale_pos_weight=spw).fit(X, y)
        return self

    def scores(self, X):
        return pd.DataFrame({k: m.predict_proba(X)[:, 1] for k, m in self.models.items()}, index=X.index)

    def predict(self, X, thr=None):
        s = self.scores(X)
        thr = self.thr if thr is None else thr
        return np.where(s.max(axis=1).to_numpy() >= thr, s.idxmax(axis=1).to_numpy(), "Unknown")


MULTI_CANDIDATES = {
    "RandomForest (balanced)": "rf_balanced",
    "XGBoost (balanced weights)": "xgb_balanced",
    "XGBoost (no weights)": "xgb_unweighted",
}
OVR_CANDIDATES = {"One-vs-rest, no weight": None, "One-vs-rest, weight capped at 100": 100}


# ----------------------------------------------------------------------
# Évaluation
# ----------------------------------------------------------------------
def pipeline_predict(stage1, stage2, X, X2) -> np.ndarray:
    """X : features de l'étape 1 ; X2 : mêmes lignes, features de l'étape 2."""
    flag = stage1.predict_proba(X)[:, 1] >= THRESHOLD
    out = np.full(len(X), "Benign", dtype=object)
    if flag.any():
        out[flag] = stage2.predict(X2[flag])
    return out


def stage2_alone(pred, true) -> tuple[dict, pd.DataFrame]:
    """Étape 2 seule, sur les flux qui sont réellement des attaques. « Unknown » compte comme faux."""
    labels = sorted(set(true))
    n = pd.Series(true).value_counts()
    big = [t for t in labels if n[t] >= MIN_TYPE_SIZE]
    tbl = pd.DataFrame(
        {
            "n": [int(n[t]) for t in labels],
            "recall": recall_score(true, pred, labels=labels, average=None, zero_division=0),
            "precision": precision_score(true, pred, labels=labels, average=None, zero_division=0),
        },
        index=labels,
    )
    res = {
        "right type rate": float((pred == true).mean()),
        "unknown rate": float((pred == "Unknown").mean()),
        "wrong type rate": float(((pred != true) & (pred != "Unknown")).mean()),
        "f1_macro_types": float(f1_score(true, pred, labels=big, average="macro", zero_division=0)),
        "mean_recall_per_type": float(tbl.loc[big, "recall"].mean()),
        "min_type_recall": float(tbl.loc[big, "recall"].min()),
    }
    return res, tbl


def per_type(true, pred) -> pd.DataFrame:
    """Pour chaque type : part bien nommée, manquées par l'étape 1, inconnues, mal nommées."""
    rows = []
    for k in sorted(set(true) - {"Benign"}):
        m = true == k
        n = int(m.sum())
        right = int((pred[m] == k).sum())
        missed = int((pred[m] == "Benign").sum())
        unk = int((pred[m] == "Unknown").sum())
        rows.append(
            {
                "type": k,
                "n": n,
                "right type": right / n,
                "missed": missed,
                "unknown": unk,
                "wrong type": n - right - missed - unk,
            }
        )
    return pd.DataFrame(rows).set_index("type")


def totals(true, pred) -> dict:
    """Ce que deviennent les vraies attaques, et les flux Benign signalés par l'étape 1."""
    att = true != "Benign"
    t, p = true[att], pred[att]
    n = int(att.sum())
    right = int((p == t).sum())
    missed = int((p == "Benign").sum())
    unk = int((p == "Unknown").sum())
    wrong = n - right - missed - unk
    ben = true == "Benign"
    return {
        "attacks": n,
        "right type": right,
        "missed by stage 1": missed,
        "flagged, unknown": unk,
        "flagged, wrong type": wrong,
        "right type rate": right / n,
        "wrong type rate": wrong / n,
        "benign flagged and named": int((ben & ~np.isin(pred, ["Benign", "Unknown"])).sum()),
        "benign flagged unknown": int((ben & (pred == "Unknown")).sum()),
    }


def e2e_summary(true, pred) -> dict:
    """Résumé du pipeline complet (Benign + types d'au moins 30 lignes)."""
    tbl = per_type(true, pred)
    big = [t for t in tbl.index if tbl.loc[t, "n"] >= MIN_TYPE_SIZE]
    return {
        "accuracy": float((pred == true).mean()),
        "f1_macro": float(f1_score(true, pred, labels=["Benign"] + big, average="macro", zero_division=0)),
        "mean_recall_per_type": float(tbl.loc[big, "right type"].mean()),
        "min_type_recall": float(tbl.loc[big, "right type"].min()),
        "false_alarms": int(((true == "Benign") & (pred != "Benign")).sum()),
        "benign_flows": int((true == "Benign").sum()),
    }


def confusion(true, pred) -> dict:
    """Matrice de confusion du pipeline, en dictionnaire {réel: {prédit: n}} (cases non nulles)."""
    cm = pd.crosstab(pd.Series(true, name="reel"), pd.Series(pred, name="predit"))
    return {r: {c: int(v) for c, v in row.items() if v} for r, row in cm.iterrows()}


def _tbl(df: pd.DataFrame) -> dict:
    return json.loads(df.to_json(orient="index"))


def _stage1_on_train(ds):
    """Détecteur de même configuration que le modèle final, entraîné sur le train seul."""
    meta = json.loads((MODELS_DIR / "metadata.json").read_text())
    m = make_model(meta["modele"], meta["params"], spw_of(ds.train.y))
    return m.fit(ds.train.X, ds.train.y)


# ----------------------------------------------------------------------
# 1. Sélection sur la validation
# ----------------------------------------------------------------------
def run_select() -> dict:
    t0 = time.time()
    ds = data.build_datasets(verbose=False)
    f2 = stage2_features(ds)
    t_tr, t_va = types_of(ds.train), types_of(ds.val)
    m_tr, m_va = ds.train.y == 1, ds.val.y == 1
    X2_tr, X2_va = ds.train.X[f2], ds.val.X[f2]

    # a) multi-classe : trois candidats, entraînés sur les attaques du train
    multi, multi_tables, fitted = {}, {}, {}
    for name, kind in MULTI_CANDIDATES.items():
        fitted[name] = MultiClass(kind).fit(X2_tr[m_tr], t_tr[m_tr])
        res, tbl = stage2_alone(fitted[name].predict(X2_va[m_va]), t_va[m_va])
        multi[name], multi_tables[name] = res, _tbl(tbl)
        print(f"{name:32s} {res}", flush=True)
    summary = pd.DataFrame(multi).T
    ranked = summary.assign(f1r=summary["f1_macro_types"].round(3)).sort_values(
        ["f1r", "mean_recall_per_type"], ascending=False
    )
    best_multi = ranked.index[0]

    # b) un-contre-tous : deux réglages de poids, entraînés sur tout le train
    ovr, ovr_fitted = {}, {}
    for name, cap in OVR_CANDIDATES.items():
        ovr_fitted[name] = OneVsRest(max_spw=cap).fit(X2_tr, t_tr)
        ovr[name], _ = stage2_alone(ovr_fitted[name].predict(X2_va[m_va]), t_va[m_va])
        print(f"{name:32s} {ovr[name]}", flush=True)
    s = pd.DataFrame(ovr).T
    best_ovr = (
        s.assign(f1r=s["f1_macro_types"].round(3))
        .sort_values(["f1r", "mean_recall_per_type"], ascending=False)
        .index[0]
    )
    sensibilite = {
        str(thr): stage2_alone(ovr_fitted[best_ovr].predict(X2_va[m_va], thr=thr), t_va[m_va])[0]
        for thr in [0.3, 0.5, 0.7, 0.9]
    }

    # c) pipeline complet sur la validation (détecteur entraîné sur le train)
    stage1 = _stage1_on_train(ds)
    pipe = {}
    for name, s2 in [(best_multi, fitted[best_multi]), (best_ovr, ovr_fitted[best_ovr])]:
        pred = pipeline_predict(stage1, s2, ds.val.X, X2_va)
        pipe[name] = {
            "totaux": totals(t_va, pred),
            "resume": e2e_summary(t_va, pred),
            "par_type": _tbl(per_type(t_va, pred)),
        }

    out = {
        "evalue_sur": "validation",
        "features_etape2": len(f2),
        "colonnes_constantes_retirees": [c for c in ds.features if c not in f2],
        "multi_classe": multi,
        "multi_classe_par_type": multi_tables,
        "multi_classe_retenu": best_multi,
        "un_contre_tous": ovr,
        "un_contre_tous_retenu": best_ovr,
        "sensibilite_seuil_un_contre_tous": sensibilite,
        "pipeline_validation": pipe,
        "secondes": round(time.time() - t0, 1),
    }
    RESULTS_DIR.mkdir(exist_ok=True)
    (RESULTS_DIR / "stage2_validation.json").write_text(json.dumps(out, indent=2, ensure_ascii=False, default=float))
    print(f"retenus : {best_multi} | {best_ovr}")
    return out


def _selected():
    sel = json.loads((RESULTS_DIR / "stage2_validation.json").read_text())
    return MULTI_CANDIDATES[sel["multi_classe_retenu"]], OVR_CANDIDATES[sel["un_contre_tous_retenu"]], sel


# ----------------------------------------------------------------------
# 2. Modèle final de l'étape 2 (multi-classe), utilisé par l'inférence
# ----------------------------------------------------------------------
def _trval(ds, f2):
    X = pd.concat([ds.train.X, ds.val.X], ignore_index=True)
    t = np.concatenate([types_of(ds.train), types_of(ds.val)])
    return X, X[f2], t


def train_final() -> dict:
    ds = data.build_datasets(verbose=False)
    f2 = stage2_features(ds)
    kind, _, sel = _selected()
    _, X2, t = _trval(ds, f2)
    att = t != "Benign"
    t0 = time.time()
    mc = MultiClass(kind).fit(X2[att], t[att])
    mc.m.save_model(STAGE2_MODEL)
    meta = {
        "modele": sel["multi_classe_retenu"],
        "entraine_sur": "attaques de train + validation",
        "lignes_entrainement": int(att.sum()),
        "classes": mc.le.classes_.tolist(),
        "features": f2,
        "temps_entrainement_s": round(time.time() - t0, 1),
    }
    STAGE2_META.write_text(json.dumps(meta, indent=2, ensure_ascii=False))
    print(f"Étape 2 finale : {meta['modele']} -> models/{STAGE2_MODEL.name}")
    return meta


def load_stage2():
    """Modèle multi-classe final : objet avec .predict(X) -> noms de types."""
    meta = json.loads(STAGE2_META.read_text())
    m = XGBClassifier()
    m.load_model(STAGE2_MODEL)
    mc = MultiClass()
    mc.m = m
    mc.le = LabelEncoder().fit(meta["classes"])
    return mc, meta


# ----------------------------------------------------------------------
# 3. Test unique (ou vérification du verrou)
# ----------------------------------------------------------------------
def _same(a: dict, b: dict, keys) -> bool:
    return all(abs(float(a[k]) - float(b[k])) < 1e-9 for k in keys)


def run_test() -> dict:
    ds = data.build_datasets(verbose=False)
    f2 = stage2_features(ds)
    _, cap, sel = _selected()
    stage1, _ = load_final_model()
    feats1 = json.loads((MODELS_DIR / "feature_columns.json").read_text())
    X1, X2 = ds.test.X[feats1], ds.test.X[f2]
    t_te = types_of(ds.test)

    # multi-classe : modèle final sauvegardé
    mc, _ = load_stage2()
    p_mc = pipeline_predict(stage1, mc, X1, X2)
    m_te = ds.test.y == 1
    s2_res, s2_tbl = stage2_alone(mc.predict(X2[m_te]), t_te[m_te])
    pipe = e2e_summary(t_te, p_mc)
    tbl_mc = per_type(t_te, p_mc)

    # un-contre-tous : réentraîné sur train + validation avec le réglage retenu
    _, X2_tv, t_tv = _trval(ds, f2)
    ovr = OneVsRest(max_spw=cap).fit(X2_tv, t_tv)
    p_ovr = pipeline_predict(stage1, ovr, X1, X2)
    tbl_ovr = per_type(t_te, p_ovr)
    tot = {"multiclass": totals(t_te, p_mc), "one_vs_rest": totals(t_te, p_ovr)}

    if LOCK_MULTI.exists() and LOCK_OVR.exists():
        lm, lo = json.loads(LOCK_MULTI.read_text()), json.loads(LOCK_OVR.read_text())
        ok_m = _same(pipe, lm["pipeline"], ["accuracy", "f1_macro", "mean_recall_per_type", "false_alarms"]) and _same(
            s2_res, {"right type rate": lm["stage2_alone"]["accuracy"]}, ["right type rate"]
        )
        ok_o = all(_same(tot[k], lo["totals"][k], list(lo["totals"][k])) for k in tot)
        assert ok_m and ok_o, "prédictions différentes des tests verrouillés"
        print("Verrous présents : les prédictions redonnent exactement les résultats verrouillés.")
    else:
        LOCK_MULTI.write_text(
            json.dumps(
                {
                    "stage2_model": sel["multi_classe_retenu"],
                    "pipeline": pipe,
                    "stage2_alone": {
                        "accuracy": s2_res["right type rate"],
                        "f1_macro_types": s2_res["f1_macro_types"],
                        "mean_recall_per_type": s2_res["mean_recall_per_type"],
                        "min_type_recall": s2_res["min_type_recall"],
                    },
                    "recall_per_type": tbl_mc["right type"].round(4).to_dict(),
                },
                indent=2,
            )
        )
        LOCK_OVR.write_text(
            json.dumps(
                {
                    "ovr_setting": sel["un_contre_tous_retenu"],
                    "totals": tot,
                    "right_type_per_type": {
                        "multiclass": tbl_mc["right type"].round(4).to_dict(),
                        "one_vs_rest": tbl_ovr["right type"].round(4).to_dict(),
                    },
                },
                indent=2,
                default=float,
            )
        )
        print("Test évalué une seule fois : résultats verrouillés.")

    # Détail du test (lu par les notebooks 09 et 10)
    out = {
        "pipeline_multi_classe": pipe,
        "etape2_seule_multi_classe": s2_res,
        "etape2_seule_par_type": _tbl(s2_tbl),
        "par_type_multi_classe": _tbl(tbl_mc),
        "par_type_un_contre_tous": _tbl(tbl_ovr),
        "totaux": tot,
        "confusion_multi_classe": confusion(t_te, p_mc),
        "confusion_un_contre_tous": confusion(t_te, p_ovr),
    }
    (RESULTS_DIR / "stage2_test_detail.json").write_text(json.dumps(out, indent=2, ensure_ascii=False, default=float))
    return out


# ----------------------------------------------------------------------
# 4. Diagnostic : un type d'attaque jamais vu (DDoS)
# ----------------------------------------------------------------------
def run_unseen(holdout: str = "DDoS") -> dict:
    ds = data.build_datasets(verbose=False)
    f2 = stage2_features(ds)
    kind, cap, _ = _selected()
    X1_tv, X2_tv, t_tv = _trval(ds, f2)
    y_tv = (t_tv != "Benign").astype(np.int8)
    keep = t_tv != holdout

    meta = json.loads((MODELS_DIR / "metadata.json").read_text())
    s1 = make_model(meta["modele"], meta["params"], spw_of(y_tv[keep])).fit(X1_tv[keep], y_tv[keep])
    att = keep & (y_tv == 1)
    mc = MultiClass(kind).fit(X2_tv[att], t_tv[att])
    ovr = OneVsRest(max_spw=cap).fit(X2_tv[keep], t_tv[keep])

    m = types_of(ds.test) == holdout
    X1, X2 = ds.test.X[m], ds.test.X[f2][m]
    flag = s1.predict_proba(X1)[:, 1] >= THRESHOLD
    out = {
        "type_retire": holdout,
        "flux_test": int(m.sum()),
        "signales_etape1": int(flag.sum()),
        "part_signalee": float(flag.mean()),
        "multi_classe": pd.Series(mc.predict(X2[flag])).value_counts().to_dict(),
        "un_contre_tous": pd.Series(ovr.predict(X2[flag])).value_counts().to_dict(),
    }
    print(out)
    (RESULTS_DIR / "stage2_unseen_ddos.json").write_text(json.dumps(out, indent=2, ensure_ascii=False, default=int))
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("etape", choices=["select", "final", "test", "unseen"])
    a = ap.parse_args()
    {"select": run_select, "final": train_final, "test": run_test, "unseen": run_unseen}[a.etape]()
