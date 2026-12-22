"""
Analyses complémentaires du détecteur (étape 1).

Usage, depuis la racine du dépôt :

    python -m nids.analysis errors      # les erreurs du modèle final sur le test sont-elles « spéciales » ?
    python -m nids.analysis episodes    # benchmark B, détection d'une NOUVELLE session d'un type connu
    python -m nids.analysis unseen      # benchmark C, détection de types d'attaque JAMAIS VUS
    python -m nids.analysis ablation    # le modèle dépend-il d'une seule feature ? (validation)
    python -m nids.analysis splits      # comparaison avec trois découpages courants (fuites)

Règle : aucune de ces analyses ne modifie le modèle final ni ne réévalue
le test pour choisir quoi que ce soit.
"""

from __future__ import annotations

import argparse
import json
import time

import numpy as np
import pandas as pd
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

from . import config, data
from .evaluate import evaluate, summary_line
from .train import MODELS_DIR, RESULTS_DIR, load_final_model, make_model
from .train import slog32 as slog

# Deux lignes d'un même type d'attaque séparées par au moins EPISODE_GAP flux
# d'un autre type appartiennent à deux épisodes (sessions) différents.
EPISODE_GAP = 10_000
# Un type n'est retenu que si ses épisodes sont assez grands pour former
# un vrai entraînement et un vrai test (pas d'épisode de quelques lignes isolées).
MIN_TEST_EPISODE = 30  # le dernier épisode doit compter au moins 30 lignes
MIN_TRAIN_SHARE = 0.10  # les épisodes précédents doivent couvrir au moins 10 % du type


def _final_config():
    meta = json.loads((MODELS_DIR / "metadata.json").read_text())
    return meta["modele"], meta["params"]


def _nn(ref: np.ndarray, scaler: StandardScaler):
    return NearestNeighbors(n_neighbors=1, algorithm="brute").fit(scaler.transform(slog(ref)).astype(np.float32))


def _dist(nn, scaler, X: np.ndarray) -> np.ndarray:
    if len(X) == 0:
        return np.array([])
    return nn.kneighbors(scaler.transform(slog(X)).astype(np.float32))[0][:, 0]


# ----------------------------------------------------------------------
# Holdout par épisode (benchmark B)
# ----------------------------------------------------------------------
def episode_ids(positions: np.ndarray) -> np.ndarray:
    """positions triées -> numéro d'épisode (0, 1, 2...) de chaque ligne."""
    gaps = np.diff(positions)
    return np.concatenate([[0], np.cumsum(gaps >= EPISODE_GAP)])


EPISODE_TABLE: list = []


def episode_holdout_sets(raw: pd.DataFrame) -> np.ndarray:
    """
    Protocole B :
    - type d'attaque avec au moins 2 épisodes : le DERNIER épisode va en test,
      tous les autres en train ;
    - type à 1 seul épisode, et Benign : découpage séquentiel 80/20, comme le
      modèle final (train + validation = 80 %).
    """

    EPISODE_TABLE.clear()
    sets = np.empty(len(raw), dtype=object)
    pos_all = raw[config.POSITION_COL].to_numpy()
    groups = raw.groupby([config.SOURCE_COL, config.LABEL_COL], observed=True).indices
    for (src, lab), idx in groups.items():
        idx = np.sort(idx)
        n = len(idx)
        is_att = str(lab).strip().lower() != config.BENIGN_LABEL
        ep = episode_ids(pos_all[idx]) if is_att else np.zeros(n, dtype=int)
        n_ep = int(ep.max()) + 1
        last_size = int((ep == ep.max()).sum())
        valide = n_ep >= 2 and last_size >= MIN_TEST_EPISODE and (n - last_size) / n >= MIN_TRAIN_SHARE
        if valide:
            last = ep == ep.max()
            sets[idx[last]] = "test"
            sets[idx[~last]] = "train"
            mode, n_test = "dernier épisode en test", int(last.sum())
        else:
            c = min(max(int(n * 0.8), 1), n - 1) if n >= 2 else n
            sets[idx[:c]] = "train"
            sets[idx[c:]] = "test"
            mode, n_test = "séquentiel 80/20", n - c
        if n_ep >= 2 and not valide:
            mode += " (épisodes trop déséquilibrés pour un holdout)"
        EPISODE_TABLE.append(
            {
                "fichier": str(src),
                "type": str(lab),
                "lignes": n,
                "episodes": n_ep,
                "tailles_episodes": np.bincount(ep).tolist() if is_att else [n],
                "protocole": mode,
                "lignes_test_avant_nettoyage": n_test,
            }
        )
    return sets


def run_episode_holdout() -> dict:
    t0 = time.time()
    ds = data.build_datasets(verbose=False, assign=episode_holdout_sets)
    name, params = _final_config()
    model = make_model(name, params, float((ds.train.y == 0).sum() / (ds.train.y == 1).sum()))
    model.fit(ds.train.X, ds.train.y)
    score = model.predict_proba(ds.test.X)[:, 1]
    pred = (score >= 0.5).astype(np.int8)
    labels = ds.test.meta[config.LABEL_COL].astype(str).to_numpy()
    r = evaluate(ds.test.y, pred, score, labels)
    print(summary_line("Benchmark B (épisodes)", r))

    # Nouveauté des épisodes retenus : distance à l'attaque la plus proche du train
    ref = ds.train.X.to_numpy(dtype=np.float32)[ds.train.y == 1]
    scaler = StandardScaler().fit(slog(ref))
    nn = _nn(ref, scaler)
    multi = {e["type"] for e in EPISODE_TABLE if e["protocole"] == "dernier épisode en test"}
    nouveaute = {}
    rng = np.random.default_rng(config.RANDOM_STATE)
    for lab in sorted(multi):
        idx = np.where(labels == lab)[0]
        if len(idx) > 2000:
            idx = np.sort(rng.choice(idx, 2000, replace=False))
        d = _dist(nn, scaler, ds.test.X.to_numpy(dtype=np.float32)[idx])
        nouveaute[lab] = {
            "n": int(len(idx)),
            "part_quasi_doublons": float((d < config.NEAR_DUP_THRESHOLD).mean()),
            "distance_mediane": float(np.median(d)),
        }

    a = json.loads((MODELS_DIR / "test_evaluation.json").read_text())["per_type"]
    comparaison = {
        lab: {
            "recall_A_test_officiel": a[lab]["recall"],
            "n_A": a[lab]["n"],
            "recall_B": r["per_type"][lab]["recall"],
            "n_B": r["per_type"][lab]["n"],
        }
        for lab in sorted(multi)
        if lab in r["per_type"] and lab in a
    }
    out = {
        "protocole": "B — dernier épisode de chaque type multi-épisodes en test",
        "ecart_episode": EPISODE_GAP,
        "min_lignes_dernier_episode": MIN_TEST_EPISODE,
        "min_part_train": MIN_TRAIN_SHARE,
        "modele": name,
        "params": params,
        "tailles": {s: int(len(ds[s])) for s in data.SETS},
        "episodes": EPISODE_TABLE.copy(),
        "types_multi_episodes": sorted(multi),
        "metriques": {k: v for k, v in r.items() if k != "per_type"},
        "per_type": r["per_type"],
        "nouveaute_episodes_test": nouveaute,
        "comparaison_A_B": comparaison,
        "secondes": round(time.time() - t0, 1),
    }
    RESULTS_DIR.mkdir(exist_ok=True)
    (RESULTS_DIR / "benchmark_B_episodes.json").write_text(json.dumps(out, indent=2, ensure_ascii=False))
    return out


# ----------------------------------------------------------------------
# Analyse des erreurs du modèle final (test verrouillé)
# ----------------------------------------------------------------------
def run_error_analysis() -> dict:
    t0 = time.time()
    ds = data.build_datasets(verbose=False)
    model, meta = load_final_model()
    feats = json.loads((MODELS_DIR / "feature_columns.json").read_text())
    Xte = ds.test.X[feats]
    score = model.predict_proba(Xte)[:, 1]
    pred = (score >= meta["seuil_de_decision"]).astype(np.int8)
    y = ds.test.y
    labels = ds.test.meta[config.LABEL_COL].astype(str).to_numpy()

    # Cohérence avec le résultat verrouillé
    lock = json.loads((MODELS_DIR / "test_evaluation.json").read_text())
    fp_i = np.where((pred == 1) & (y == 0))[0]
    fn_i = np.where((pred == 0) & (y == 1))[0]
    assert len(fp_i) == lock["fp"] and len(fn_i) == lock["fn"], "prédictions différentes du test verrouillé"

    rng = np.random.default_rng(config.RANDOM_STATE)
    tp_all = np.where((pred == 1) & (y == 1))[0]
    tn_all = np.where((pred == 0) & (y == 0))[0]
    tp_i = np.sort(rng.choice(tp_all, 3000, replace=False))
    tn_i = np.sort(rng.choice(tn_all, 3000, replace=False))

    # Ce que le modèle a vu : train + validation
    X_seen = pd.concat([ds.train.X, ds.val.X], ignore_index=True)[feats].to_numpy(dtype=np.float32)
    y_seen = np.concatenate([ds.train.y, ds.val.y])
    sample = rng.choice(len(X_seen), 300_000, replace=False)
    scaler = StandardScaler().fit(slog(X_seen[sample]))
    nn_att = _nn(X_seen[y_seen == 1], scaler)
    nn_ben = _nn(X_seen[y_seen == 0], scaler)
    del X_seen

    Xa = Xte.to_numpy(dtype=np.float32)
    groups = {
        "FN (attaque manquée)": fn_i,
        "TP (attaque détectée, échantillon)": tp_i,
        "FP (fausse alerte)": fp_i,
        "TN (benign correct, échantillon)": tn_i,
    }
    dist = {g: (_dist(nn_att, scaler, Xa[i]), _dist(nn_ben, scaler, Xa[i])) for g, i in groups.items()}

    # Conflits d'étiquette : features identiques à une ligne vue de l'autre classe
    h_seen = np.concatenate([ds.train.feature_hash, ds.val.feature_hash])
    seen_att = set(h_seen[y_seen == 1].tolist())
    seen_ben = set(h_seen[y_seen == 0].tolist())
    h_te = ds.test.feature_hash
    conflit_fn = int(sum(h in seen_ben for h in h_te[fn_i]))
    conflit_fp = int(sum(h in seen_att for h in h_te[fp_i]))

    def resume(g, idx):
        da, db = dist[g]
        s = score[idx]
        return {
            "n": int(len(idx)),
            "score_median": float(np.median(s)),
            "part_score_entre_0.2_et_0.8": float(((s > 0.2) & (s < 0.8)).mean()),
            "dist_mediane_attaque_vue": float(np.median(da)),
            "dist_mediane_benign_vu": float(np.median(db)),
            "part_plus_proche_d_un_benign": float((db < da).mean()),
            "part_loin_de_tout(>1)": float(((da > 1) & (db > 1)).mean()),
        }

    synthese = {g: resume(g, i) for g, i in groups.items()}

    # Erreurs par type et par fichier
    fn_par_type = pd.Series(labels[fn_i]).value_counts().to_dict()
    fp_par_fichier = ds.test.meta[config.SOURCE_COL].astype(str).to_numpy()[fp_i]
    fp_par_fichier = pd.Series(fp_par_fichier).value_counts().to_dict()

    # Position des attaques manquées dans leur segment de test (0 = début, 1 = fin)
    pos = ds.test.meta[config.POSITION_COL].to_numpy()
    position = {}
    for lab in ["DoS Hulk", "Bot", "PortScan", "DDoS"]:
        m = labels == lab
        p_lab = pos[m]
        if m.sum() == 0:
            continue
        rel = (pos - p_lab.min()) / max(p_lab.max() - p_lab.min(), 1)
        miss = fn_i[labels[fn_i] == lab]
        if len(miss):
            # les manquées forment-elles des blocs ? part des manquées voisines (≤ 5 lignes) d'une autre manquée
            pm = np.sort(pos[miss])
            voisines = np.zeros(len(pm), bool)
            if len(pm) > 1:
                close = np.diff(pm) <= 5
                voisines[1:] |= close
                voisines[:-1] |= close
            position[lab] = {
                "n_manquees": int(len(miss)),
                "quartiles_position_relative": np.percentile(rel[miss], [25, 50, 75]).round(3).tolist(),
                "part_en_blocs": float(voisines.mean()),
            }

    # Features : les attaques manquées ressemblent-elles à du Benign ?
    imp = model.get_booster().get_score(importance_type="gain")
    top = [f for f, _ in sorted(imp.items(), key=lambda kv: -kv[1])[:8]]
    comp = {}
    hulk = labels == "DoS Hulk"
    for nom, idx in {
        "Hulk manquées (FN)": fn_i[hulk[fn_i]],
        "Hulk détectées (TP)": np.where(hulk & (pred == 1))[0],
        "Fausses alertes (FP)": fp_i,
        "Benign correct (TN)": tn_i,
    }.items():
        comp[nom] = Xte.iloc[idx][top].median().to_dict()

    # Fichier des erreurs, pour l'équipe et le choix des exemples de démo
    err = ds.test.meta.iloc[np.concatenate([fn_i, fp_i])].copy()
    err["type_erreur"] = ["FN"] * len(fn_i) + ["FP"] * len(fp_i)
    err["score"] = score[np.concatenate([fn_i, fp_i])]
    da = np.concatenate([dist["FN (attaque manquée)"][0], dist["FP (fausse alerte)"][0]])
    db = np.concatenate([dist["FN (attaque manquée)"][1], dist["FP (fausse alerte)"][1]])
    err["dist_attaque_vue"] = da
    err["dist_benign_vu"] = db
    err["index_test"] = np.concatenate([fn_i, fp_i])
    RESULTS_DIR.mkdir(exist_ok=True)
    err.to_csv(RESULTS_DIR / "erreurs_test.csv", index=False)
    np.save(RESULTS_DIR / "scores_test.npy", score.astype(np.float32))

    out = {
        "fn_par_type": fn_par_type,
        "fp_par_fichier": fp_par_fichier,
        "synthese_par_groupe": synthese,
        "conflits_etiquette": {"FN_dont_jumeau_benign_vu": conflit_fn, "FP_dont_jumeau_attaque_vu": conflit_fp},
        "position_des_manquees": position,
        "top_features_gain": top,
        "medianes_features": comp,
        "secondes": round(time.time() - t0, 1),
    }
    (RESULTS_DIR / "analyse_erreurs.json").write_text(json.dumps(out, indent=2, ensure_ascii=False, default=float))
    return out


# ----------------------------------------------------------------------
# Dépendance aux features les plus importantes (validation)
# ----------------------------------------------------------------------
def run_ablation() -> dict:
    t0 = time.time()
    ds = data.build_datasets(verbose=False)
    name, params = _final_config()
    model_final, _ = load_final_model()
    imp = model_final.get_booster().get_score(importance_type="gain")
    total = sum(imp.values())
    top5 = [f for f, _ in sorted(imp.items(), key=lambda kv: -kv[1])[:5]]
    variantes = {
        "toutes les features": [],
        "sans Bwd Packet Length Std": ["Bwd Packet Length Std"],
        "sans les 5 plus importantes": top5,
    }
    labels = ds.val.meta[config.LABEL_COL].astype(str).to_numpy()
    spw = float((ds.train.y == 0).sum() / (ds.train.y == 1).sum())
    res = {}
    for v, drop in variantes.items():
        cols = [c for c in ds.features if c not in drop]
        m = make_model(name, params, spw)
        m.fit(ds.train.X[cols], ds.train.y)
        s = m.predict_proba(ds.val.X[cols])[:, 1]
        r = evaluate(ds.val.y, (s >= 0.5).astype(np.int8), s, labels)
        print(summary_line(v, r), flush=True)
        g = m.get_booster().get_score(importance_type="gain")
        tg = sum(g.values())
        res[v] = {
            "features_retirees": drop,
            "metriques": {k: x for k, x in r.items() if k != "per_type"},
            "per_type": r["per_type"],
            "top5_importance": [(f, round(x / tg, 4)) for f, x in sorted(g.items(), key=lambda kv: -kv[1])[:5]],
        }
    out = {
        "modele": name,
        "params": params,
        "evalue_sur": "validation",
        "importance_modele_final_top5": [(f, round(imp[f] / total, 4)) for f in top5],
        "variantes": res,
        "secondes": round(time.time() - t0, 1),
    }
    RESULTS_DIR.mkdir(exist_ok=True)
    (RESULTS_DIR / "ablation_features.json").write_text(json.dumps(out, indent=2, ensure_ascii=False, default=float))
    return out


# ----------------------------------------------------------------------
# Benchmark C : types d'attaque jamais vus
# ----------------------------------------------------------------------
UNSEEN_FILES = ("DDoS-Friday", "WebAttacks-Thursday")


def unseen_holdout_sets(raw: pd.DataFrame, holdout=UNSEEN_FILES) -> np.ndarray:
    """
    Protocole C :
    - fichiers mis de côté (DDoS, attaques web) : entièrement en test ;
    - autres fichiers d'attaque : 80 % train / 20 % validation, rien en test ;
    - Benign-Monday : découpage habituel 64/16/20, pour que le test contienne
      aussi du trafic normal d'un autre jour.
    """
    grp = raw.groupby([config.SOURCE_COL, config.LABEL_COL], observed=True, sort=False)
    rank = grp.cumcount().to_numpy()
    size = grp[config.POSITION_COL].transform("size").to_numpy()
    c1, c2 = data._cut_points(size)
    out = np.where(rank < c1, "train", np.where(rank < c2, "val", "test")).astype(object)
    src = raw[config.SOURCE_COL].astype(str).to_numpy()
    hold = np.isin(src, holdout)
    other = ~hold & (src != "Benign-Monday")
    out[other] = np.where(rank[other] < np.floor(size[other] * 0.8), "train", "val")
    out[hold] = "test"
    return out


def run_unseen_holdout() -> dict:
    t0 = time.time()
    ds = data.build_datasets(verbose=False, assign=unseen_holdout_sets)
    name, params = _final_config()
    X = pd.concat([ds.train.X, ds.val.X], ignore_index=True)
    y = np.concatenate([ds.train.y, ds.val.y])
    model = make_model(name, params, float((y == 0).sum() / (y == 1).sum())).fit(X, y)
    score = model.predict_proba(ds.test.X)[:, 1]
    labels = ds.test.meta[config.LABEL_COL].astype(str).to_numpy()
    r = evaluate(ds.test.y, (score >= 0.5).astype(np.int8), score, labels)
    print(summary_line("Benchmark C (types inconnus)", r))
    out = {
        "protocole": "C — fichiers DDoS et attaques web entièrement en test, jamais vus à l'entraînement",
        "fichiers_mis_de_cote": list(UNSEEN_FILES),
        "modele": name,
        "params": params,
        "tailles": {s: int(len(ds[s])) for s in data.SETS},
        "metriques": {k: v for k, v in r.items() if k != "per_type"},
        "per_type": r["per_type"],
        "secondes": round(time.time() - t0, 1),
    }
    RESULTS_DIR.mkdir(exist_ok=True)
    (RESULTS_DIR / "benchmark_C_types_inconnus.json").write_text(
        json.dumps(out, indent=2, ensure_ascii=False, default=float)
    )
    return out


# ----------------------------------------------------------------------
# Protocoles essayés avant le découpage retenu
# ----------------------------------------------------------------------
FRIDAY_FILES = ("Botnet-Friday", "DDoS-Friday", "Portscan-Friday")


def random_sets(raw: pd.DataFrame) -> np.ndarray:
    """Découpage aléatoire 80/20, stratifié par label (pas de validation)."""
    from sklearn.model_selection import train_test_split

    idx = np.arange(len(raw))
    tr, _ = train_test_split(
        idx, test_size=0.2, random_state=config.RANDOM_STATE, stratify=raw[config.LABEL_COL].astype(str).to_numpy()
    )
    out = np.full(len(raw), "test", dtype=object)
    out[tr] = "train"
    return out


def friday_sets(raw: pd.DataFrame) -> np.ndarray:
    """Lundi à jeudi en train, vendredi entier en test."""
    src = raw[config.SOURCE_COL].astype(str).to_numpy()
    return np.where(np.isin(src, FRIDAY_FILES), "test", "train").astype(object)


def per_file_sets(raw: pd.DataFrame) -> np.ndarray:
    """Séquentiel par FICHIER : 80 % premières lignes de chaque fichier en train, le reste en test."""
    grp = raw.groupby(config.SOURCE_COL, observed=True, sort=False)
    rank = grp.cumcount().to_numpy()
    size = grp[config.POSITION_COL].transform("size").to_numpy()
    return np.where(rank < np.floor(size * 0.8), "train", "test").astype(object)


def run_split_comparison() -> dict:
    from .diagnostics import near_duplicates_by_type

    t0 = time.time()
    name, params = _final_config()
    protocoles = {
        "aleatoire": random_sets,
        "vendredi_en_test": friday_sets,
        "sequentiel_par_fichier": per_file_sets,
        "retenu_par_fichier_et_type": None,
    }
    out = {"modele": name, "params": params, "protocoles": {}}
    for p, assign in protocoles.items():
        ds = data.build_datasets(verbose=False, assign=assign)
        res = {"tailles": {s: int(len(ds[s])) for s in data.SETS}}
        if assign is not None:  # le découpage retenu est déjà évalué par nids.train (benchmark A)
            m = make_model(name, params, float((ds.train.y == 0).sum() / (ds.train.y == 1).sum()))
            m.fit(ds.train.X, ds.train.y)
            score = m.predict_proba(ds.test.X)[:, 1]
            labels = ds.test.meta[config.LABEL_COL].astype(str).to_numpy()
            r = evaluate(ds.test.y, (score >= 0.5).astype(np.int8), score, labels)
            print(summary_line(p, r), flush=True)
            res["metriques"] = {k: v for k, v in r.items() if k != "per_type"}
            res["per_type"] = r["per_type"]
        t_tr = set(ds.train.meta[config.LABEL_COL].astype(str)[ds.train.y == 1])
        t_te = set(ds.test.meta[config.LABEL_COL].astype(str)[ds.test.y == 1])
        res["types_attaque_en_test"] = len(t_te)
        res["types_absents_du_train"] = sorted(t_te - t_tr)
        nd = near_duplicates_by_type(ds, "test")
        res["quasi_doublons_test"] = nd.set_index("type").to_dict(orient="index")
        out["protocoles"][p] = res
        del ds
    out["secondes"] = round(time.time() - t0, 1)
    RESULTS_DIR.mkdir(exist_ok=True)
    (RESULTS_DIR / "comparaison_decoupages.json").write_text(
        json.dumps(out, indent=2, ensure_ascii=False, default=float)
    )
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("analyse", choices=["errors", "episodes", "unseen", "ablation", "splits"])
    a = ap.parse_args()
    {
        "errors": run_error_analysis,
        "episodes": run_episode_holdout,
        "unseen": run_unseen_holdout,
        "ablation": run_ablation,
        "splits": run_split_comparison,
    }[a.analyse]()
