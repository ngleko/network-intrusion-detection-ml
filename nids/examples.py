"""
Sélection des exemples d'inférence.

Usage, depuis la racine du dépôt (après `python -m nids.analysis errors`) :
    python -m nids.examples

Les exemples sont tirés du TEST uniquement : le modèle final ne les a jamais vus.
On garde volontairement quelques erreurs du modèle, pour montrer honnêtement
ses limites pendant la démonstration :
- 2 flux Benign correctement classés ;
- 1 attaque correctement détectée pour chaque type assez représenté ;
- 2 attaques manquées (Hulk, Bot) et 1 fausse alerte.
"""

from __future__ import annotations

import json

import numpy as np

from . import config, data
from .predict import EXAMPLES_FILE
from .train import RESULTS_DIR

TYPES_DETECTES = [
    "DDoS",
    "DoS Hulk",
    "DoS GoldenEye",
    "DoS slowloris",
    "DoS Slowhttptest",
    "FTP-Patator",
    "SSH-Patator",
    "PortScan",
    "Bot",
    "Web Attack - Brute Force",
    "Web Attack - XSS",
]


def make_examples() -> list[dict]:
    ds = data.build_datasets(verbose=False)
    score = np.load(RESULTS_DIR / "scores_test.npy")
    pred = (score >= 0.5).astype(int)
    y = ds.test.y
    lab = ds.test.meta[config.LABEL_COL].astype(str).to_numpy()
    src = ds.test.meta[config.SOURCE_COL].astype(str).to_numpy()
    rng = np.random.default_rng(config.RANDOM_STATE)

    def pick(mask):
        idx = np.where(mask)[0]
        return int(rng.choice(idx)) if len(idx) else None

    choix = []
    for s in ["Benign-Monday", "DDoS-Friday"]:
        choix.append((pick((lab == "Benign") & (src == s) & (pred == 0)), f"Trafic normal ({s}), correctement classé"))
    for t in TYPES_DETECTES:
        choix.append((pick((lab == t) & (pred == 1)), "Attaque détectée"))
    vide = (ds.test.X["Fwd Packets Length Total"].to_numpy() == 0) & (
        ds.test.X["Bwd Packets Length Total"].to_numpy() == 0
    )
    choix.append(
        (
            pick((lab == "DoS Hulk") & (pred == 0) & vide),
            "ERREUR (attaque manquée) : flux Hulk sans aucune donnée échangée, ressemble à du trafic normal",
        )
    )
    choix.append(
        (
            pick((lab == "Bot") & (pred == 0)),
            "ERREUR (attaque manquée) : Bot, le type le moins bien détecté (dérive entre sessions, voir notebook 04)",
        )
    )
    choix.append((pick((y == 0) & (pred == 1)), "ERREUR (fausse alerte) : flux normal dans une zone ambiguë"))

    out = []
    for k, (i, commentaire) in enumerate([c for c in choix if c[0] is not None], start=1):
        out.append(
            {
                "id": k,
                "type_reel": lab[i],
                "prediction_attendue": "ATTACK" if pred[i] == 1 else "BENIGN",
                "score_attendu": round(float(score[i]), 6),
                "commentaire": commentaire,
                "origine": {
                    "jeu": "test",
                    "fichier": src[i],
                    "position_dans_le_fichier": int(ds.test.meta[config.POSITION_COL].iloc[i]),
                },
                "features": {f: float(v) for f, v in ds.test.X.iloc[i].items()},
            }
        )

    EXAMPLES_FILE.parent.mkdir(exist_ok=True)
    EXAMPLES_FILE.write_text(json.dumps(out, indent=1, ensure_ascii=False))
    print(f"{len(out)} exemples écrits dans {EXAMPLES_FILE}")

    return out


if __name__ == "__main__":
    make_examples()
