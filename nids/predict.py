"""
Inférence : notebook 07 et ligne de commande.

Usage, depuis la racine du dépôt :

    python -m nids.predict --examples              # prédit tous les exemples isolés (examples/)
    python -m nids.predict --example 3             # un seul exemple, par son numéro
    python -m nids.predict --file mon_flux.json    # un flux ({feature: valeur}) ou une liste de flux

Pipeline d'inférence :
  77 features d'un flux -> vérification (présence, valeurs finies, ordre) -> détecteur XGBoost
  -> score -> seuil -> BENIGN / ATTACK -> si ATTACK : étape 2 -> type d'attaque
"""

from __future__ import annotations

import argparse
import json
import math

import numpy as np
import pandas as pd

from . import config
from .stage2 import STAGE2_MODEL, load_stage2
from .train import MODELS_DIR, load_final_model

EXAMPLES_FILE = config.ROOT / "examples" / "exemples_inference.json"


class Predictor:
    """Charge les modèles finaux une seule fois et prédit des flux."""

    def __init__(self):
        self.model, self.meta = load_final_model()
        self.features = json.loads((MODELS_DIR / "feature_columns.json").read_text())
        self.threshold = float(self.meta["seuil_de_decision"])
        # Étape 2 (type d'attaque) : facultative, présente après `python -m nids.stage2 final`
        self.stage2, self.stage2_features = None, None
        if STAGE2_MODEL.exists():
            self.stage2, meta2 = load_stage2()
            self.stage2_features = meta2["features"]

    def check(self, flow: dict) -> None:
        missing = [f for f in self.features if f not in flow]
        if missing:
            raise ValueError(f"{len(missing)} feature(s) manquante(s), par ex. : {missing[:5]}")
        bad = [
            f
            for f in self.features
            if not isinstance(flow[f], (int, float)) or isinstance(flow[f], bool) or not math.isfinite(flow[f])
        ]
        if bad:
            raise ValueError(f"valeur(s) non numérique(s) ou non finie(s) : {bad[:5]}")

    def predict(self, flows: list[dict]) -> list[dict]:
        for f in flows:
            self.check(f)
        # Même ordre de colonnes qu'à l'entraînement : indispensable pour XGBoost
        X = pd.DataFrame([[f[c] for c in self.features] for f in flows], columns=self.features)
        score = self.model.predict_proba(X)[:, 1]
        out = [
            {
                "label": "ATTACK" if s >= self.threshold else "BENIGN",
                "attack_score": round(float(s), 6),
                "threshold": self.threshold,
            }
            for s in score
        ]
        if self.stage2 is not None:
            att = score >= self.threshold
            types = self.stage2.predict(X.loc[att, self.stage2_features]) if att.any() else []
            for i, t in zip(np.where(att)[0], types, strict=True):
                out[i]["attack_type"] = str(t)
        return out


def load_examples() -> list[dict]:
    return json.loads(EXAMPLES_FILE.read_text())


def main():
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--examples", action="store_true", help="prédire tous les exemples isolés")
    g.add_argument("--example", type=int, help="numéro d'un exemple")
    g.add_argument("--file", help="fichier JSON : un flux ou une liste de flux")
    a = ap.parse_args()

    p = Predictor()
    if a.file:
        with open(a.file, encoding="utf-8") as f:
            content = json.load(f)
        flows = content if isinstance(content, list) else [content]
        for i, r in enumerate(p.predict(flows)):
            print(
                f"flux {i}: {r['label']:7s} {r.get('attack_type', ''):28s} "
                f"(score d'attaque {r['attack_score']:.4f}, seuil {r['threshold']})"
            )
        return

    ex = load_examples()
    if a.example is not None:
        ex = [e for e in ex if e["id"] == a.example]
        if not ex:
            raise SystemExit(f"exemple {a.example} introuvable")
    res = p.predict([e["features"] for e in ex])
    print(f"{'id':>3}  {'type réel':28s} {'prédiction':10s} {'type prédit':28s} {'score':>8}  attendu  commentaire")
    for e, r in zip(ex, res, strict=True):
        ok = "oui" if r["label"] == e["prediction_attendue"] else "NON"
        print(
            f"{e['id']:>3}  {e['type_reel']:28s} {r['label']:10s} {r.get('attack_type', '-'):28s} "
            f"{r['attack_score']:8.4f}  {ok:7s}  {e['commentaire']}"
        )


if __name__ == "__main__":
    main()
