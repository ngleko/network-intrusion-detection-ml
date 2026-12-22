<h1 align="center">Network Intrusion Detection ML</h1>

<p align="center">
  <b>Un système de détection d'intrusion réseau par machine learning</b> :<br>
  il décide si un flux réseau est normal ou malveillant, puis nomme l'attaque,<br>
  avec un protocole d'évaluation sans fuite et une API REST prête à déployer.
</p>

<p align="center">
  <a href="https://github.com/ngleko/network-intrusion-detection-ml/actions/workflows/ci.yml"><img alt="CI" src="https://github.com/ngleko/network-intrusion-detection-ml/actions/workflows/ci.yml/badge.svg"></a>
</p>

<p align="center">
  <img alt="Python" src="https://img.shields.io/badge/Python-3.12_|_3.15-3776AB?logo=python&logoColor=white">
  <img alt="XGBoost" src="https://img.shields.io/badge/XGBoost-3.4-189FDD">
  <img alt="scikit-learn" src="https://img.shields.io/badge/scikit--learn-1.9-F7931E?logo=scikitlearn&logoColor=white">
  <img alt="pandas" src="https://img.shields.io/badge/pandas-3.1-150458?logo=pandas&logoColor=white">
  <img alt="NumPy" src="https://img.shields.io/badge/NumPy-2.5-013243?logo=numpy&logoColor=white">
  <img alt="Parquet" src="https://img.shields.io/badge/Parquet-Arrow-50ABF1?logo=apacheparquet&logoColor=white">
  <img alt="Kaggle" src="https://img.shields.io/badge/Kaggle-CICIDS2017-20BEFF?logo=kaggle&logoColor=white">
  <br>
  <img alt="FastAPI" src="https://img.shields.io/badge/FastAPI-0.168-009688?logo=fastapi&logoColor=white">
  <img alt="Pydantic" src="https://img.shields.io/badge/Pydantic-2-E92063?logo=pydantic&logoColor=white">
  <img alt="Uvicorn" src="https://img.shields.io/badge/Uvicorn-499848?logo=gunicorn&logoColor=white">
  <img alt="Docker" src="https://img.shields.io/badge/Docker-2496ED?logo=docker&logoColor=white">
  <img alt="Jupyter" src="https://img.shields.io/badge/Jupyter-F37626?logo=jupyter&logoColor=white">
  <img alt="Matplotlib" src="https://img.shields.io/badge/Matplotlib-11557C">
  <br>
  <img alt="pytest" src="https://img.shields.io/badge/pytest-9-0A9EDC?logo=pytest&logoColor=white">
  <img alt="Ruff" src="https://img.shields.io/badge/Ruff-D7FF64?logo=ruff&logoColor=black">
  <img alt="GitHub Actions" src="https://img.shields.io/badge/GitHub_Actions-2088FF?logo=githubactions&logoColor=white">
  <img alt="Gitleaks" src="https://img.shields.io/badge/Gitleaks-3E4A61">
  <img alt="Dependabot" src="https://img.shields.io/badge/Dependabot-025E8C?logo=dependabot&logoColor=white">
</p>

---

## En bref

| | |
|---|---|
| **Le besoin** | Un système de détection d'intrusion (IDS) doit repérer le trafic malveillant sans noyer les analystes sous les fausses alertes, et leur dire de quelle attaque il s'agit. |
| **La solution** | Un pipeline en **deux étapes** sur les 77 statistiques d'un flux réseau : un **détecteur XGBoost** répond BENIGN ou ATTACK, puis un **classifieur multi-classe** nomme l'attaque parmi 13 types. Le tout est utilisable en ligne de commande et par une **API FastAPI** conteneurisée. |
| **La méthode** | Un **protocole d'évaluation sans fuite** : découpage chronologique par type d'attaque, retrait des doublons entre jeux, choix du modèle sur une validation, test évalué **une seule fois** et verrouillé. |
| **Les résultats** | **99,22 %** des attaques détectées avec **0,10 %** de fausses alertes (F1 macro **0,996**) ; **96,2 %** des attaques détectées **et** correctement nommées. La généralisation est mesurée à part : nouvelle session d'une attaque connue, type d'attaque jamais vu. |
| **Le cadre** | Projet de groupe du cours *Principes fondamentaux des architectures IA* (EPITA Rennes ING3 Promo 2027, S9) : concevoir un prototype d'application d'IA, des données jusqu'à l'inférence. |

## Sommaire

- [Le problème](#le-problème)
- [Les données](#les-données)
- [Architecture](#architecture)
- [Un protocole d'évaluation sans fuite](#un-protocole-dévaluation-sans-fuite)
- [Résultats](#résultats)
- [Démarrage rapide](#démarrage-rapide)
- [API REST](#api-rest)
- [Reproduire l'entraînement](#reproduire-lentraînement)
- [Structure du projet](#structure-du-projet)
- [Qualité du code](#qualité-du-code)
- [Équipe](#équipe)
- [Documentation](#documentation)

## Le problème

Un IDS classique reconnaît des signatures écrites à la main et ne voit que ce qui a été décrit. Un IDS fondé sur le machine learning apprend lui-même, à partir de trafic étiqueté, à séparer le normal du malveillant.

Le système ne lit pas les paquets : il reçoit un **flux**, c'est-à-dire une connexion résumée en 77 statistiques (durée, volumes, tailles de paquets, timing, flags TCP), telles que les calcule un outil comme CICFlowMeter.

| | Étape 1 : détecter | Étape 2 : nommer |
|---|---|---|
| Question | Ce flux est-il malveillant ? | De quelle attaque s'agit-il ? |
| Sortie | BENIGN ou ATTACK, avec un score | Un type parmi 13 (DDoS, PortScan, SSH-Patator...) |
| Modèle | XGBoost binaire | XGBoost multi-classe, entraîné sur les attaques seules |

**Pourquoi deux étapes.** Certains types d'attaque sont trop rares pour être appris seuls (11 flux pour Heartbleed, 21 pour l'injection SQL). Toutes les attaques sont donc d'abord fusionnées en une seule classe « malveillant » : le détecteur apprend sur l'ensemble et reste robuste. Le nom de l'attaque, conservé à part, sert à évaluer le détecteur type par type, puis à entraîner la seconde étape.

**La contrainte.** Une attaque manquée coûte plus cher qu'une fausse alerte, mais un outil qui déclenche trop d'alertes finit ignoré. Les métriques suivent les deux : recall des attaques, taux de fausses alertes, F1 macro et recall moyen par type d'attaque. L'accuracy est écartée : répondre toujours « normal » donne déjà 85 %.

## Les données

[**CICIDS2017**](https://www.unb.ca/cic/datasets/ids-2017.html) (Canadian Institute for Cybersecurity) : cinq jours de trafic capturés sur un réseau de test en juillet 2017, avec des attaques lancées du mardi au vendredi. La version utilisée est le mirror Kaggle [`dhoogla/cicids2017`](https://www.kaggle.com/datasets/dhoogla/cicids2017), au format parquet, sans adresses IP, ports ni horodatages : le modèle ne peut pas reconnaître la machine de l'attaquant au lieu de l'attaque.

| | |
|---|---|
| Flux | 2 313 810, répartis dans 8 fichiers (un par jour ou par famille d'attaque) |
| Variables | 77 statistiques numériques par flux |
| Attaques | 14,5 % des flux, 14 types : DoS (Hulk, GoldenEye, slowloris, Slowhttptest), DDoS, PortScan, force brute FTP et SSH, attaques web (force brute, XSS, injection SQL), Bot, Infiltration, Heartbleed |
| Déséquilibre | De 172 846 flux (DoS Hulk) à 11 (Heartbleed) |

## Architecture

```mermaid
flowchart LR
    A["Flux réseau<br/>77 statistiques"] --> B["Vérification<br/>features présentes,<br/>numériques, finies"]
    B --> C{"Étape 1<br/>XGBoost binaire"}
    C -- "score < 0,5" --> D["BENIGN"]
    C -- "score ≥ 0,5" --> E["Étape 2<br/>XGBoost multi-classe"]
    E --> F["ATTACK<br/>+ type d'attaque"]
```

Une seule classe, `Predictor`, charge les deux modèles et sert les trois points d'entrée : le notebook de démonstration, la ligne de commande et l'API. Ils ne peuvent donc pas donner des réponses différentes.

| Étape | Modèle | Réglages retenus sur la validation |
|---|---|---|
| Détecteur | XGBoost binaire | 300 arbres, profondeur 6, `learning_rate` 0,1, poids de classe `scale_pos_weight = n_normal / n_attaque` |
| Nommage | XGBoost multi-classe, 13 types | 300 arbres, profondeur 6, poids équilibrés par type |

**Pourquoi XGBoost.** Sur des données tabulaires aux distributions très asymétriques, les arbres de gradient boosting restent la référence (Grinsztajn et al., 2022) et n'ont pas besoin de normalisation. Sur la validation, XGBoost détecte plus d'attaques que RandomForest (99,52 % contre 98,91 %) et déclenche 24 fois moins de fausses alertes qu'une régression logistique.

## Un protocole d'évaluation sans fuite

Dans ce dataset, les flux successifs d'une même attaque sont presque identiques : un découpage aléatoire place des quasi-copies dans l'entraînement et dans le test, et le score mesure la mémoire du modèle plutôt que sa capacité à détecter. C'est un piège fréquent des travaux publiés sur CICIDS2017 (Arp et al., 2022 ; Engelen et al., 2021).

1. **Découpage chronologique par (fichier, type d'attaque).** Chaque groupe est coupé dans l'ordre d'origine : 64 % en entraînement, 16 % en validation, 20 % en test. Les 14 types d'attaque sont présents dans les trois jeux.
2. **Retrait des doublons.** Doublons exacts dans chaque jeu, puis toute ligne du test déjà présente dans l'entraînement ou la validation.
3. **Choix sur la validation uniquement.** Grille de 12 configurations (deux baselines, RandomForest, XGBoost) et règle fixée à l'avance : F1 macro arrondi, puis recall moyen par type, puis fausses alertes.
4. **Test évalué une seule fois.** Le modèle retenu est réentraîné sur entraînement + validation, puis évalué sur le test. Le résultat est enregistré dans un fichier verrou : le script refuse ensuite de réévaluer le test.

**Ce que ce protocole évite.** Comparaison avec trois découpages courants, même modèle et même nettoyage :

| Découpage | Score obtenu | Ce qui ne va pas |
|---|---|---|
| Aléatoire | F1 macro 0,998 | Score gonflé : 22,7 % des flux GoldenEye du test ont un quasi-double dans l'entraînement (0 % avec notre découpage) |
| Un jour entier en test | Recall 0,5 % | Le test ne contient que des attaques jamais vues : la question n'est plus la même |
| Chronologique par fichier | F1 macro 0,974 | 6 types d'attaque sur 14 seulement dans le test |
| **Chronologique par (fichier, type)** | **F1 macro 0,996** | Tous les types présents, aucune ligne partagée entre jeux |

## Résultats

### Détecteur (test, évalué une seule fois)

| Métrique | Validation | Test |
|---|---|---|
| F1 macro | 0,9969 | **0,9960** |
| Attaques détectées (recall) | 99,52 % | **99,22 %** (66 783 / 67 306) |
| Précision des alertes | 99,42 % | 99,43 % |
| Fausses alertes | 0,105 % | **0,103 %** (380 / 369 188) |
| Recall moyen par type d'attaque | 0,913 | 0,964 |
| PR-AUC | 0,998 | 0,999 |

Le score du test confirme celui de la validation : le choix des réglages ne s'est pas sur-ajusté. La plupart des types sont détectés à plus de 98 % ; les plus difficiles sont XSS (93 %), PortScan (90 %) et Bot (82 %).

### Généralisation

Le test mesure la suite d'attaques déjà commencées. Deux benchmarks supplémentaires posent des questions plus difficiles :

| Benchmark | Question | Résultat |
|---|---|---|
| **A** (test officiel) | Détecter la suite d'une attaque déjà vue | 99,2 % des attaques détectées |
| **B** | Détecter une **nouvelle session** d'une attaque connue | SSH-Patator 99 %, PortScan 79 %, GoldenEye 69 % |
| **C** | Détecter un **type d'attaque jamais vu** (DDoS et attaques web retirés de l'entraînement) | 62,6 % détectés, 97,9 % de précision |

Le modèle reconnaît très bien les attaques semblables à celles qu'il a vues, et moins bien les nouvelles : c'est la limite à connaître avant tout déploiement.

### Nommer l'attaque

Sur les 67 306 attaques du test, **96,2 % sont à la fois détectées et correctement nommées**. DDoS, GoldenEye, Slowhttptest, FTP-Patator et SSH-Patator sont nommés à plus de 98 %. La principale confusion porte sur les attaques web entre elles (force brute et XSS), très proches dans les statistiques de flux.

Une variante à 13 modèles binaires « un contre tous », capable de répondre « inconnu », a été comparée : même taux de nommage (96,3 %), pour 13 modèles au lieu d'un. Le modèle multi-classe est retenu.

### Analyse des erreurs

- **Les attaques manquées sont atypiques** : 50 fois plus éloignées des attaques connues que les attaques détectées.
- **Les fausses alertes sont surtout des fins de connexion TCP sans données**, une zone où trafic normal et attaques se confondent ; une partie vient d'erreurs d'étiquetage connues du dataset (Rosay et al., 2022).
- **Le modèle ne dépend pas d'une seule variable** : sans les 5 plus importantes, le F1 macro reste à 0,9968.

## Démarrage rapide

**Prérequis :** Python 3.12 ou plus récent (testé en 3.12 et 3.15). Les modèles entraînés sont fournis : aucune donnée n'est nécessaire pour l'inférence.

```bash
git clone https://github.com/ngleko/network-intrusion-detection-ml.git
cd network-intrusion-detection-ml
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

**Ligne de commande.** 16 flux isolés du test, jamais vus par le modèle, servent d'exemples :

```bash
python -m nids.predict --examples          # les 16 exemples
python -m nids.predict --example 3         # un seul exemple
python -m nids.predict --file flux.json    # un flux {feature: valeur} ou une liste de flux
```

```text
 id  type réel                    prédiction type prédit                     score  attendu  commentaire
  3  DDoS                         ATTACK     DDoS                           1.0000  oui      Attaque détectée
```

**Depuis Python**

```python
from nids.predict import Predictor, load_examples

predictor = Predictor()
flow = load_examples()[2]["features"]
print(predictor.predict([flow]))
# [{'label': 'ATTACK', 'attack_score': 0.999972, 'threshold': 0.5, 'attack_type': 'DDoS'}]
```

**Notebook.** [`notebooks/07_demo_inference.ipynb`](notebooks/07_demo_inference.ipynb) déroule la démonstration commentée.

## API REST

```bash
uvicorn nids.api:app --port 8000
# ou avec Docker
docker build -t nids-api .
docker run -p 8000:8000 nids-api
```

| Route | Rôle |
|---|---|
| `GET /health` | État du service et modèles chargés |
| `GET /features` | Les 77 features attendues, dans l'ordre |
| `POST /predict` | Décision pour 1 à 1 000 flux : `{"flows": [{feature: valeur, ...}, ...]}` |

```bash
python -c "import json; e = json.load(open('examples/exemples_inference.json')); print(json.dumps({'flows': [e[2]['features']]}))" > body.json
curl -X POST localhost:8000/predict -H "Content-Type: application/json" -d @body.json
```

```json
{"predictions": [{"label": "ATTACK", "attack_score": 0.999972, "threshold": 0.5, "attack_type": "DDoS"}]}
```

Une requête invalide (feature manquante, valeur non numérique ou infinie, trop de flux) reçoit une erreur `422` qui indique le problème. La documentation interactive est servie sur `/docs`. L'image tourne avec un utilisateur non privilégié et déclare un `HEALTHCHECK`.

## Reproduire l'entraînement

Les données (260 Mo) sont téléchargées depuis Kaggle dans `data/raw/`, ou lues dans le dossier indiqué par `CICIDS_DATA_DIR` (voir [`.env.example`](.env.example)).

```bash
pip install -r requirements-dev.txt
python data/download.py
python -m nids.train grid      # grille de modèles, évaluée sur la validation
python -m nids.train final     # réentraîne la configuration retenue
python -m nids.stage2 select   # étape 2 : choix sur la validation
python -m nids.stage2 final    # modèle d'étape 2 utilisé par l'inférence
python -m nids.stage2 test     # recalcule le test de l'étape 2 et le compare au verrou
```

Les verrous du test sont fournis dans `models/` : `python -m nids.train test` refuse donc de réévaluer le test du détecteur. Les benchmarks B et C, l'analyse des erreurs et la comparaison des découpages ont aussi leur commande (`python -m nids.analysis episodes | unseen | errors | ablation | splits`). La liste complète et la correspondance entre résultats, code et notebooks sont dans l'annexe A du [rapport](docs/rapport.pdf).

## Structure du projet

```text
network-intrusion-detection-ml/
├── nids/                    paquet Python du pipeline
│   ├── config.py            réglages : chemins, découpage 64/16/20, graine
│   ├── data.py              chargement, découpage chronologique, nettoyage
│   ├── diagnostics.py       mesure des fuites et des quasi-doublons
│   ├── evaluate.py          métriques globales et par type d'attaque
│   ├── train.py             détecteur : grille, modèle final, test unique
│   ├── analysis.py          erreurs, benchmarks B et C, robustesse, découpages
│   ├── stage2.py            étape 2 : nommer l'attaque
│   ├── predict.py           inférence (classe Predictor) et ligne de commande
│   ├── examples.py          sélection des exemples d'inférence
│   └── api.py               API REST
├── notebooks/               01 à 10 : exploration, protocole, modèles, analyses, démonstration
├── models/                  modèles entraînés, fiches et verrous du test
├── examples/                16 flux du test pour l'inférence
├── results/                 résultats des expériences
├── tests/                   tests unitaires et d'intégration
├── data/download.py         téléchargement du dataset
├── docs/                    rapport et présentation
├── subject/                 sujet du projet
└── Dockerfile               image de l'API
```

## Qualité du code

- **73 tests** `pytest`, exécutés en quelques secondes. Sur des **données synthétiques** au format du dataset : ordre et proportions du découpage, absence de ligne partagée entre jeux, retrait des doublons, métriques, règle de sélection, refus de réévaluer le test, benchmarks B et C, protocole complet d'entraînement. Sur les **modèles livrés** : les 16 exemples redonnent leur prédiction et leur score, les entrées invalides sont refusées, l'API répond comme attendu.
- **Couverture** : 97 % pour la préparation des données, 90 % pour l'entraînement, 100 % pour l'API.
- **Intégration continue** à chaque push : lint et formatage (Ruff), tests avec couverture sous Python 3.12 et 3.15, inférence sur les exemples, validation des notebooks, construction de l'image Docker puis test de l'API dans le conteneur, recherche de secrets dans tout l'historique (Gitleaks).
- **Reproductibilité** : tous les réglages dans `nids/config.py`, découpage sans hasard, graine fixe, dépendances épinglées et suivies par Dependabot, fiche de chaque modèle (configuration, versions, métriques) dans `models/`.

```bash
pip install -r requirements-dev.txt
python -m pytest --cov
ruff check . && ruff format --check .
```

## Équipe

| Membre | Contribution |
|---|---|
| **Léonce Koman** | Formulation du problème ; préparation des données et protocole de découpage sans fuite ; entraînement, comparaison et sélection du détecteur ; API REST et image Docker |
| **Abel Tiéné** | Choix des métriques et des trois niveaux d'évaluation (A, B, C) ; collecte et exploration des données ; évaluation du détecteur, analyse des erreurs et robustesse |
| **Clément Hoyaux** | Justification du choix de XGBoost ; seconde étape (nommer l'attaque) ; prototype d'inférence et exemples |

Recherche bibliographique, rapport et soutenance réalisés ensemble.

## Documentation

- [Rapport complet](docs/rapport.pdf) ([version Markdown](docs/rapport.md)) : problème, données, modèles, protocole, résultats détaillés, limites et références.
- [Présentation](docs/Presentation.pdf) de la soutenance.
- [Sujet du projet](subject/projet.pdf).

**Références principales :** Sharafaldin et al. (2018), *Toward Generating a New Intrusion Detection Dataset*, ICISSP ; Arp et al. (2022), *Dos and Don'ts of Machine Learning in Computer Security*, USENIX Security ; Engelen et al. (2021), *Troubleshooting an Intrusion Detection Dataset: the CICIDS2017 Case Study*, IEEE SPW ; Rosay et al. (2022), *Network Intrusion Detection: A Comprehensive Analysis of CIC-IDS2017*, ICISSP ; Chen et Guestrin (2016), *XGBoost*, KDD ; Grinsztajn et al. (2022), *Why do tree-based models still outperform deep learning on tabular data?*, NeurIPS.
