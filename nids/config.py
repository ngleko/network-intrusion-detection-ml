"""
Configuration centrale du projet.

Toutes les valeurs qui influencent les résultats sont définies ici, et seulement
ici. Le notebook et le script d'entraînement utilisent donc exactement
les mêmes réglages.
"""

import os
from pathlib import Path

from dotenv import load_dotenv

# Racine du dépôt (dossier qui contient nids/, data/, docs/...)
ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")

# Dossier des 8 fichiers parquet. Peut être remplacé par la variable
# d'environnement CICIDS_DATA_DIR, ou dans le fichier .env.
DATA_DIR = Path(os.environ.get("CICIDS_DATA_DIR") or ROOT / "data" / "raw")

# Seuls les fichiers "-no-metadata" sont utilisés : ils ne contiennent ni IP,
# ni ports, ni horodatage, qui permettraient de reconnaître l'attaquant plutôt
# que l'attaque.
FILE_PATTERN = "*-no-metadata.parquet"
EXPECTED_N_FILES = 8

LABEL_COL = "Label"
BENIGN_LABEL = "benign"  # comparaison insensible à la casse

# Colonnes ajoutées par le projet pour tracer l'origine de chaque ligne.
# Ce ne sont PAS des features : elles ne doivent jamais entrer dans le modèle.
SOURCE_COL = "Source"  # fichier d'origine, ex. "DoS-Wednesday"
POSITION_COL = "Position"  # numéro de la ligne dans son fichier d'origine
META_COLS = [LABEL_COL, SOURCE_COL, POSITION_COL]

# Découpage séquentiel par (fichier, type de trafic).
# Dans chaque groupe, dans l'ordre d'origine des lignes :
#   64 % premières -> train, 16 % suivantes -> validation, 20 % dernières -> test
TRAIN_FRACTION = 0.64
VAL_FRACTION = 0.16
TEST_FRACTION = 0.20

RANDOM_STATE = 42

# Diagnostic des quasi-doublons
NEAR_DUP_THRESHOLD = 0.01
