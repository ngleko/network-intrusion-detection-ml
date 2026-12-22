"""
Téléchargement des données CICIDS2017 (mirror Kaggle dhoogla/cicids2017).

Usage (depuis la racine du dépôt) :
    python data/download.py

Le script télécharge le dataset avec kagglehub, puis copie dans data/raw/ les
8 fichiers "*-no-metadata.parquet" utilisés par le projet.
"""

import shutil
import sys
from pathlib import Path

import kagglehub

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from nids import config  # noqa: E402

source = Path(kagglehub.dataset_download("dhoogla/cicids2017"))
files = sorted(source.rglob(config.FILE_PATTERN))
print(f"{len(files)} fichier(s) '{config.FILE_PATTERN}' trouvé(s) dans {source}")

if len(files) != config.EXPECTED_N_FILES:
    sys.exit(f"Attendu : {config.EXPECTED_N_FILES} fichiers. Vérifiez le contenu du téléchargement.")

config.DATA_DIR.mkdir(parents=True, exist_ok=True)
for f in files:
    shutil.copy2(f, config.DATA_DIR / f.name)
    print(f"  copié : {f.name}")
print(f"Données prêtes dans {config.DATA_DIR}")
