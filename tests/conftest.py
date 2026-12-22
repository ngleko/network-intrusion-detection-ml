import numpy as np
import pandas as pd
import pytest

from nids import config

FEATURES = ["Flow Duration", "Total Fwd Packets", "Bwd Packet Length Std", "Flow Bytes/s"]

# Un fichier par jour, comme CICIDS2017 : du trafic normal puis une attaque.
FILES = {
    "Benign-Monday": [("Benign", 120)],
    "Bruteforce-Tuesday": [("Benign", 60), ("SSH-Patator", 40)],
    "DoS-Wednesday": [("Benign", 60), ("DoS Hulk", 50)],
    "WebAttacks-Thursday": [("Benign", 60), ("Web Attack \ufffd XSS", 30)],
    "Infiltration-Thursday": [("Benign", 60), ("Infiltration", 2)],
    "Botnet-Friday": [("Benign", 60), ("Bot", 35)],
    "Portscan-Friday": [("Benign", 60), ("PortScan", 45)],
    "DDoS-Friday": [("Benign", 60), ("DDoS", 55)],
}


def make_day(groups, seed):
    rng = np.random.default_rng(seed)
    parts = []
    for label, n in groups:
        X = rng.uniform(0, 1_000, size=(n, len(FEATURES)))
        if label != "Benign":
            X[:, 2] += 5_000  # les attaques se distinguent par une seule feature
        df = pd.DataFrame(X, columns=FEATURES)
        df[config.LABEL_COL] = label
        parts.append(df)
    return pd.concat(parts, ignore_index=True)


@pytest.fixture(scope="session")
def raw_dir(tmp_path_factory):
    """Huit fichiers parquet synthétiques, au format des fichiers CICIDS2017 « no-metadata »."""
    d = tmp_path_factory.mktemp("raw")
    for seed, (name, groups) in enumerate(FILES.items()):
        df = make_day(groups, seed)
        if name == "Benign-Monday":
            # deux doublons exacts dans le train, et un flux du train répété dans le test
            df = pd.concat([df.iloc[:2], df.iloc[:2], df.iloc[2:], df.iloc[[5]]], ignore_index=True)
        df.to_parquet(d / f"{name}-no-metadata.parquet")
    return d


@pytest.fixture(scope="session")
def ds(raw_dir):
    from nids import data

    return data.build_datasets(raw_dir, verbose=False)
