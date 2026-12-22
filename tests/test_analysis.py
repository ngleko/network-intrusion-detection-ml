import numpy as np
import pandas as pd
import pytest

from nids import analysis, config


def test_episodes_are_separated_by_long_gaps():
    gap = analysis.EPISODE_GAP
    positions = np.array([0, 1, 2, 2 + gap, 3 + gap, 4 + 3 * gap])
    assert analysis.episode_ids(positions).tolist() == [0, 0, 0, 1, 1, 2]


def raw_with_episodes(first, last):
    """Un fichier : une première session d'attaque, du trafic normal, puis une nouvelle session."""
    gap = analysis.EPISODE_GAP
    labels = ["PortScan"] * first + ["Benign"] * gap + ["PortScan"] * last
    return pd.DataFrame(
        {
            config.LABEL_COL: labels,
            config.SOURCE_COL: "Portscan-Friday",
            config.POSITION_COL: np.arange(len(labels)),
        }
    )


def test_benchmark_b_puts_the_new_session_in_test():
    raw = raw_with_episodes(first=200, last=100)
    sets = analysis.episode_holdout_sets(raw)
    attack = raw[config.LABEL_COL] == "PortScan"
    assert (sets[attack.to_numpy()] == ["train"] * 200 + ["test"] * 100).all()


@pytest.mark.parametrize(("first", "last"), [(2, 300), (300, 10)])
def test_benchmark_b_ignores_unbalanced_episodes(first, last):
    raw = raw_with_episodes(first, last)
    sets = analysis.episode_holdout_sets(raw)
    attack = (raw[config.LABEL_COL] == "PortScan").to_numpy()
    n = first + last
    assert (sets[attack] == "train").sum() == int(n * 0.8)
    assert "trop déséquilibrés" in analysis.EPISODE_TABLE[-1]["protocole"]


def test_benchmark_c_keeps_unseen_attacks_out_of_training(raw_dir):
    from nids import data

    raw = data.load_raw(raw_dir, verbose=False)
    sets = analysis.unseen_holdout_sets(raw)
    src = raw[config.SOURCE_COL].astype(str).to_numpy()
    held = np.isin(src, analysis.UNSEEN_FILES)
    assert (sets[held] == "test").all()
    assert not (sets[~held & (src != "Benign-Monday")] == "test").any()
    assert (sets[src == "Benign-Monday"] == "test").any()


def test_compared_splits(raw_dir):
    from nids import data

    raw = data.load_raw(raw_dir, verbose=False)
    src = raw[config.SOURCE_COL].astype(str).to_numpy()
    friday = analysis.friday_sets(raw)
    assert set(src[friday == "test"]) == set(analysis.FRIDAY_FILES)
    assert pd.Series(analysis.random_sets(raw)).value_counts(normalize=True)["test"] == pytest.approx(0.2, abs=0.01)
    per_file = analysis.per_file_sets(raw)
    for f in set(src):
        assert (per_file[src == f] == "test").mean() == pytest.approx(0.2, abs=0.02)
