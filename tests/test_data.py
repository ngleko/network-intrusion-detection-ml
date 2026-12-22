import numpy as np
import pandas as pd
import pytest

from nids import config, data

from .conftest import FEATURES, FILES


@pytest.fixture(scope="module")
def raw(raw_dir):
    return data.load_raw(raw_dir, verbose=False)


def test_missing_files_are_reported(tmp_path):
    with pytest.raises(FileNotFoundError, match="8 attendus"):
        data.list_data_files(tmp_path)


def test_load_adds_traceability_columns(raw):
    assert list(raw[config.SOURCE_COL].cat.categories) == sorted(FILES)
    first = raw[raw[config.SOURCE_COL] == "DoS-Wednesday"]
    assert first[config.POSITION_COL].tolist() == list(range(len(first)))


def test_load_fixes_label_encoding(raw):
    assert "Web Attack - XSS" in set(raw[config.LABEL_COL])


def test_metadata_never_used_as_features(raw):
    assert data.feature_columns(raw) == FEATURES


def test_binary_target():
    assert data.is_attack(["Benign", "BENIGN ", "DDoS", "Bot"]).tolist() == [0, 0, 1, 1]


@pytest.mark.parametrize(("n", "expected"), [(1, (1, 1)), (2, (1, 1)), (3, (1, 2)), (100, (64, 80))])
def test_cut_points(n, expected):
    c1, c2 = data._cut_points(np.array([n]))
    assert (int(c1[0]), int(c2[0])) == expected


def test_split_is_chronological_within_each_group(raw):
    sets = pd.Series(data.assign_sets(raw), index=raw.index)
    order = {"train": 0, "val": 1, "test": 2}
    for _, g in raw.groupby([config.SOURCE_COL, config.LABEL_COL], observed=True):
        ranks = sets[g.index].map(order).to_numpy()
        assert (np.diff(ranks) >= 0).all(), "un flux plus ancien se retrouve après un flux plus récent"


def test_split_proportions(raw):
    sets = data.assign_sets(raw)
    shares = pd.Series(sets).value_counts(normalize=True)
    assert shares["train"] == pytest.approx(0.64, abs=0.02)
    assert shares["val"] == pytest.approx(0.16, abs=0.02)
    assert shares["test"] == pytest.approx(0.20, abs=0.02)


def test_every_attack_type_in_every_set(ds):
    types = {s: set(ds[s].meta[config.LABEL_COL].astype(str)) for s in data.SETS}
    for t in ["SSH-Patator", "DoS Hulk", "Web Attack - XSS", "Bot", "PortScan", "DDoS"]:
        assert all(t in types[s] for s in data.SETS), t


def test_no_row_shared_between_sets(ds):
    rows = {s: set(ds[s].feature_hash) for s in data.SETS}
    assert not rows["train"] & rows["val"]
    assert not rows["train"] & rows["test"]
    assert not rows["val"] & rows["test"]


def test_exact_duplicates_are_removed(ds):
    assert ds.report["within_dup_by_label"]["train"] == {"Benign": 2}
    assert ds.report["cross_dup_by_label"]["test"] == {"Benign": 1}


def test_split_is_deterministic(raw_dir, ds):
    again = data.build_datasets(raw_dir, verbose=False)
    for s in data.SETS:
        pd.testing.assert_frame_equal(again[s].X, ds[s].X)
