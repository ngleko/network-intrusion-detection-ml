from nids import config, diagnostics


def test_coverage_table(ds):
    t = diagnostics.coverage_table(ds)
    assert t.loc["Infiltration", "absent_de"] == "val"
    assert t.loc["Infiltration", "test_interpretable"] == "non (< 30)"
    assert t.loc["Benign", "absent_de"] == "-"


def test_class_balance(ds):
    t = diagnostics.class_balance(ds)
    assert (t["benign"] + t["attack"] == t["lignes"]).all()


def test_no_label_conflict_in_clean_data(ds):
    assert diagnostics.label_conflicts(ds).empty


def test_near_duplicates_by_type(ds):
    t = diagnostics.near_duplicates_by_type(ds, "test")
    col = f"part_quasi_doublons(<{config.NEAR_DUP_THRESHOLD})"
    assert set(t["type"]) == {"Bot", "DDoS", "DoS Hulk", "Infiltration", "PortScan", "SSH-Patator", "Web Attack - XSS"}
    assert t[col].between(0, 1).all()
