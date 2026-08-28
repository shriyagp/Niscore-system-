import pandas as pd

from nids.preprocessing import (
    add_binary_label,
    add_family_label,
    clean,
    engineer_features,
    get_feature_columns,
    log_transform,
    validate_schema,
)


def _raw_row(**overrides):
    row = {
        "duration": 0, "protocol_type": "'tcp'", "service": "'http'", "flag": "'SF'",
        "src_bytes": 491, "dst_bytes": 300, "land": 0, "wrong_fragment": 0, "urgent": 0,
        "hot": 0, "num_failed_logins": 0, "logged_in": 1, "num_compromised": 0,
        "root_shell": 0, "su_attempted": 0, "num_root": 0, "count": 2, "srv_count": 2,
        "serror_rate": 0.0, "rerror_rate": 0.0, "same_srv_rate": 1.0,
        "class": "'normal'",
    }
    row.update(overrides)
    return row


def test_clean_strips_quotes():
    df = pd.DataFrame([_raw_row()])
    out = clean(df)
    assert out["protocol_type"].iloc[0] == "tcp"
    assert out["class"].iloc[0] == "normal"


def test_engineer_features_adds_expected_columns():
    df = clean(pd.DataFrame([_raw_row()]))
    out = engineer_features(df)
    for col in ["byte_ratio", "error_rate_sum", "has_privilege", "throughput", "brute_force", "conn_density"]:
        assert col in out.columns


def test_engineer_features_privilege_flag():
    df = clean(pd.DataFrame([_raw_row(root_shell=1)]))
    out = engineer_features(df)
    assert out["has_privilege"].iloc[0] == 1

    df2 = clean(pd.DataFrame([_raw_row(root_shell=0, su_attempted=0, num_root=0)]))
    out2 = engineer_features(df2)
    assert out2["has_privilege"].iloc[0] == 0


def test_log_transform_reduces_skew():
    df = clean(pd.DataFrame([_raw_row(src_bytes=100000)]))
    out = log_transform(df)
    assert out["src_bytes"].iloc[0] < 100000
    assert out["src_bytes"].iloc[0] > 0


def test_add_binary_label():
    df = clean(pd.DataFrame([_raw_row(**{"class": "'normal'"}), _raw_row(**{"class": "'neptune'"})]))
    out = add_binary_label(df)
    assert list(out["label_binary"]) == [0, 1]


def test_add_family_label_maps_known_attack():
    df = clean(pd.DataFrame([_raw_row(**{"class": "'neptune'"})]))
    out = add_family_label(df)
    assert out["attack_family"].iloc[0] == "DoS"


def test_add_family_label_unknown_falls_back_to_other():
    df = clean(pd.DataFrame([_raw_row(**{"class": "'totally_novel_attack'"})]))
    out = add_family_label(df)
    assert out["attack_family"].iloc[0] == "other"


def test_get_feature_columns_excludes_targets():
    df = pd.DataFrame({"a": [1], "class": ["normal"], "attack_family": ["normal"],
                        "label_binary": [0], "label_multi": [0]})
    cols = get_feature_columns(df)
    assert cols == ["a"]


def test_validate_schema_reports_missing():
    df = pd.DataFrame({"a": [1], "b": [2]})
    missing = validate_schema(df, ["a", "b", "c"])
    assert missing == ["c"]
