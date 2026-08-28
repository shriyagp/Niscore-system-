"""
Data cleaning, feature engineering, encoding and scaling for NSL-KDD traffic
records. Every function is pure (returns a new/modified DataFrame) so the
exact same code path is reused for training and for a single live prediction
in the API — eliminating train/serve skew.
"""

import numpy as np
import pandas as pd

from nids.columns import (
    ATTACK_FAMILY_MAP,
    DROP_COLS,
    LOG_TRANSFORM_COLS,
    TARGET_COL,
)


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Strip stray quote characters and drop non-predictive columns."""
    df = df.copy()
    df.columns = [str(c).strip("'") for c in df.columns]
    for col in df.select_dtypes(include=["object", "string"]).columns:
        df[col] = df[col].astype(str).str.strip("'")
    drop = [c for c in DROP_COLS if c in df.columns]
    return df.drop(columns=drop, errors="ignore") if drop else df


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add 6 derived signals that sharpen the decision boundary between
    normal and malicious traffic (byte ratios, error-rate composites,
    privilege-escalation flags, throughput, brute-force ratio, connection density)."""
    df = df.copy()
    total = df["src_bytes"] + df["dst_bytes"]
    df["byte_ratio"] = np.where(total > 0, df["src_bytes"] / (total + 1e-9), 0.0)
    df["error_rate_sum"] = df["serror_rate"] + df["rerror_rate"]
    df["has_privilege"] = (
        (df["root_shell"] > 0) | (df["su_attempted"] > 0) | (df["num_root"] > 0)
    ).astype(int)
    df["throughput"] = df["src_bytes"] / (df["duration"] + 1e-9)
    df["brute_force"] = df["num_failed_logins"] / (df["count"] + 1e-9)
    df["conn_density"] = df["same_srv_rate"] * df["count"]
    return df


def log_transform(df: pd.DataFrame) -> pd.DataFrame:
    """Compress heavy-tailed byte/count columns with log1p."""
    df = df.copy()
    for col in LOG_TRANSFORM_COLS:
        if col in df.columns:
            df[col] = np.log1p(df[col].clip(lower=0))
    return df


def add_family_label(df: pd.DataFrame) -> pd.DataFrame:
    """Map the 40 raw attack labels onto 5 classes: normal, DoS, Probe, R2L, U2R."""
    df = df.copy()
    df["attack_family"] = df[TARGET_COL].map(ATTACK_FAMILY_MAP).fillna("other")
    return df


def add_binary_label(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["label_binary"] = (df[TARGET_COL] != "normal").astype(int)
    return df


def get_feature_columns(df: pd.DataFrame) -> list:
    exclude = {TARGET_COL, "attack_family", "label_binary", "label_multi"}
    return [c for c in df.columns if c not in exclude]


def full_pipeline(df: pd.DataFrame) -> pd.DataFrame:
    """Run clean -> feature engineering -> log transform in one call.
    Categorical encoding / scaling / label encoding are handled separately
    in feature_pipeline.py because they carry fitted state (encoders/scalers)
    that must be persisted and reused at inference time."""
    df = clean(df)
    df = engineer_features(df)
    df = log_transform(df)
    df = add_family_label(df)
    df = add_binary_label(df)
    return df


def validate_schema(df: pd.DataFrame, required_cols: list) -> list:
    """Return the list of columns missing from df that the model needs."""
    return [c for c in required_cols if c not in df.columns]
