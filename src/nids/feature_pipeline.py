"""
Stateful feature transforms: categorical encoding, target-family label
encoding, and standard scaling. These carry FITTED state that must be saved
after training and reloaded, unchanged, before every inference call — this
module is the single source of truth for that contract, used by both
train.py and predict.py.
"""

import json

import joblib
import pandas as pd
from sklearn.preprocessing import LabelEncoder, OrdinalEncoder, StandardScaler

from nids.columns import CATEGORICAL_COLS
from nids.config import MODEL_ARTIFACT_PATHS
from nids.preprocessing import get_feature_columns


class FeatureArtifacts:
    """Bundles every fitted object needed to turn a raw record into a
    model-ready feature vector, and to turn predictions back into labels."""

    def __init__(self):
        self.encoder: OrdinalEncoder | None = None
        self.scaler: StandardScaler | None = None
        self.family_encoder: LabelEncoder | None = None
        self.feature_names: list[str] | None = None

    # ── Fitting (train time) ────────────────────────────────────────────
    def fit(self, df: pd.DataFrame) -> "FeatureArtifacts":
        self.encoder = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
        self.encoder.fit(df[CATEGORICAL_COLS])

        self.family_encoder = LabelEncoder()
        self.family_encoder.fit(df["attack_family"])

        encoded = self._encode_categoricals(df)
        self.feature_names = get_feature_columns(encoded)

        self.scaler = StandardScaler()
        self.scaler.fit(encoded[self.feature_names])
        return self

    def _encode_categoricals(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        df[CATEGORICAL_COLS] = self.encoder.transform(df[CATEGORICAL_COLS])
        return df

    # ── Transform (train or inference) ──────────────────────────────────
    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """Raw (post clean/engineer/log-transform) DataFrame -> scaled feature matrix."""
        encoded = self._encode_categoricals(df)
        for col in self.feature_names:
            if col not in encoded.columns:
                encoded[col] = 0.0
        X = encoded[self.feature_names].fillna(0)
        X_scaled = pd.DataFrame(self.scaler.transform(X), columns=self.feature_names, index=X.index)
        return X_scaled

    def encode_targets(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        df["label_multi"] = self.family_encoder.transform(df["attack_family"])
        return df

    def decode_family(self, label_ids):
        return self.family_encoder.inverse_transform(label_ids)

    # ── Persistence ──────────────────────────────────────────────────────
    def save(self):
        joblib.dump(self.encoder, MODEL_ARTIFACT_PATHS["encoder"])
        joblib.dump(self.scaler, MODEL_ARTIFACT_PATHS["scaler"])
        joblib.dump(self.family_encoder, MODEL_ARTIFACT_PATHS["family_encoder"])
        with open(MODEL_ARTIFACT_PATHS["feature_names"], "w") as f:
            json.dump(self.feature_names, f, indent=2)

    @classmethod
    def load(cls) -> "FeatureArtifacts":
        obj = cls()
        obj.encoder = joblib.load(MODEL_ARTIFACT_PATHS["encoder"])
        obj.scaler = joblib.load(MODEL_ARTIFACT_PATHS["scaler"])
        obj.family_encoder = joblib.load(MODEL_ARTIFACT_PATHS["family_encoder"])
        with open(MODEL_ARTIFACT_PATHS["feature_names"]) as f:
            obj.feature_names = json.load(f)
        return obj
