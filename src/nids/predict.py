"""
Inference layer: loads the trained artifacts once, then serves predictions
for single records or batches. Used by both the FastAPI backend and the
Streamlit dashboard so there is exactly one code path from "raw connection
record" to "verdict" in production.
"""

import json
from functools import lru_cache

import joblib
import numpy as np
import pandas as pd
import shap

from nids.columns import CATEGORICAL_COLS, FEATURE_COLUMNS
from nids.config import MODEL_ARTIFACT_PATHS
from nids.feature_pipeline import FeatureArtifacts
from nids.preprocessing import add_binary_label, add_family_label, clean, engineer_features, log_transform
from nids.utils.logger import get_logger

log = get_logger(__name__)


class NIDSPredictor:
    """Loads model artifacts on first use and exposes predict / explain APIs."""

    def __init__(self):
        missing = [p for p in MODEL_ARTIFACT_PATHS.values() if not p.exists()]
        if missing:
            raise FileNotFoundError(
                "Model artifacts not found — run `python -m nids.train` first. "
                f"Missing: {[str(m) for m in missing]}"
            )
        self.fa = FeatureArtifacts.load()
        self.binary_model = joblib.load(MODEL_ARTIFACT_PATHS["binary_model"])
        self.multiclass_model = joblib.load(MODEL_ARTIFACT_PATHS["multiclass_model"])
        self.anomaly_model = joblib.load(MODEL_ARTIFACT_PATHS["anomaly_model"])
        with open(MODEL_ARTIFACT_PATHS["model_registry"]) as f:
            self.registry = json.load(f)

        self._shap_explainer = None
        try:
            self._shap_background = joblib.load(MODEL_ARTIFACT_PATHS["shap_background"])
        except FileNotFoundError:
            self._shap_background = None

        log.info(f"NIDSPredictor ready | champion model: {self.registry['champion_binary_model']}")

    @property
    def feature_names(self) -> list:
        return self.fa.feature_names

    @property
    def shap_explainer(self):
        """Tree models (RF/XGBoost/LightGBM/DecisionTree) get the fast, exact
        TreeExplainer. Everything else (MLP, KNN, Logistic Regression, ...)
        falls back to a model-agnostic Explainer seeded with a small
        background sample — slower per call, but works for any estimator."""
        if self._shap_explainer is None:
            try:
                self._shap_explainer = shap.TreeExplainer(self.binary_model)
            except Exception:
                if self._shap_background is None:
                    log.warning("SHAP background sample missing — explanations disabled.")
                    self._shap_explainer = False
                else:
                    try:
                        self._shap_explainer = shap.Explainer(
                            self.binary_model.predict_proba, self._shap_background
                        )
                    except Exception as e:
                        log.warning(f"SHAP explainer unavailable for this model type: {e}")
                        self._shap_explainer = False
        return self._shap_explainer or None

    # ── Feature preparation ──────────────────────────────────────────────
    def _records_to_features(self, records: list[dict]) -> pd.DataFrame:
        df = pd.DataFrame(records)
        for col in FEATURE_COLUMNS:
            if col not in df.columns:
                df[col] = 0
        for col in CATEGORICAL_COLS:
            df[col] = df[col].astype(str)
        df = df[FEATURE_COLUMNS]
        df["class"] = "normal"  # placeholder needed by the shared preprocessing pipeline
        df = clean(df)
        df = engineer_features(df)
        df = log_transform(df)
        df = add_family_label(df)
        df = add_binary_label(df)
        return self.fa.transform(df)

    # ── Public API ────────────────────────────────────────────────────────
    def predict_one(self, record: dict) -> dict:
        return self.predict_batch([record])[0]

    def predict_batch(self, records: list[dict]) -> list[dict]:
        X = self._records_to_features(records)

        bin_pred = self.binary_model.predict(X)
        bin_proba = (
            self.binary_model.predict_proba(X)[:, 1]
            if hasattr(self.binary_model, "predict_proba")
            else bin_pred.astype(float)
        )

        multi_pred = self.multiclass_model.predict(X)
        if hasattr(multi_pred, "ndim") and multi_pred.ndim == 2:
            multi_pred = np.argmax(multi_pred, axis=1)
        families = self.fa.decode_family(multi_pred)

        anomaly_flag = (self.anomaly_model.predict(X) == -1).astype(int)

        results = []
        for i in range(len(records)):
            is_attack = bool(bin_pred[i])
            # The binary and multiclass models are trained independently, so
            # they can occasionally disagree (binary says attack, multiclass
            # says "normal"). Surface that honestly instead of masking it.
            if is_attack:
                family = str(families[i]) if families[i] != "normal" else "unclassified"
            else:
                family = "normal"
            results.append(dict(
                prediction="anomaly" if is_attack else "normal",
                is_attack=is_attack,
                confidence=round(float(bin_proba[i] if is_attack else 1 - bin_proba[i]), 4),
                attack_probability=round(float(bin_proba[i]), 4),
                attack_family=family,
                unsupervised_outlier=bool(anomaly_flag[i]),
            ))
        return results

    def explain_one(self, record: dict, top_k: int = 8) -> dict:
        """Return the top-k SHAP feature contributions for a single record's
        anomaly-probability prediction (only supported for tree-based champion models)."""
        X = self._records_to_features([record])
        explainer = self.shap_explainer
        if explainer is None:
            return {"supported": False, "reason": "SHAP not available for this model type."}

        if isinstance(explainer, shap.TreeExplainer):
            sv = explainer.shap_values(X)
            if isinstance(sv, list):
                sv1 = sv[1][0]
            elif hasattr(sv, "ndim") and sv.ndim == 3:
                sv1 = sv[0, :, 1]
            else:
                sv1 = sv[0]
            base_val = explainer.expected_value
            if isinstance(base_val, (list, tuple, np.ndarray)):
                base_val = float(base_val[1]) if len(base_val) == 2 else float(base_val[0])
        else:
            # Model-agnostic path (shap.Explainer over predict_proba): output
            # shape is (n_samples, n_features, n_classes) — take class 1 (attack).
            exp = explainer(X)
            values = exp.values
            if values.ndim == 3:
                sv1 = values[0, :, 1]
                base_val = exp.base_values[0][1] if hasattr(exp.base_values[0], "__len__") else exp.base_values[0]
            else:
                sv1 = values[0]
                base_val = exp.base_values[0]

        contributions = sorted(
            zip(self.feature_names, [float(v) for v in sv1]),
            key=lambda kv: abs(kv[1]), reverse=True,
        )[:top_k]
        base_val = float(base_val)

        return {
            "supported": True,
            "base_value": round(float(base_val), 4),
            "top_features": [{"feature": f, "shap_value": round(v, 4)} for f, v in contributions],
        }


@lru_cache(maxsize=1)
def get_predictor() -> NIDSPredictor:
    """Process-wide singleton — model artifacts are loaded exactly once."""
    return NIDSPredictor()
