"""Central configuration for the NIDS project (paths, hyperparameters, constants)."""

from pathlib import Path

# ── Paths ────────────────────────────────────────────────────────────────
ROOT_DIR = Path(__file__).resolve().parents[2]
DATA_RAW_DIR = ROOT_DIR / "data" / "raw"
DATA_PROCESSED_DIR = ROOT_DIR / "data" / "processed"
MODELS_DIR = ROOT_DIR / "models"

for _d in (DATA_RAW_DIR, DATA_PROCESSED_DIR, MODELS_DIR):
    _d.mkdir(parents=True, exist_ok=True)

RAW_FILES = {
    "train_full": DATA_RAW_DIR / "KDDTrain+.txt",
    "train_20pct": DATA_RAW_DIR / "KDDTrain+_20Percent.txt",
    "test_std": DATA_RAW_DIR / "KDDTest+.txt",
    "test_21": DATA_RAW_DIR / "KDDTest-21.txt",
}

# GitHub mirror of the canonical NSL-KDD release (headerless .txt files).
DOWNLOAD_URLS = {
    "train_full": "https://raw.githubusercontent.com/jmnwong/NSL-KDD-Dataset/master/KDDTrain%2B.txt",
    "train_20pct": "https://raw.githubusercontent.com/jmnwong/NSL-KDD-Dataset/master/KDDTrain%2B_20Percent.txt",
    "test_std": "https://raw.githubusercontent.com/jmnwong/NSL-KDD-Dataset/master/KDDTest%2B.txt",
    "test_21": "https://raw.githubusercontent.com/jmnwong/NSL-KDD-Dataset/master/KDDTest-21.txt",
}

MODEL_ARTIFACT_PATHS = {
    "encoder": MODELS_DIR / "categorical_encoder.joblib",
    "scaler": MODELS_DIR / "feature_scaler.joblib",
    "family_encoder": MODELS_DIR / "family_label_encoder.joblib",
    "feature_names": MODELS_DIR / "feature_names.json",
    "binary_model": MODELS_DIR / "binary_champion_model.joblib",
    "multiclass_model": MODELS_DIR / "multiclass_xgboost.joblib",
    "anomaly_model": MODELS_DIR / "isolation_forest.joblib",
    "metrics": MODELS_DIR / "metrics.json",
    "shap_background": MODELS_DIR / "shap_background.joblib",
    "model_registry": MODELS_DIR / "model_registry.json",
}

# ── Reproducibility ─────────────────────────────────────────────────────
RANDOM_STATE = 42

# ── Train/val split ─────────────────────────────────────────────────────
VALIDATION_SPLIT = 0.15

# ── Model hyperparameters ───────────────────────────────────────────────
RF_PARAMS = dict(
    n_estimators=300,
    max_depth=None,
    min_samples_leaf=2,
    n_jobs=-1,
    random_state=RANDOM_STATE,
    class_weight="balanced",
)

XGB_PARAMS = dict(
    n_estimators=250,
    max_depth=7,
    learning_rate=0.1,
    subsample=0.85,
    colsample_bytree=0.85,
    eval_metric="mlogloss",
    random_state=RANDOM_STATE,
    n_jobs=-1,
)

LGBM_PARAMS = dict(
    n_estimators=250,
    random_state=RANDOM_STATE,
    class_weight="balanced",
    n_jobs=-1,
    verbose=-1,
)

MLP_PARAMS = dict(
    hidden_layer_sizes=(128, 64, 32),
    activation="relu",
    alpha=1e-4,
    learning_rate_init=1e-3,
    max_iter=200,
    early_stopping=True,
    n_iter_no_change=10,
    random_state=RANDOM_STATE,
)

ISOLATION_FOREST_PARAMS = dict(
    n_estimators=200,
    random_state=RANDOM_STATE,
    n_jobs=-1,
)

API_TITLE = "NiScore NIDS API"
API_VERSION = "1.0.0"
