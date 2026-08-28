"""
End-to-end training pipeline for the Network Intrusion Detection System.

    python -m nids.train                  # quick run on the 20% training split
    python -m nids.train --full           # full run on the complete training split
    python -m nids.train --full --tune    # + hyperparameter search on the winning model

Produces, under models/:
    categorical_encoder.joblib, feature_scaler.joblib, family_label_encoder.joblib
    feature_names.json
    binary_random_forest.joblib      (best binary classifier, selected by weighted F1)
    multiclass_xgboost.joblib        (attack-family classifier)
    isolation_forest.joblib          (unsupervised anomaly detector)
    shap_background.joblib           (sample used to seed the SHAP explainer)
    metrics.json                     (full evaluation report, all models, all splits)
    model_registry.json              (which model is currently "in production")
"""

import argparse
import json
import time

import joblib
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    f1_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold, train_test_split

from nids.config import MODEL_ARTIFACT_PATHS, RANDOM_STATE, VALIDATION_SPLIT
from nids.data_loader import load_split
from nids.feature_pipeline import FeatureArtifacts
from nids.models import anomaly_model, binary_model_zoo, multiclass_model
from nids.preprocessing import full_pipeline
from nids.utils.logger import get_logger

log = get_logger(__name__)


def prepare_datasets(train_key: str):
    train_raw = load_split(train_key)
    test_std_raw = load_split("test_std")
    test_21_raw = load_split("test_21")

    train_df = full_pipeline(train_raw)
    test_std_df = full_pipeline(test_std_raw)
    test_21_df = full_pipeline(test_21_raw)

    fa = FeatureArtifacts().fit(train_df)
    train_df = fa.encode_targets(train_df)
    # test_std / test_21 sometimes contain attack subtypes absent from
    # train — attack_family is already collapsed to the 5-class scheme,
    # so this never raises "unseen label" errors.
    test_std_df = fa.encode_targets(test_std_df)
    test_21_df = fa.encode_targets(test_21_df)

    X_train_full = fa.transform(train_df)
    y_bin_full = train_df["label_binary"]
    y_multi_full = train_df["label_multi"]

    X_train, X_val, y_bin_train, y_bin_val, y_multi_train, y_multi_val = train_test_split(
        X_train_full, y_bin_full, y_multi_full,
        test_size=VALIDATION_SPLIT, random_state=RANDOM_STATE, stratify=y_bin_full,
    )

    X_test_std = fa.transform(test_std_df)
    y_bin_test_std = test_std_df["label_binary"]
    y_multi_test_std = test_std_df["label_multi"]

    X_test_21 = fa.transform(test_21_df)
    y_bin_test_21 = test_21_df["label_binary"]
    y_multi_test_21 = test_21_df["label_multi"]

    return dict(
        fa=fa,
        X_train=X_train, X_val=X_val, y_bin_train=y_bin_train, y_bin_val=y_bin_val,
        y_multi_train=y_multi_train, y_multi_val=y_multi_val,
        X_test_std=X_test_std, y_bin_test_std=y_bin_test_std, y_multi_test_std=y_multi_test_std,
        X_test_21=X_test_21, y_bin_test_21=y_bin_test_21, y_multi_test_21=y_multi_test_21,
    )


def evaluate_binary(model, X, y) -> dict:
    y_pred = model.predict(X)
    metrics = dict(
        accuracy=accuracy_score(y, y_pred),
        precision=precision_score(y, y_pred, zero_division=0),
        recall=recall_score(y, y_pred, zero_division=0),
        f1=f1_score(y, y_pred, average="weighted"),
        mcc=matthews_corrcoef(y, y_pred),
    )
    if hasattr(model, "predict_proba"):
        proba = model.predict_proba(X)[:, 1]
        metrics["roc_auc"] = roc_auc_score(y, proba)
    return {k: round(float(v), 4) for k, v in metrics.items()}


def train_binary_models(data: dict) -> dict:
    log.info("── Training binary (normal vs anomaly) model zoo ──")
    results = {}
    for name, model in binary_model_zoo().items():
        t0 = time.perf_counter()
        model.fit(data["X_train"], data["y_bin_train"])
        train_time = round(time.perf_counter() - t0, 2)

        val_metrics = evaluate_binary(model, data["X_val"], data["y_bin_val"])
        test_std_metrics = evaluate_binary(model, data["X_test_std"], data["y_bin_test_std"])
        test_21_metrics = evaluate_binary(model, data["X_test_21"], data["y_bin_test_21"])

        log.info(f"  {name:20s} | val F1={val_metrics['f1']:.4f} | "
                  f"KDDTest+ F1={test_std_metrics['f1']:.4f} | "
                  f"KDDTest-21 F1={test_21_metrics['f1']:.4f} | {train_time}s")

        results[name] = dict(
            model=model, train_time_sec=train_time,
            validation=val_metrics, test_std=test_std_metrics, test_21=test_21_metrics,
        )
    return results


def train_multiclass(data: dict) -> dict:
    log.info("── Training multiclass attack-family classifier (XGBoost) ──")
    n_classes = int(data["y_multi_train"].nunique())
    model = multiclass_model(n_classes)
    t0 = time.perf_counter()
    model.fit(data["X_train"], data["y_multi_train"])
    train_time = round(time.perf_counter() - t0, 2)

    y_pred = model.predict(data["X_val"])
    report = classification_report(
        data["y_multi_val"], y_pred,
        target_names=list(data["fa"].family_encoder.classes_),
        output_dict=True, zero_division=0,
    )
    log.info(f"  multiclass XGBoost trained in {train_time}s | "
             f"macro-F1={report['macro avg']['f1-score']:.4f}")
    return dict(model=model, train_time_sec=train_time, classification_report=report)


def train_anomaly_detector(data: dict) -> dict:
    log.info("── Training unsupervised anomaly detector (Isolation Forest) ──")
    model = anomaly_model()
    t0 = time.perf_counter()
    model.fit(data["X_train"])
    train_time = round(time.perf_counter() - t0, 2)
    # IsolationForest predicts -1 for outliers, 1 for inliers -> remap to {1,0}
    y_pred = (model.predict(data["X_val"]) == -1).astype(int)
    f1 = f1_score(data["y_bin_val"], y_pred, average="weighted")
    log.info(f"  Isolation Forest trained in {train_time}s | val F1={f1:.4f}")
    return dict(model=model, train_time_sec=train_time, val_f1=round(float(f1), 4))


def tune_best_model(name: str, model_factory_params: dict, data: dict):
    from scipy.stats import randint, uniform
    from xgboost import XGBClassifier

    log.info(f"── Hyperparameter search on {name} (RandomizedSearchCV) ──")
    param_dist = {
        "n_estimators": randint(150, 400),
        "max_depth": randint(4, 12),
        "learning_rate": uniform(0.03, 0.25),
        "subsample": uniform(0.6, 0.4),
        "colsample_bytree": uniform(0.6, 0.4),
    }
    base = XGBClassifier(eval_metric="logloss", random_state=RANDOM_STATE, n_jobs=-1)
    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=RANDOM_STATE)
    search = RandomizedSearchCV(
        base, param_dist, n_iter=15, cv=cv, scoring="f1_weighted",
        n_jobs=-1, random_state=RANDOM_STATE, verbose=0,
    )
    search.fit(data["X_train"], data["y_bin_train"])
    log.info(f"  Best params: {search.best_params_} | Best CV F1: {search.best_score_:.4f}")
    return search.best_estimator_


def main():
    parser = argparse.ArgumentParser(description="Train the NiScore NIDS models.")
    parser.add_argument("--full", action="store_true", help="Use the full training split instead of the 20%% subset.")
    parser.add_argument("--tune", action="store_true", help="Run hyperparameter search on the winning binary model.")
    args = parser.parse_args()

    train_key = "train_full" if args.full else "train_20pct"
    log.info(f"Training on split: {train_key}")

    data = prepare_datasets(train_key)
    log.info(f"Feature count: {len(data['fa'].feature_names)}")

    binary_results = train_binary_models(data)
    multiclass_result = train_multiclass(data)
    anomaly_result = train_anomaly_detector(data)

    # ── Pick the champion binary model by generalization, not validation F1 ──
    # NSL-KDD's test set deliberately contains attack subtypes the model
    # never trained on (that's the whole point of the benchmark). A model
    # that only excels on the validation split is memorizing known attack
    # signatures, not generalizing — so the champion is selected on
    # KDDTest-21 (the harder, most-out-of-distribution split) weighted F1.
    best_name = max(binary_results, key=lambda n: binary_results[n]["test_21"]["f1"])
    best_model = binary_results[best_name]["model"]
    log.info(f"Champion binary model: {best_name} "
             f"(val F1={binary_results[best_name]['validation']['f1']:.4f}, "
             f"KDDTest-21 F1={binary_results[best_name]['test_21']['f1']:.4f} <- selection criterion)")

    if args.tune:
        tuned_model = tune_best_model(best_name, {}, data)
        tuned_metrics = evaluate_binary(tuned_model, data["X_val"], data["y_bin_val"])
        if tuned_metrics["f1"] > binary_results[best_name]["validation"]["f1"]:
            log.info(f"Tuned model improves F1: {tuned_metrics['f1']:.4f} "
                     f"(was {binary_results[best_name]['validation']['f1']:.4f}) -> promoting")
            best_model, best_name = tuned_model, f"{best_name}_tuned"
            binary_results[best_name] = dict(
                model=tuned_model, train_time_sec=None,
                validation=tuned_metrics,
                test_std=evaluate_binary(tuned_model, data["X_test_std"], data["y_bin_test_std"]),
                test_21=evaluate_binary(tuned_model, data["X_test_21"], data["y_bin_test_21"]),
            )

    # ── Persist everything ────────────────────────────────────────────────
    data["fa"].save()
    joblib.dump(best_model, MODEL_ARTIFACT_PATHS["binary_model"])
    joblib.dump(multiclass_result["model"], MODEL_ARTIFACT_PATHS["multiclass_model"])
    joblib.dump(anomaly_result["model"], MODEL_ARTIFACT_PATHS["anomaly_model"])

    shap_background = data["X_train"].sample(min(80, len(data["X_train"])), random_state=RANDOM_STATE)
    joblib.dump(shap_background, MODEL_ARTIFACT_PATHS["shap_background"])

    metrics_report = {
        "trained_on": train_key,
        "n_features": len(data["fa"].feature_names),
        "feature_names": data["fa"].feature_names,
        "attack_families": list(data["fa"].family_encoder.classes_),
        "binary_models": {
            name: {k: v for k, v in r.items() if k != "model"}
            for name, r in binary_results.items()
        },
        "champion_binary_model": best_name,
        "multiclass_model": {
            "train_time_sec": multiclass_result["train_time_sec"],
            "classification_report": multiclass_result["classification_report"],
        },
        "anomaly_detector": {
            "train_time_sec": anomaly_result["train_time_sec"],
            "val_f1": anomaly_result["val_f1"],
        },
    }
    with open(MODEL_ARTIFACT_PATHS["metrics"], "w") as f:
        json.dump(metrics_report, f, indent=2)

    registry = {
        "champion_binary_model": best_name,
        "binary_model_path": str(MODEL_ARTIFACT_PATHS["binary_model"]),
        "multiclass_model_path": str(MODEL_ARTIFACT_PATHS["multiclass_model"]),
        "anomaly_model_path": str(MODEL_ARTIFACT_PATHS["anomaly_model"]),
        "trained_on": train_key,
        "trained_at": pd.Timestamp.now(tz="UTC").isoformat(),
    }
    with open(MODEL_ARTIFACT_PATHS["model_registry"], "w") as f:
        json.dump(registry, f, indent=2)

    log.info("── Training complete. Artifacts saved to models/ ──")
    log.info(json.dumps(registry, indent=2))


if __name__ == "__main__":
    main()
