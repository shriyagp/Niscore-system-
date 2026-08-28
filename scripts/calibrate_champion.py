"""
Recalibrates the champion binary model's probability outputs.

Neural nets (and gradient-boosted trees to a lesser extent) trained to
convergence on strongly separable features tend to be overconfident —
predictions saturate near 0.0 / 1.0 with almost nothing in between, even
though the model's actual accuracy at, say, 70% predicted confidence isn't
really 70%. Platt scaling (sigmoid calibration) fixes this by fitting a
1-D logistic regression from raw score -> true probability on a held-out
split, so the output probabilities become meaningfully graded instead of
saturated.

This reuses the exact validation split from training (same RANDOM_STATE),
recalibrates the already-trained champion model against it (no retraining
of the champion itself, so this is fast), and overwrites the saved
artifact + metrics with the calibrated numbers.

Run after `python -m nids.train --full`:
    python scripts/calibrate_champion.py
"""

import json
import sys
from pathlib import Path

import joblib
from sklearn.calibration import CalibratedClassifierCV

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from nids.config import MODEL_ARTIFACT_PATHS  # noqa: E402
from nids.train import evaluate_binary, prepare_datasets  # noqa: E402
from nids.utils.logger import get_logger  # noqa: E402

log = get_logger(__name__)


def main():
    with open(MODEL_ARTIFACT_PATHS["metrics"]) as f:
        metrics = json.load(f)

    champion_model = joblib.load(MODEL_ARTIFACT_PATHS["binary_model"])
    log.info(f"Calibrating champion model: {metrics['champion_binary_model']}")

    # Rebuild the identical train/val/test splits used during training
    # (same RANDOM_STATE -> deterministic, reproducible split).
    data = prepare_datasets(metrics["trained_on"])

    try:
        from sklearn.frozen import FrozenEstimator  # scikit-learn >= 1.6
        calibrated = CalibratedClassifierCV(FrozenEstimator(champion_model), method="sigmoid")
    except ImportError:
        # scikit-learn < 1.6
        calibrated = CalibratedClassifierCV(champion_model, method="sigmoid", cv="prefit")
    calibrated.fit(data["X_val"], data["y_bin_val"])

    val_metrics = evaluate_binary(calibrated, data["X_val"], data["y_bin_val"])
    test_std_metrics = evaluate_binary(calibrated, data["X_test_std"], data["y_bin_test_std"])
    test_21_metrics = evaluate_binary(calibrated, data["X_test_21"], data["y_bin_test_21"])

    log.info(f"Before calibration -> val F1={metrics['binary_models'][metrics['champion_binary_model']]['validation']['f1']}")
    log.info(f"After calibration  -> val F1={val_metrics['f1']} | KDDTest-21 F1={test_21_metrics['f1']}")

    # Show the probability spread before vs after, so you can see the effect.
    import numpy as np
    raw_proba = champion_model.predict_proba(data["X_val"])[:, 1]
    cal_proba = calibrated.predict_proba(data["X_val"])[:, 1]
    log.info(f"Raw proba:        min={raw_proba.min():.4f} p25={np.percentile(raw_proba,25):.4f} "
              f"p50={np.percentile(raw_proba,50):.4f} p75={np.percentile(raw_proba,75):.4f} max={raw_proba.max():.4f}")
    log.info(f"Calibrated proba: min={cal_proba.min():.4f} p25={np.percentile(cal_proba,25):.4f} "
              f"p50={np.percentile(cal_proba,50):.4f} p75={np.percentile(cal_proba,75):.4f} max={cal_proba.max():.4f}")

    # ── Persist ────────────────────────────────────────────────────────
    joblib.dump(calibrated, MODEL_ARTIFACT_PATHS["binary_model"])

    champion_name = metrics["champion_binary_model"]
    metrics["binary_models"][f"{champion_name}_calibrated"] = {
        "train_time_sec": None,
        "validation": val_metrics,
        "test_std": test_std_metrics,
        "test_21": test_21_metrics,
        "note": "Sigmoid (Platt) calibration applied on top of the champion model to de-saturate probability outputs.",
    }
    metrics["champion_binary_model"] = f"{champion_name}_calibrated"
    with open(MODEL_ARTIFACT_PATHS["metrics"], "w") as f:
        json.dump(metrics, f, indent=2)

    registry_path = MODEL_ARTIFACT_PATHS["model_registry"]
    with open(registry_path) as f:
        registry = json.load(f)
    registry["champion_binary_model"] = f"{champion_name}_calibrated"
    with open(registry_path, "w") as f:
        json.dump(registry, f, indent=2)

    log.info("Calibrated model saved. Restart the API/dashboard to pick it up.")


if __name__ == "__main__":
    main()
