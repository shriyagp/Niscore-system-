"""
Generates the plots used in the README / project writeup, straight from the
trained model artifacts and metrics.json — nothing here is hand-drawn or
mocked. Run after training:

    python scripts/generate_report_assets.py
"""

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from sklearn.metrics import ConfusionMatrixDisplay, RocCurveDisplay, confusion_matrix

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from nids.config import MODEL_ARTIFACT_PATHS, ROOT_DIR
from nids.train import prepare_datasets

ASSETS_DIR = ROOT_DIR / "docs" / "assets"
ASSETS_DIR.mkdir(parents=True, exist_ok=True)

# ── Dark theme matching the dashboard ───────────────────────────────────
BG, CARD, ACC1, ACC2, ACC3, GREY, WHITE = (
    "#0f1117", "#1a1d27", "#00e5ff", "#ff4d6d", "#69ff47", "#4a4e69", "#e8eaf6",
)
plt.rcParams.update({
    "figure.facecolor": BG, "axes.facecolor": CARD, "axes.edgecolor": GREY,
    "axes.labelcolor": WHITE, "xtick.color": WHITE, "ytick.color": WHITE,
    "text.color": WHITE, "grid.color": GREY, "grid.alpha": 0.3,
    "legend.facecolor": CARD, "legend.edgecolor": GREY, "font.size": 10,
})


def main():
    with open(MODEL_ARTIFACT_PATHS["metrics"]) as f:
        metrics = json.load(f)

    # ── 1. Model comparison: validation vs KDDTest-21 (generalization) ───
    rows = []
    for name, r in metrics["binary_models"].items():
        rows.append({"model": name, "val_f1": r["validation"]["f1"], "test21_f1": r["test_21"]["f1"]})
    df = pd.DataFrame(rows).sort_values("test21_f1", ascending=False)

    fig, ax = plt.subplots(figsize=(10, 5.5))
    x = np.arange(len(df))
    w = 0.35
    ax.bar(x - w / 2, df["val_f1"], w, label="Validation F1", color=ACC1)
    ax.bar(x + w / 2, df["test21_f1"], w, label="KDDTest-21 F1 (unseen attacks)", color=ACC2)
    ax.set_xticks(x)
    ax.set_xticklabels(df["model"], rotation=30, ha="right")
    ax.set_ylabel("Weighted F1")
    ax.set_title("Model comparison: validation accuracy vs. generalization to unseen attacks", color=WHITE)
    ax.legend()
    ax.set_ylim(0, 1.05)
    fig.tight_layout()
    fig.savefig(ASSETS_DIR / "model_comparison.png", dpi=150, facecolor=BG)
    plt.close(fig)
    print("Saved model_comparison.png")

    # ── Reload data + champion model for the remaining plots ─────────────
    import joblib
    champion_name = metrics["champion_binary_model"]
    data = prepare_datasets(metrics["trained_on"])
    champion_model = joblib.load(MODEL_ARTIFACT_PATHS["binary_model"])

    # ── 2. Confusion matrix (champion, on KDDTest-21 — the hard split) ───
    y_pred = champion_model.predict(data["X_test_21"])
    cm = confusion_matrix(data["y_bin_test_21"], y_pred)
    fig, ax = plt.subplots(figsize=(5.5, 5))
    disp = ConfusionMatrixDisplay(cm, display_labels=["Normal", "Anomaly"])
    disp.plot(ax=ax, cmap="cool", colorbar=False)
    for t in disp.text_.ravel():
        t.set_color("black")
        t.set_fontweight("bold")
    ax.set_title(f"Confusion matrix — {champion_name}\non KDDTest-21 (unseen attacks)", color=WHITE)
    fig.tight_layout()
    fig.savefig(ASSETS_DIR / "confusion_matrix.png", dpi=150, facecolor=BG)
    plt.close(fig)
    print("Saved confusion_matrix.png")

    # ── 3. ROC curve (champion, on KDDTest-21) ────────────────────────────
    if hasattr(champion_model, "predict_proba"):
        fig, ax = plt.subplots(figsize=(6, 5.5))
        RocCurveDisplay.from_estimator(
            champion_model, data["X_test_21"], data["y_bin_test_21"], ax=ax, color=ACC1,
        )
        ax.plot([0, 1], [0, 1], ls="--", color=GREY)
        ax.set_title(f"ROC curve — {champion_name} on KDDTest-21", color=WHITE)
        fig.tight_layout()
        fig.savefig(ASSETS_DIR / "roc_curve.png", dpi=150, facecolor=BG)
        plt.close(fig)
        print("Saved roc_curve.png")

    # ── 4. SHAP global feature importance ─────────────────────────────────
    try:
        background = data["X_train"].sample(min(300, len(data["X_train"])), random_state=42)
        explainer = shap.TreeExplainer(champion_model) if hasattr(champion_model, "estimators_") or "XGB" in str(type(champion_model)) or "LGBM" in str(type(champion_model)) else shap.Explainer(champion_model.predict_proba, background)
        sample = data["X_val"].sample(min(300, len(data["X_val"])), random_state=42)
        if isinstance(explainer, shap.TreeExplainer):
            sv = explainer.shap_values(sample)
            sv1 = sv[1] if isinstance(sv, list) else (sv[:, :, 1] if sv.ndim == 3 else sv)
        else:
            exp = explainer(sample)
            sv1 = exp.values[:, :, 1] if exp.values.ndim == 3 else exp.values

        fig, ax = plt.subplots(figsize=(8, 7))
        shap.summary_plot(sv1, sample, feature_names=data["fa"].feature_names,
                           plot_type="bar", max_display=15, show=False)
        fig = plt.gcf()
        fig.patch.set_facecolor(BG)
        for a in fig.axes:
            a.set_facecolor(CARD)
            a.tick_params(colors=WHITE)
            a.xaxis.label.set_color(WHITE)
            a.title.set_color(WHITE)
        fig.tight_layout()
        fig.savefig(ASSETS_DIR / "shap_importance.png", dpi=150, facecolor=BG)
        plt.close(fig)
        print("Saved shap_importance.png")
    except Exception as e:
        print(f"SHAP plot skipped: {e}")

    # ── 5. Multiclass confusion matrix ────────────────────────────────────
    mc_model = joblib.load(MODEL_ARTIFACT_PATHS["multiclass_model"])
    y_pred_mc = mc_model.predict(data["X_val"])
    if hasattr(y_pred_mc, "ndim") and y_pred_mc.ndim == 2:
        y_pred_mc = np.argmax(y_pred_mc, axis=1)
    cm_mc = confusion_matrix(data["y_multi_val"], y_pred_mc)
    labels = list(data["fa"].family_encoder.classes_)
    fig, ax = plt.subplots(figsize=(7, 6))
    disp = ConfusionMatrixDisplay(cm_mc, display_labels=labels)
    disp.plot(ax=ax, cmap="cool", colorbar=False, xticks_rotation=30)
    for t in disp.text_.ravel():
        t.set_color("black")
        t.set_fontweight("bold")
    ax.set_title("Multiclass attack-family confusion matrix", color=WHITE)
    fig.tight_layout()
    fig.savefig(ASSETS_DIR / "multiclass_confusion_matrix.png", dpi=150, facecolor=BG)
    plt.close(fig)
    print("Saved multiclass_confusion_matrix.png")

    print(f"\nAll assets written to {ASSETS_DIR}")


if __name__ == "__main__":
    main()
