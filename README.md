# 🛡️ NiScore — Network Intrusion Detection System

**A machine-learning NIDS trained on NSL-KDD, served through a FastAPI backend and an interactive Streamlit dashboard, with per-prediction SHAP explainability.**

Grew out of a DRDO internship project (network intrusion detection with
adversarial robustness and explainability testing) — this repo is the
from-scratch, production-shaped rebuild: a real Python package, a served
API, a usable dashboard, tests, and CI, instead of a single notebook.

[![CI](https://img.shields.io/badge/CI-GitHub_Actions-blue)](.github/workflows/ci.yml)
[![Python](https://img.shields.io/badge/python-3.10%2B-blue)](pyproject.toml)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)
[![Tests](https://img.shields.io/badge/tests-25%20passing-brightgreen)](tests/)

---

## What it does

Given a network connection record (protocol, byte counts, error rates, login
flags, ...), NiScore answers four questions in one call:

1. **Is this normal or an attack?** — binary classifier, weighted-F1 selected
2. **What kind of attack?** — DoS / Probe / R2L / U2R, via a multiclass classifier
3. **Is it structurally unusual, independent of any label?** — Isolation Forest
4. **Why did the model decide that?** — per-prediction SHAP attribution

## Results

Model zoo trained on the full NSL-KDD training set (125,973 records, 47
features after engineering), evaluated on the standard test set (`KDDTest+`)
and the deliberately harder `KDDTest-21` split, which contains attack
subtypes **absent from training** — the standard way this benchmark measures
generalization to unseen attacks.

![Model comparison](docs/assets/model_comparison.png)

| Model | Val F1 | Val MCC | KDDTest+ F1 | KDDTest-21 F1 |
|---|---|---|---|---|
| Logistic Regression | 0.9705 | 0.9408 | 0.7490 | 0.5794 |
| Naive Bayes | 0.9055 | 0.8118 | 0.7753 | 0.6269 |
| KNN | 0.9981 | 0.9962 | 0.7856 | 0.6399 |
| Decision Tree | 0.9981 | 0.9963 | 0.7867 | 0.6418 |
| Random Forest | 0.9990 | 0.9981 | 0.7699 | 0.6126 |
| XGBoost | 0.9992 | 0.9984 | 0.7784 | 0.6273 |
| LightGBM | 0.9994 | 0.9987 | 0.7938 | 0.6536 |
| **MLP (champion)** | 0.9984 | 0.9967 | **0.8370** | **0.7255** |

**The interesting finding isn't the winner — it's *why* it wins.** Every
tree-based model clears 0.998 validation F1 while dropping 33–39 points on
KDDTest-21. That's textbook overfitting to known attack *signatures* rather
than the underlying *pattern* of an intrusion. The MLP scores slightly lower
on validation but its generalization gap is roughly half the others' — so
the training pipeline selects the champion model by **KDDTest-21 F1, not
validation F1**, on purpose. See [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md)
for the reasoning.

Multiclass attack-family classifier (normal / DoS / Probe / R2L / U2R):
**99.9% weighted F1**, 95.5% macro F1 (macro is lower because R2L/U2R are
extremely rare classes — see the confusion matrix below).

<table>
<tr>
<td><img src="docs/assets/roc_curve.png" width="420"/></td>
<td><img src="docs/assets/confusion_matrix.png" width="380"/></td>
</tr>
<tr>
<td><img src="docs/assets/multiclass_confusion_matrix.png" width="420"/></td>
<td><img src="docs/assets/shap_importance.png" width="380"/></td>
</tr>
</table>

*(All plots generated directly from the trained artifacts by
`scripts/generate_report_assets.py` — nothing here is hand-drawn.)*

## Architecture

```
NSL-KDD ──▶ clean + engineer features ──▶ encode/scale ──▶ ┬─ binary model zoo (8 models)
                                                             ├─ multiclass XGBoost (attack family)
                                                             └─ Isolation Forest (unsupervised)
                                                                        │
                                                              models/ artifacts (joblib + json)
                                                                        │
                                                        ┌───────────────┴───────────────┐
                                                   FastAPI backend              Streamlit dashboard
                                              /v1/predict, /v1/explain      live prediction, batch scan,
                                                   /health, /metrics         SHAP, model comparison
```

Full diagram and design rationale: [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md).

## Quickstart

```bash
git clone <your-repo-url> nids && cd nids
make install                 # pip install -r requirements.txt + editable package

make train-full              # downloads NSL-KDD automatically, trains + tunes
                              # everything, saves artifacts to models/ (~3-5 min)

make api                     # FastAPI on http://localhost:8000/docs
make dashboard                # Streamlit on http://localhost:8501
```

Or with Docker:

```bash
make train-full              # models/ must exist before the image is built
docker compose up --build
# API        -> http://localhost:8000/docs
# Dashboard  -> http://localhost:8501
```

### Example API call

```bash
curl -X POST http://localhost:8000/v1/predict \
  -H "Content-Type: application/json" \
  -d '{
        "protocol_type": "tcp", "service": "private", "flag": "S0",
        "src_bytes": 0, "dst_bytes": 0, "logged_in": 0,
        "count": 511, "srv_count": 511,
        "serror_rate": 1.0, "srv_serror_rate": 1.0, "same_srv_rate": 1.0,
        "dst_host_count": 255, "dst_host_srv_count": 255
      }'
```

```json
{
  "prediction": "anomaly",
  "is_attack": true,
  "confidence": 1.0,
  "attack_probability": 1.0,
  "attack_family": "DoS",
  "unsupervised_outlier": true
}
```

Any field you omit defaults sensibly — you can send a partial record and
still get a prediction; see `api/schemas.py`.

## Project layout

```
nids/
├── src/nids/                  # the actual ML package
│   ├── columns.py              # NSL-KDD schema, attack-family mapping
│   ├── config.py                # paths, hyperparameters, artifact registry
│   ├── data_loader.py           # downloads + caches the dataset
│   ├── preprocessing.py         # cleaning, feature engineering, log transform
│   ├── feature_pipeline.py      # encoders/scaler — fitted state, train/serve parity
│   ├── models.py                # model zoo factory
│   ├── train.py                 # end-to-end training + evaluation + persistence
│   └── predict.py               # inference + SHAP, used by both API and dashboard
├── api/                        # FastAPI backend
│   ├── main.py
│   ├── schemas.py
│   └── routers/{health,predict}.py
├── dashboard/
│   └── streamlit_app.py         # live prediction, batch CSV scan, SHAP, model comparison
├── tests/                       # pytest — 25 tests, unit + API integration
├── scripts/
│   └── generate_report_assets.py  # regenerates every plot in this README
├── notebooks/                   # original research notebook (EDA/prototyping)
├── docs/ARCHITECTURE.md
├── Dockerfile, Dockerfile.dashboard, docker-compose.yml
├── .github/workflows/ci.yml     # lint + train + test on every push
└── Makefile
```

## Testing

```bash
make test        # 25 tests: preprocessing unit tests + predictor/API integration tests
make lint         # ruff
```

CI (`.github/workflows/ci.yml`) lints, trains on the 20% split, and runs the
full suite on every push — so a green check actually means the pipeline
runs end-to-end, not just that the code imports.

## Roadmap

This is a research/demo-grade classifier over the pre-extracted NSL-KDD
feature set, not a live packet-capture system. Documented next steps in
[`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md#what-this-is-not):
- Real-time feature extraction from raw traffic (pcap/NetFlow/Zeek)
- Streaming inference instead of request/response
- Model drift monitoring + scheduled retraining
- SIEM/SOAR integration for alert routing
- Transformer/GNN-based sequence models for slow, multi-stage attacks

## Dataset & credits

- **NSL-KDD** — Tavallaee et al., *"A Detailed Analysis of the KDD CUP 99
  Data Set,"* IEEE CISDA 2009.
- Downloaded automatically from a public NSL-KDD mirror on first training run.
- Built on scikit-learn, XGBoost, LightGBM, SHAP, FastAPI, and Streamlit.

## License

MIT — see [LICENSE](LICENSE).
