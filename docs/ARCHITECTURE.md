# Architecture

```
                          ┌─────────────────────────┐
                          │   NSL-KDD raw traffic    │
                          │  (KDDTrain+/KDDTest+/21) │
                          └────────────┬─────────────┘
                                       │  data_loader.py
                                       ▼
                          ┌─────────────────────────┐
                          │   Cleaning & Feature     │
                          │       Engineering        │   preprocessing.py
                          │ (6 derived signals + log │
                          │   transform + families)  │
                          └────────────┬─────────────┘
                                       │
                                       ▼
                          ┌─────────────────────────┐
                          │  Encoding & Scaling      │   feature_pipeline.py
                          │ (OrdinalEncoder,         │   FeatureArtifacts
                          │  StandardScaler,         │   (fitted, persisted,
                          │  LabelEncoder)           │    reused at inference)
                          └────────────┬─────────────┘
                                       │
                    ┌──────────────────┼──────────────────┐
                    ▼                  ▼                   ▼
          ┌──────────────────┐ ┌───────────────┐  ┌──────────────────┐
          │  Binary model zoo │ │  Multiclass    │  │  Isolation Forest │
          │ LR·NB·KNN·DT·RF·  │ │  XGBoost       │  │  (unsupervised,   │
          │ XGB·LightGBM·MLP  │ │ (DoS/Probe/    │  │   no labels)      │
          │                   │ │  R2L/U2R)      │  │                   │
          │ champion picked   │ │                │  │                   │
          │ on KDDTest-21 F1  │ │                │  │                   │
          └────────┬──────────┘ └───────┬────────┘  └─────────┬─────────┘
                    │                    │                     │
                    └────────────┬───────┴─────────────────────┘
                                 ▼
                     ┌────────────────────────┐
                     │   models/ artifacts      │  joblib + json
                     │  (encoders, scalers,     │
                     │   models, metrics,       │
                     │   SHAP background)       │
                     └────────────┬─────────────┘
                                  │  predict.py (NIDSPredictor)
                    ┌─────────────┴─────────────┐
                    ▼                            ▼
          ┌───────────────────┐        ┌──────────────────────┐
          │   FastAPI backend  │        │  Streamlit dashboard  │
          │  /v1/predict       │        │  Live prediction      │
          │  /v1/predict/batch │        │  Batch CSV scan       │
          │  /v1/explain       │        │  SHAP explainability  │
          │  /health /metrics  │        │  Model performance    │
          └───────────────────┘        └──────────────────────┘
```

## Design decisions worth calling out

**One preprocessing code path for train and serve.** `preprocessing.py` and
`feature_pipeline.py` are used identically by `train.py` and `predict.py` —
there is no separate "inference-time feature engineering" reimplementation
that could drift from what the model was actually trained on.

**Champion model selected on generalization, not validation accuracy.**
NSL-KDD's `KDDTest-21` split deliberately contains attack subtypes absent
from training. Several tree-based models hit ~0.999 validation F1 while
dropping to ~0.62–0.65 F1 on `KDDTest-21` — they memorized known attack
signatures. The MLP scores lower on validation (0.998) but holds up
far better on unseen attacks (0.73 F1), so it's selected as the production
model. See `docs/assets/model_comparison.png`.

**Two classifiers, not one.** A binary model (attack / not-attack) answers
"should this be blocked?" fast. A separate multiclass model answers "what
*kind* of attack?" for triage — training them jointly would force a
trade-off between the two objectives.

**An unsupervised layer runs alongside the supervised ones.** Isolation
Forest never sees labels, so it can flag structurally unusual traffic even
when it doesn't match any attack family the supervised models learned —
a cheap defense against attack types absent from NSL-KDD entirely.

**Explainability is per-prediction, not just global.** Every `/v1/explain`
call returns the actual SHAP attribution for *that* record, not a static
"these features matter in general" chart — this is what a SOC analyst
needs to justify an alert.

## What this is *not*

This is a research/demo-grade classifier over the pre-extracted NSL-KDD
feature set (duration, byte counts, error rates, ...), not a live
packet-capture pipeline. A production deployment would still need:
- A feature-extraction layer (e.g. from raw pcap / NetFlow / Zeek logs)
  computing these 41 features (or their modern equivalents) in real time.
- Streaming inference (Kafka/Flink) rather than request/response.
- Model drift monitoring and scheduled retraining.
- Integration with a SIEM/SOAR for alert routing.

The `README.md` "Roadmap" section tracks these as explicit next steps.
