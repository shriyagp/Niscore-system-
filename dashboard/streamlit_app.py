"""
NiScore — interactive Streamlit dashboard for the Network Intrusion
Detection System. Talks directly to the nids package (no API dependency
needed to run this locally), so it also works as a fully offline demo.

Run:
    streamlit run dashboard/streamlit_app.py
"""

import sys
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from nids.config import MODEL_ARTIFACT_PATHS
from nids.predict import get_predictor

st.set_page_config(
    page_title="NiScore — Network Intrusion Detection",
    page_icon="🛡️",
    layout="wide",
)

# ── Styling ──────────────────────────────────────────────────────────────
st.markdown("""
<style>
    .metric-card {background-color:#1a1d27;padding:1rem;border-radius:10px;border:1px solid #2a2d3a;}
    div[data-testid="stMetricValue"] {font-size: 1.6rem;}
    .verdict-normal {color:#69ff47;font-weight:700;font-size:1.4rem;}
    .verdict-attack {color:#ff4d6d;font-weight:700;font-size:1.4rem;}
</style>
""", unsafe_allow_html=True)


@st.cache_resource
def load_predictor():
    return get_predictor()


def models_trained() -> bool:
    return MODEL_ARTIFACT_PATHS["binary_model"].exists()


st.title("🛡️ NiScore — Network Intrusion Detection System")
st.caption(
    "ML-powered NIDS trained on NSL-KDD — binary anomaly detection, attack-family "
    "classification, unsupervised outlier flagging, and SHAP explainability."
)

if not models_trained():
    st.error(
        "No trained models found under `models/`. Run `python -m nids.train --full` "
        "first, then reload this page."
    )
    st.stop()

predictor = load_predictor()

tab_predict, tab_batch, tab_explain, tab_performance, tab_about = st.tabs(
    ["🔍 Live Prediction", "📂 Batch Scan (CSV)", "🧠 Explainability", "📊 Model Performance", "ℹ️ About"]
)

# ═══════════════════════════════════════════════════════════════════════
# TAB 1 — Live single-record prediction
# ═══════════════════════════════════════════════════════════════════════
with tab_predict:
    st.subheader("Score a single connection record")

    presets = {
        "Custom": {},
        "Normal web browsing": dict(
            protocol_type="tcp", service="http", flag="SF", src_bytes=491, dst_bytes=300,
            logged_in=1, count=2, srv_count=2, same_srv_rate=1.0,
            dst_host_count=150, dst_host_srv_count=25,
        ),
        "SYN flood (DoS)": dict(
            protocol_type="tcp", service="private", flag="S0", src_bytes=0, dst_bytes=0,
            logged_in=0, count=511, srv_count=511, serror_rate=1.0, srv_serror_rate=1.0,
            same_srv_rate=1.0, dst_host_count=255, dst_host_srv_count=255,
            dst_host_serror_rate=1.0, dst_host_srv_serror_rate=1.0,
        ),
        "Port scan (Probe)": dict(
            protocol_type="tcp", service="private", flag="REJ", src_bytes=0, dst_bytes=0,
            logged_in=0, count=200, srv_count=1, rerror_rate=1.0, srv_rerror_rate=1.0,
            diff_srv_rate=1.0, dst_host_count=255, dst_host_srv_count=1,
            dst_host_diff_srv_rate=1.0, dst_host_rerror_rate=1.0,
        ),
        "Privilege escalation (U2R)": dict(
            protocol_type="tcp", service="telnet", flag="SF", src_bytes=1200, dst_bytes=8500,
            logged_in=1, root_shell=1, su_attempted=1, num_root=3, num_file_creations=2,
            num_shells=1, count=1, srv_count=1,
        ),
    }

    preset_name = st.selectbox("Load a preset (or start from Custom and edit freely)", list(presets.keys()))
    preset = presets[preset_name]

    with st.form("predict_form"):
        c1, c2, c3, c4 = st.columns(4)
        with c1:
            st.markdown("**Connection basics**")
            protocol_type = st.selectbox("protocol_type", ["tcp", "udp", "icmp"],
                                          index=["tcp", "udp", "icmp"].index(preset.get("protocol_type", "tcp")))
            service = st.text_input("service", preset.get("service", "http"))
            flag = st.selectbox("flag", ["SF", "S0", "S1", "S2", "S3", "REJ", "RSTO", "RSTR", "SH", "OTH"],
                                 index=["SF", "S0", "S1", "S2", "S3", "REJ", "RSTO", "RSTR", "SH", "OTH"]
                                 .index(preset.get("flag", "SF")))
            duration = st.number_input("duration", value=float(preset.get("duration", 0)))
            src_bytes = st.number_input("src_bytes", value=float(preset.get("src_bytes", 491)))
            dst_bytes = st.number_input("dst_bytes", value=float(preset.get("dst_bytes", 300)))
        with c2:
            st.markdown("**Content / privilege**")
            logged_in = st.selectbox("logged_in", [0, 1], index=preset.get("logged_in", 1))
            num_failed_logins = st.number_input("num_failed_logins", value=int(preset.get("num_failed_logins", 0)), step=1)
            root_shell = st.selectbox("root_shell", [0, 1], index=preset.get("root_shell", 0))
            su_attempted = st.selectbox("su_attempted", [0, 1], index=preset.get("su_attempted", 0))
            num_root = st.number_input("num_root", value=int(preset.get("num_root", 0)), step=1)
            hot = st.number_input("hot", value=int(preset.get("hot", 0)), step=1)
        with c3:
            st.markdown("**Traffic rates**")
            count = st.number_input("count", value=int(preset.get("count", 2)), step=1)
            srv_count = st.number_input("srv_count", value=int(preset.get("srv_count", 2)), step=1)
            serror_rate = st.slider("serror_rate", 0.0, 1.0, float(preset.get("serror_rate", 0.0)))
            rerror_rate = st.slider("rerror_rate", 0.0, 1.0, float(preset.get("rerror_rate", 0.0)))
            same_srv_rate = st.slider("same_srv_rate", 0.0, 1.0, float(preset.get("same_srv_rate", 1.0)))
            diff_srv_rate = st.slider("diff_srv_rate", 0.0, 1.0, float(preset.get("diff_srv_rate", 0.0)))
        with c4:
            st.markdown("**Destination-host stats**")
            dst_host_count = st.number_input("dst_host_count", value=int(preset.get("dst_host_count", 150)), step=1)
            dst_host_srv_count = st.number_input("dst_host_srv_count", value=int(preset.get("dst_host_srv_count", 25)), step=1)
            dst_host_serror_rate = st.slider("dst_host_serror_rate", 0.0, 1.0, float(preset.get("dst_host_serror_rate", 0.0)))
            dst_host_rerror_rate = st.slider("dst_host_rerror_rate", 0.0, 1.0, float(preset.get("dst_host_rerror_rate", 0.0)))

        submitted = st.form_submit_button("🔍 Analyze Connection", type="primary", use_container_width=True)

    if submitted:
        record = dict(
            duration=duration, protocol_type=protocol_type, service=service, flag=flag,
            src_bytes=src_bytes, dst_bytes=dst_bytes, logged_in=logged_in,
            num_failed_logins=num_failed_logins, root_shell=root_shell, su_attempted=su_attempted,
            num_root=num_root, hot=hot, count=count, srv_count=srv_count,
            serror_rate=serror_rate, rerror_rate=rerror_rate, same_srv_rate=same_srv_rate,
            diff_srv_rate=diff_srv_rate, dst_host_count=dst_host_count,
            dst_host_srv_count=dst_host_srv_count, dst_host_serror_rate=dst_host_serror_rate,
            dst_host_rerror_rate=dst_host_rerror_rate,
        )
        st.session_state["last_record"] = record
        result = predictor.predict_one(record)
        st.session_state["last_result"] = result

    if "last_result" in st.session_state:
        result = st.session_state["last_result"]
        st.divider()
        rc1, rc2, rc3, rc4 = st.columns(4)
        verdict_class = "verdict-attack" if result["is_attack"] else "verdict-normal"
        verdict_icon = "🚨" if result["is_attack"] else "✅"
        rc1.markdown(f"**Verdict**<br><span class='{verdict_class}'>{verdict_icon} "
                      f"{result['prediction'].upper()}</span>", unsafe_allow_html=True)
        rc2.metric("Confidence", f"{result['confidence']:.1%}")
        rc3.metric("Attack probability", f"{result['attack_probability']:.1%}")
        rc4.metric("Attack family", result["attack_family"])

        if result["unsupervised_outlier"]:
            st.info("🔎 The unsupervised Isolation Forest also flags this record as structurally "
                    "unusual — independent signal, no labels used.")

# ═══════════════════════════════════════════════════════════════════════
# TAB 2 — Batch CSV scan
# ═══════════════════════════════════════════════════════════════════════
with tab_batch:
    st.subheader("Scan a batch of connection records")
    st.caption(
        "Upload a CSV with NSL-KDD-style columns (any subset — missing columns default to 0). "
        "Useful for scoring exported firewall/NetFlow logs converted to this schema."
    )
    uploaded = st.file_uploader("Upload CSV", type=["csv"])

    if uploaded is not None:
        df_in = pd.read_csv(uploaded)
        st.write(f"Loaded **{len(df_in)}** records with columns: `{list(df_in.columns)}`")
        if st.button("🚀 Run batch scan", type="primary"):
            with st.spinner("Scoring..."):
                records = df_in.to_dict(orient="records")
                results = predictor.predict_batch(records)
            res_df = pd.DataFrame(results)
            out_df = pd.concat([df_in.reset_index(drop=True), res_df], axis=1)

            n_attack = int(res_df["is_attack"].sum())
            m1, m2, m3 = st.columns(3)
            m1.metric("Total scanned", len(res_df))
            m2.metric("Flagged anomalous", n_attack)
            m3.metric("Attack rate", f"{n_attack/len(res_df):.1%}")

            fam_counts = res_df.loc[res_df.is_attack, "attack_family"].value_counts()
            if len(fam_counts):
                st.plotly_chart(
                    px.bar(fam_counts, title="Detected attack families", labels={"value": "count", "index": "family"}),
                    use_container_width=True,
                )

            st.dataframe(out_df, use_container_width=True, height=350)
            st.download_button(
                "⬇️ Download results as CSV",
                out_df.to_csv(index=False).encode(),
                file_name="niscore_batch_results.csv",
                mime="text/csv",
            )

# ═══════════════════════════════════════════════════════════════════════
# TAB 3 — Explainability
# ═══════════════════════════════════════════════════════════════════════
with tab_explain:
    st.subheader("Why did the model make that call?")
    if "last_record" not in st.session_state:
        st.info("Run a prediction in the **Live Prediction** tab first, then come back here "
                "to see the SHAP explanation for that record.")
    else:
        st.caption("SHAP feature attributions for the most recent prediction "
                    "(positive = pushes toward 'attack', negative = pushes toward 'normal').")
        if st.button("🧠 Generate SHAP explanation"):
            with st.spinner("Computing SHAP values..."):
                explanation = predictor.explain_one(st.session_state["last_record"])
            if not explanation.get("supported"):
                st.warning(explanation.get("reason", "Explanation not available for this model."))
            else:
                feats = explanation["top_features"]
                exp_df = pd.DataFrame(feats)
                exp_df["direction"] = exp_df["shap_value"].apply(lambda v: "→ attack" if v > 0 else "→ normal")
                fig = go.Figure(go.Bar(
                    x=exp_df["shap_value"],
                    y=exp_df["feature"],
                    orientation="h",
                    marker_color=["#ff4d6d" if v > 0 else "#00e5ff" for v in exp_df["shap_value"]],
                ))
                fig.update_layout(title="Top SHAP feature contributions", xaxis_title="SHAP value",
                                   yaxis=dict(autorange="reversed"), height=400)
                st.plotly_chart(fig, use_container_width=True)
                st.dataframe(exp_df, use_container_width=True)

# ═══════════════════════════════════════════════════════════════════════
# TAB 4 — Model performance dashboard (from training-time metrics.json)
# ═══════════════════════════════════════════════════════════════════════
with tab_performance:
    st.subheader("Model comparison & generalization analysis")
    import json
    with open(MODEL_ARTIFACT_PATHS["metrics"]) as f:
        metrics = json.load(f)

    st.caption(f"Trained on: `{metrics['trained_on']}` | Features: {metrics['n_features']} | "
               f"Champion model: **{metrics['champion_binary_model']}**")

    rows = []
    for name, r in metrics["binary_models"].items():
        rows.append({
            "Model": name,
            "Val F1": r["validation"]["f1"],
            "Val MCC": r["validation"]["mcc"],
            "Val ROC-AUC": r["validation"].get("roc_auc", float("nan")),
            "KDDTest+ F1": r["test_std"]["f1"],
            "KDDTest-21 F1": r["test_21"]["f1"],
            "Generalization gap": round(r["validation"]["f1"] - r["test_21"]["f1"], 4),
            "Train time (s)": r["train_time_sec"],
        })
    perf_df = pd.DataFrame(rows).sort_values("KDDTest-21 F1", ascending=False)
    st.dataframe(perf_df, use_container_width=True)

    st.markdown("#### Validation accuracy vs. generalization to unseen attacks")
    st.caption(
        "KDDTest-21 deliberately contains attack subtypes never seen in training. A model "
        "that only looks good on the validation split — but collapses here — has memorized "
        "known signatures rather than learned the underlying pattern of an intrusion. "
        "**This is why the champion model is selected on KDDTest-21, not validation F1.**"
    )
    fig = go.Figure()
    fig.add_trace(go.Bar(name="Validation F1", x=perf_df["Model"], y=perf_df["Val F1"], marker_color="#00e5ff"))
    fig.add_trace(go.Bar(name="KDDTest-21 F1 (unseen attacks)", x=perf_df["Model"], y=perf_df["KDDTest-21 F1"], marker_color="#ff4d6d"))
    fig.update_layout(barmode="group", height=430)
    st.plotly_chart(fig, use_container_width=True)

    st.markdown("#### Multiclass attack-family classifier")
    report = metrics["multiclass_model"]["classification_report"]
    mc_rows = [
        {"family": k, **v} for k, v in report.items()
        if k not in ("accuracy",)
    ]
    st.dataframe(pd.DataFrame(mc_rows), use_container_width=True)

    st.markdown("#### Unsupervised anomaly detector (Isolation Forest)")
    st.write(f"Validation weighted-F1: **{metrics['anomaly_detector']['val_f1']}** "
             "— label-free signal used as a secondary check alongside the supervised models.")

# ═══════════════════════════════════════════════════════════════════════
# TAB 5 — About
# ═══════════════════════════════════════════════════════════════════════
with tab_about:
    st.markdown("""
### About NiScore

NiScore is a machine-learning Network Intrusion Detection System trained on the
**NSL-KDD** benchmark dataset — the cleaned, de-duplicated successor to KDD Cup 99,
still the most widely used academic benchmark for intrusion detection research.

**Pipeline**
1. **Data cleaning** — strip quoting artifacts, drop non-predictive columns.
2. **Feature engineering** — 6 derived signals (byte ratio, error-rate composite,
   privilege-escalation flag, throughput, brute-force ratio, connection density)
   on top of the 41 raw NSL-KDD features.
3. **Encoding & scaling** — ordinal-encode `protocol_type` / `service` / `flag`,
   standard-scale everything.
4. **Model zoo** — Logistic Regression, Naive Bayes, KNN, Decision Tree, Random
   Forest, XGBoost, LightGBM, and an MLP neural network are all trained and
   compared; the champion is the one that **generalizes best to unseen attack
   subtypes** (KDDTest-21), not the one with the highest validation score.
5. **Multiclass classifier** — a second XGBoost model identifies the attack
   *family*: DoS, Probe, R2L, or U2R.
6. **Unsupervised layer** — an Isolation Forest trained without labels, as an
   independent sanity check against zero-day-style traffic.
7. **Explainability** — SHAP attributions for every prediction, so a security
   analyst can see *why* a connection was flagged.

**Stack:** scikit-learn · XGBoost · LightGBM · SHAP · FastAPI · Streamlit

**Not included:** this is a research/demo-grade classifier over pre-extracted
NSL-KDD features, not a live packet-capture pipeline — see the README for
what a production deployment would still need (feature extraction from raw
traffic, streaming inference, drift monitoring, SOC integration).
""")
