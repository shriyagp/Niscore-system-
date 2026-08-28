"""
NiScore — polished, product-grade Streamlit dashboard for the Network
Intrusion Detection System. Talks directly to the nids package (no API
dependency needed to run this locally), so it also works as a fully
offline demo.

Run:
    streamlit run dashboard/streamlit_app.py
"""

import json
import sys
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from nids.config import MODEL_ARTIFACT_PATHS  # noqa: E402
from nids.predict import get_predictor  # noqa: E402

st.set_page_config(
    page_title="NiScore — Network Intrusion Detection",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ═══════════════════════════════════════════════════════════════════════
# GLOBAL STYLE — turns default Streamlit chrome into a product-feeling UI
# ═══════════════════════════════════════════════════════════════════════
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@500;600;700&family=Inter:wght@400;500;600&display=swap');

html, body, [class*="css"]  { font-family: 'Inter', sans-serif; }
h1, h2, h3, .hero-title { font-family: 'Space Grotesk', sans-serif !important; }

#MainMenu, footer, header {visibility: hidden;}
.block-container { padding-top: 1.4rem; max-width: 1250px; }

/* ── Hero banner ─────────────────────────────────────────────────── */
.hero {
    background: linear-gradient(120deg, #0d2b33 0%, #0b0d14 55%, #1a0d24 100%);
    border: 1px solid #1f2433;
    border-radius: 18px;
    padding: 2rem 2.2rem;
    margin-bottom: 1.6rem;
    position: relative;
    overflow: hidden;
}
.hero::after {
    content: "";
    position: absolute; top: -60%; right: -10%;
    width: 420px; height: 420px; border-radius: 50%;
    background: radial-gradient(circle, rgba(0,229,255,0.15), transparent 70%);
}
.hero-title { font-size: 2.1rem; font-weight: 700; color: #f2f4ff; margin: 0; }
.hero-sub { color: #9aa3c0; font-size: 1.02rem; margin-top: 0.4rem; max-width: 640px; }
.badge-row { margin-top: 1rem; display: flex; gap: 0.5rem; flex-wrap: wrap; }
.badge {
    display: inline-block; padding: 0.28rem 0.75rem; border-radius: 999px;
    font-size: 0.78rem; font-weight: 600; letter-spacing: 0.02em;
    border: 1px solid rgba(255,255,255,0.12); background: rgba(255,255,255,0.04); color: #cfd6f0;
}
.badge.live { color: #69ff47; border-color: rgba(105,255,71,0.35); background: rgba(105,255,71,0.08); }
.badge.model { color: #00e5ff; border-color: rgba(0,229,255,0.35); background: rgba(0,229,255,0.08); }

/* ── Glass cards ──────────────────────────────────────────────────── */
.glass-card {
    background: linear-gradient(180deg, #141824 0%, #10131c 100%);
    border: 1px solid #232838;
    border-radius: 14px;
    padding: 1.1rem 1.3rem;
    height: 100%;
}
.glass-card h4 { margin: 0 0 0.3rem 0; font-size: 0.85rem; color: #8b93b5; font-weight: 600; text-transform: uppercase; letter-spacing: 0.04em; }
.glass-card .big { font-size: 1.7rem; font-weight: 700; color: #f2f4ff; }

.verdict-normal { color:#69ff47; font-weight:700; }
.verdict-attack { color:#ff4d6d; font-weight:700; }

/* ── Tabs styled as a pill nav bar ───────────────────────────────── */
.stTabs [data-baseweb="tab-list"] {
    gap: 4px; background: #10131c; padding: 6px; border-radius: 12px; border: 1px solid #232838;
}
.stTabs [data-baseweb="tab"] {
    height: 42px; border-radius: 8px; padding: 0 18px; color: #9aa3c0; font-weight: 500;
}
.stTabs [aria-selected="true"] {
    background: #1c2334 !important; color: #00e5ff !important;
}

.footer-note { text-align:center; color:#5c6382; font-size:0.82rem; margin-top: 2.5rem; padding-top: 1rem; border-top: 1px solid #1c2130; }
.footer-note a { color: #00e5ff; text-decoration: none; }
</style>
""", unsafe_allow_html=True)


@st.cache_resource
def load_predictor():
    return get_predictor()


def models_trained() -> bool:
    return MODEL_ARTIFACT_PATHS["binary_model"].exists()


# ═══════════════════════════════════════════════════════════════════════
# HERO
# ═══════════════════════════════════════════════════════════════════════
if not models_trained():
    st.error("No trained models found under `models/`. Run `python -m nids.train --full` first, then reload this page.")
    st.stop()

predictor = load_predictor()
with open(MODEL_ARTIFACT_PATHS["metrics"]) as f:
    metrics = json.load(f)

champion = metrics["champion_binary_model"]
champion_gen_f1 = metrics["binary_models"][champion]["test_21"]["f1"]

st.markdown(f"""
<div class="hero">
    <div class="hero-title">🛡️ NiScore</div>
    <div class="hero-sub">
        Machine-learning Network Intrusion Detection System trained on NSL-KDD —
        binary anomaly detection, attack-family classification, unsupervised
        outlier flagging, and per-prediction SHAP explainability.
    </div>
    <div class="badge-row">
        <span class="badge live">● models loaded</span>
        <span class="badge model">champion: {champion}</span>
        <span class="badge">generalization F1 (unseen attacks): {champion_gen_f1:.2f}</span>
        <span class="badge">{len(predictor.feature_names)} engineered features</span>
    </div>
</div>
""", unsafe_allow_html=True)

# ═══════════════════════════════════════════════════════════════════════
# SIDEBAR
# ═══════════════════════════════════════════════════════════════════════
with st.sidebar:
    st.markdown("### 🛡️ NiScore")
    st.caption("ML-powered Network Intrusion Detection")
    st.divider()
    st.markdown("**Model summary**")
    st.write(f"Champion model: `{champion}`")
    st.write(f"Trained on: `{metrics['trained_on']}`")
    st.write(f"Attack families: {', '.join(metrics['attack_families'])}")
    st.divider()
    st.markdown("**Stack**")
    st.caption("scikit-learn · XGBoost · LightGBM · SHAP · FastAPI · Streamlit")
    st.divider()
    st.caption("Built as a production-shaped rebuild of a DRDO internship research project.")


def gauge(value: float, title: str, danger: bool) -> go.Figure:
    color = "#ff4d6d" if danger else "#69ff47"
    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=value * 100,
        number={"suffix": "%", "font": {"size": 34, "color": "#f2f4ff"}},
        title={"text": title, "font": {"size": 13, "color": "#9aa3c0"}},
        gauge={
            "axis": {"range": [0, 100], "tickcolor": "#3a4160", "tickfont": {"color": "#5c6382"}},
            "bar": {"color": color, "thickness": 0.28},
            "bgcolor": "#141824",
            "borderwidth": 0,
            "steps": [
                {"range": [0, 50], "color": "#1a1f2e"},
                {"range": [50, 100], "color": "#1e1620"},
            ],
        },
    ))
    fig.update_layout(height=220, margin=dict(l=20, r=20, t=40, b=10),
                       paper_bgcolor="rgba(0,0,0,0)", font_color="#e8eaf6")
    return fig


tab_predict, tab_batch, tab_explain, tab_performance, tab_about = st.tabs(
    ["🔍  Live Prediction", "📂  Batch Scan", "🧠  Explainability", "📊  Performance", "ℹ️  About"]
)

# ═══════════════════════════════════════════════════════════════════════
# TAB 1 — Live single-record prediction
# ═══════════════════════════════════════════════════════════════════════
with tab_predict:
    st.markdown("#### Score a single connection record")

    presets = {
        "Custom": {},
        "✅ Normal web browsing": dict(
            protocol_type="tcp", service="http", flag="SF", src_bytes=491, dst_bytes=300,
            logged_in=1, count=2, srv_count=2, same_srv_rate=1.0,
            dst_host_count=150, dst_host_srv_count=25,
        ),
        "🌊 SYN flood (DoS)": dict(
            protocol_type="tcp", service="private", flag="S0", src_bytes=0, dst_bytes=0,
            logged_in=0, count=511, srv_count=511, serror_rate=1.0, srv_serror_rate=1.0,
            same_srv_rate=1.0, dst_host_count=255, dst_host_srv_count=255,
            dst_host_serror_rate=1.0, dst_host_srv_serror_rate=1.0,
        ),
        "🔎 Port scan (Probe)": dict(
            protocol_type="tcp", service="private", flag="REJ", src_bytes=0, dst_bytes=0,
            logged_in=0, count=200, srv_count=1, rerror_rate=1.0, srv_rerror_rate=1.0,
            diff_srv_rate=1.0, dst_host_count=255, dst_host_srv_count=1,
            dst_host_diff_srv_rate=1.0, dst_host_rerror_rate=1.0,
        ),
        "🔓 Privilege escalation (U2R)": dict(
            protocol_type="tcp", service="telnet", flag="SF", src_bytes=1200, dst_bytes=8500,
            logged_in=1, root_shell=1, su_attempted=1, num_root=3, num_file_creations=2,
            num_shells=1, count=1, srv_count=1,
        ),
        "🌓 Ambiguous — low suspicion": dict(
            protocol_type="tcp", service="domain", flag="REJ", src_bytes=0, dst_bytes=0,
            logged_in=0, count=6, srv_count=3, rerror_rate=0.48,
            same_srv_rate=0.5, diff_srv_rate=0.3, dst_host_count=30, dst_host_srv_count=15,
            dst_host_rerror_rate=0.38,
        ),
        "🌗 Ambiguous — borderline": dict(
            protocol_type="tcp", service="domain", flag="REJ", src_bytes=0, dst_bytes=0,
            logged_in=0, count=7, srv_count=3, rerror_rate=0.50,
            same_srv_rate=0.5, diff_srv_rate=0.3, dst_host_count=30, dst_host_srv_count=15,
            dst_host_rerror_rate=0.40,
        ),
        "🌘 Ambiguous — high suspicion": dict(
            protocol_type="tcp", service="domain", flag="REJ", src_bytes=0, dst_bytes=0,
            logged_in=0, count=7, srv_count=3, rerror_rate=0.52,
            same_srv_rate=0.5, diff_srv_rate=0.3, dst_host_count=30, dst_host_srv_count=15,
            dst_host_rerror_rate=0.42,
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

        submitted = st.form_submit_button("🔍  Analyze Connection", type="primary", use_container_width=True)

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
        st.session_state["last_result"] = predictor.predict_one(record)

    if "last_result" in st.session_state:
        result = st.session_state["last_result"]
        st.divider()

        vc, gc1, gc2, ic = st.columns([1.1, 1, 1, 1.1])
        with vc:
            verdict_class = "verdict-attack" if result["is_attack"] else "verdict-normal"
            verdict_icon = "🚨" if result["is_attack"] else "✅"
            st.markdown(f"""
            <div class="glass-card">
                <h4>Verdict</h4>
                <div class="big {verdict_class}">{verdict_icon} {result['prediction'].upper()}</div>
                <div style="color:#8b93b5; margin-top:0.6rem; font-size:0.85rem;">
                    Attack family: <b style="color:#cfd6f0;">{result['attack_family']}</b>
                </div>
            </div>
            """, unsafe_allow_html=True)
        with gc1:
            st.plotly_chart(gauge(result["confidence"], "Confidence", danger=False), use_container_width=True)
        with gc2:
            st.plotly_chart(gauge(result["attack_probability"], "Attack probability", danger=result["is_attack"]), use_container_width=True)
        with ic:
            outlier = result["unsupervised_outlier"]
            st.markdown(f"""
            <div class="glass-card">
                <h4>Unsupervised check</h4>
                <div class="big" style="color:{'#ff4d6d' if outlier else '#69ff47'};">
                    {'⚠️ Outlier' if outlier else '✓ Typical'}
                </div>
                <div style="color:#8b93b5; margin-top:0.6rem; font-size:0.85rem;">
                    Isolation Forest — label-free structural check, independent of the classifiers above.
                </div>
            </div>
            """, unsafe_allow_html=True)

# ═══════════════════════════════════════════════════════════════════════
# TAB 2 — Batch CSV scan
# ═══════════════════════════════════════════════════════════════════════
with tab_batch:
    st.markdown("#### Scan a batch of connection records")
    st.caption(
        "Upload a CSV with NSL-KDD-style columns (any subset — missing columns default to 0). "
        "Useful for scoring exported firewall/NetFlow logs converted to this schema."
    )
    uploaded = st.file_uploader("Upload CSV", type=["csv"], label_visibility="collapsed")

    if uploaded is not None:
        df_in = pd.read_csv(uploaded)
        st.write(f"Loaded **{len(df_in)}** records with columns: `{list(df_in.columns)}`")
        if st.button("🚀  Run batch scan", type="primary"):
            with st.spinner("Scoring..."):
                records = df_in.to_dict(orient="records")
                results = predictor.predict_batch(records)
            res_df = pd.DataFrame(results)
            out_df = pd.concat([df_in.reset_index(drop=True), res_df], axis=1)
            n_attack = int(res_df["is_attack"].sum())

            m1, m2, m3, m4 = st.columns(4)
            for col, label, value in [
                (m1, "Total scanned", len(res_df)),
                (m2, "Flagged anomalous", n_attack),
                (m3, "Attack rate", f"{n_attack/len(res_df):.1%}"),
                (m4, "Outlier flags", int(res_df['unsupervised_outlier'].sum())),
            ]:
                col.markdown(f'<div class="glass-card"><h4>{label}</h4><div class="big">{value}</div></div>',
                              unsafe_allow_html=True)

            st.write("")
            pc1, pc2 = st.columns(2)
            with pc1:
                donut = px.pie(
                    names=["Normal", "Anomaly"], values=[len(res_df) - n_attack, n_attack],
                    hole=0.62, color=["Normal", "Anomaly"],
                    color_discrete_map={"Normal": "#69ff47", "Anomaly": "#ff4d6d"},
                    title="Verdict split",
                )
                donut.update_layout(paper_bgcolor="rgba(0,0,0,0)", font_color="#e8eaf6", height=330)
                st.plotly_chart(donut, use_container_width=True)
            with pc2:
                fam_counts = res_df.loc[res_df.is_attack, "attack_family"].value_counts()
                if len(fam_counts):
                    bar = px.bar(fam_counts, title="Detected attack families",
                                  labels={"value": "count", "index": "family"}, color_discrete_sequence=["#00e5ff"])
                    bar.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                                       font_color="#e8eaf6", height=330, showlegend=False)
                    st.plotly_chart(bar, use_container_width=True)
                else:
                    st.info("No attacks detected in this batch.")

            st.dataframe(out_df, use_container_width=True, height=320)
            st.download_button(
                "⬇️  Download results as CSV",
                out_df.to_csv(index=False).encode(),
                file_name="niscore_batch_results.csv",
                mime="text/csv",
            )

# ═══════════════════════════════════════════════════════════════════════
# TAB 3 — Explainability
# ═══════════════════════════════════════════════════════════════════════
with tab_explain:
    st.markdown("#### Why did the model make that call?")
    if "last_record" not in st.session_state:
        st.info("Run a prediction in the **Live Prediction** tab first, then come back here "
                "to see the SHAP explanation for that record.")
    else:
        st.caption("SHAP feature attributions for the most recent prediction "
                    "(positive = pushes toward 'attack', negative = pushes toward 'normal').")
        if st.button("🧠  Generate SHAP explanation"):
            with st.spinner("Computing SHAP values..."):
                explanation = predictor.explain_one(st.session_state["last_record"])
            if not explanation.get("supported"):
                st.warning(explanation.get("reason", "Explanation not available for this model."))
            else:
                feats = explanation["top_features"]
                exp_df = pd.DataFrame(feats)
                exp_df["direction"] = exp_df["shap_value"].apply(lambda v: "→ attack" if v > 0 else "→ normal")
                fig = go.Figure(go.Bar(
                    x=exp_df["shap_value"], y=exp_df["feature"], orientation="h",
                    marker_color=["#ff4d6d" if v > 0 else "#00e5ff" for v in exp_df["shap_value"]],
                ))
                fig.update_layout(title="Top SHAP feature contributions", xaxis_title="SHAP value",
                                   yaxis=dict(autorange="reversed"), height=420,
                                   paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                                   font_color="#e8eaf6")
                st.plotly_chart(fig, use_container_width=True)
                st.dataframe(exp_df, use_container_width=True)

# ═══════════════════════════════════════════════════════════════════════
# TAB 4 — Model performance dashboard
# ═══════════════════════════════════════════════════════════════════════
with tab_performance:
    st.markdown("#### Model comparison & generalization analysis")
    st.caption(f"Trained on `{metrics['trained_on']}` · {metrics['n_features']} features · "
               f"champion: **{champion}**")

    rows = []
    for name, r in metrics["binary_models"].items():
        rows.append({
            "Model": name, "Val F1": r["validation"]["f1"], "Val MCC": r["validation"]["mcc"],
            "KDDTest+ F1": r["test_std"]["f1"], "KDDTest-21 F1": r["test_21"]["f1"],
            "Generalization gap": round(r["validation"]["f1"] - r["test_21"]["f1"], 4),
            "Train time (s)": r["train_time_sec"],
        })
    perf_df = pd.DataFrame(rows).sort_values("KDDTest-21 F1", ascending=False)
    st.dataframe(perf_df, use_container_width=True, hide_index=True)

    st.markdown("##### Validation accuracy vs. generalization to unseen attacks")
    st.caption(
        "KDDTest-21 deliberately contains attack subtypes never seen in training. A model "
        "that only looks good on the validation split — but collapses here — has memorized "
        "known signatures rather than learned the underlying pattern of an intrusion. "
        "**The champion model is selected on KDDTest-21, not validation F1.**"
    )
    fig = go.Figure()
    fig.add_trace(go.Bar(name="Validation F1", x=perf_df["Model"], y=perf_df["Val F1"], marker_color="#00e5ff"))
    fig.add_trace(go.Bar(name="KDDTest-21 F1 (unseen attacks)", x=perf_df["Model"], y=perf_df["KDDTest-21 F1"], marker_color="#ff4d6d"))
    fig.update_layout(barmode="group", height=420, paper_bgcolor="rgba(0,0,0,0)",
                       plot_bgcolor="rgba(0,0,0,0)", font_color="#e8eaf6")
    st.plotly_chart(fig, use_container_width=True)

    st.markdown("##### Multiclass attack-family classifier")
    report = metrics["multiclass_model"]["classification_report"]
    mc_rows = [{"family": k, **v} for k, v in report.items() if k not in ("accuracy",)]
    st.dataframe(pd.DataFrame(mc_rows), use_container_width=True, hide_index=True)

    st.markdown("##### Unsupervised anomaly detector (Isolation Forest)")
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

st.markdown("""
<div class="footer-note">
    NiScore — built on NSL-KDD · scikit-learn · XGBoost · LightGBM · SHAP ·
    <a href="https://github.com" target="_blank">View source on GitHub</a>
</div>
""", unsafe_allow_html=True)
