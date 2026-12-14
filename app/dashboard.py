"""Streamlit monitoring dashboard for the UPI fraud detection system.

    streamlit run app/dashboard.py
Set FRAUD_API_URL=http://localhost:8001 to score through the FastAPI service;
otherwise the models are loaded in-process (used for Streamlit Cloud deployment).
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from fraud.config import METRICS_PATH, MODELS_PATH, RAW_PATH, TEST_PRED_PATH  # noqa: E402
from fraud.data_generator import CHANNELS, CITIES, TXN_TYPES  # noqa: E402
from fraud.explain import CONTEXT_FEATURES, Explainer  # noqa: E402
from fraud.features import FEATURES  # noqa: E402

st.set_page_config(page_title="UPI Fraud Detection", page_icon="🛡️", layout="wide")
API_URL = os.getenv("FRAUD_API_URL", "").rstrip("/")
DECISION_COLORS = {"APPROVE": "#2e7d32", "REVIEW": "#f9a825", "BLOCK": "#c62828"}

if not MODELS_PATH.exists():
    st.error("No trained model found. Run `python -m fraud.train` first.")
    st.stop()


# ------------------------------------------------------------------ loaders
@st.cache_data
def load_metrics() -> dict:
    return json.loads(METRICS_PATH.read_text())


@st.cache_data
def load_raw() -> pd.DataFrame:
    return pd.read_parquet(RAW_PATH)


@st.cache_data
def load_test() -> pd.DataFrame:
    return pd.read_parquet(TEST_PRED_PATH)


@st.cache_resource
def get_explainer() -> Explainer:
    return Explainer(joblib.load(MODELS_PATH)["xgb"], FEATURES)


@st.cache_resource
def get_local_scorer():
    from fraud.scoring import FraudScorer
    return FraudScorer()


class Backend:
    """Talks to the FastAPI service if FRAUD_API_URL is set, else scores in-process."""

    def __init__(self, url: str):
        self.url = url

    @property
    def mode(self) -> str:
        return f"FastAPI @ {self.url}" if self.url else "in-process models"

    def _post(self, path, **kw):
        import httpx
        r = httpx.post(self.url + path, timeout=60, **kw)
        r.raise_for_status()
        return r.json()

    def score(self, txn: dict, update_state=True) -> dict:
        if self.url:
            body = {**txn, "timestamp": pd.Timestamp(txn["timestamp"]).isoformat()}
            return self._post("/score", json=body, params={"update_state": update_state})
        return get_local_scorer().score(txn, update_state=update_state)

    def simulate(self, n: int, fraud_prob: float) -> list[dict]:
        if self.url:
            return self._post("/simulate", params={"n": n, "fraud_prob": fraud_prob})
        return get_local_scorer().simulate(n, fraud_prob)


backend = Backend(API_URL)
M = load_metrics()


def shap_bar(contribs: list[dict], top: int = 12, title: str = "") -> go.Figure:
    c = pd.DataFrame(contribs[:top])[::-1]
    fig = go.Figure(go.Bar(
        x=c["shap"], y=[f"{f} = {v:.3g}" for f, v in zip(c["feature"], c["value"])], orientation="h",
        marker_color=np.where(c["shap"] > 0, "#c62828", "#1565c0")))
    fig.update_layout(title=title or "SHAP contributions (red → fraud, blue → legit)",
                      height=40 + 28 * len(c), margin=dict(l=10, r=10, t=40, b=10), xaxis_title="log-odds contribution")
    return fig


# ------------------------------------------------------------------- header
st.title("🛡️ UPI & Digital Transaction Fraud Detection")
st.caption(f"Model version `{M['version']}` · ensemble = XGBoost + LightGBM + Isolation Forest · "
           f"explanations via {M['explainer_backend']} · scoring backend: **{backend.mode}**")

tabs = st.tabs(["📊 Overview", "🧠 Model Performance", "📡 Live Monitoring", "🔍 Investigate",
                "🧪 Score a Transaction", "🌐 Explainability"])

# ================================================================= OVERVIEW
with tabs[0]:
    raw = load_raw()
    d = M["dataset"]
    c = st.columns(5)
    c[0].metric("Transactions", f"{d['transactions']:,}")
    c[1].metric("Users", f"{d['users']:,}")
    c[2].metric("Fraud transactions", f"{d['fraud_txns']:,}")
    c[3].metric("Fraud rate", f"{d['fraud_rate']:.3%}")
    c[4].metric("Imbalance", f"1 : {M['imbalance_ratio']:.0f}")

    l, r = st.columns(2)
    ft = pd.Series(d["fraud_by_type"]).rename_axis("fraud_type").reset_index(name="txns")
    l.plotly_chart(px.bar(ft, x="fraud_type", y="txns", title="Fraud transactions by pattern", color="fraud_type"),
                   use_container_width=True)
    raw = raw.assign(hour=raw.timestamp.dt.hour)
    hr = raw.groupby("hour").is_fraud.mean().reset_index()
    r.plotly_chart(px.line(hr, x="hour", y="is_fraud", markers=True, title="Fraud rate by hour of day")
                   .update_yaxes(tickformat=".2%"), use_container_width=True)

    l, r = st.columns(2)
    ch = raw.groupby("channel").is_fraud.mean().reset_index()
    l.plotly_chart(px.bar(ch, x="channel", y="is_fraud", title="Fraud rate by UPI channel")
                   .update_yaxes(tickformat=".2%"), use_container_width=True)
    samp = pd.concat([raw[raw.is_fraud == 1], raw[raw.is_fraud == 0].sample(20000, random_state=0)])
    samp["label"] = np.where(samp.is_fraud == 1, "fraud", "legit")
    r.plotly_chart(px.box(samp, x="label", y="amount", log_y=True, color="label",
                          title="Amount distribution (log scale)"), use_container_width=True)

    daily = raw.set_index("timestamp").resample("D").agg(txns=("amount", "size"), fraud=("is_fraud", "sum")).reset_index()
    fig = px.bar(daily, x="timestamp", y="txns", title="Daily volume (bars) and fraud count (line)")
    fig.add_scatter(x=daily.timestamp, y=daily.fraud, yaxis="y2", name="fraud", line_color="#c62828")
    fig.update_layout(yaxis2=dict(overlaying="y", side="right", title="fraud"))
    for name, s in M["splits"].items():
        fig.add_vrect(x0=s["start"], x1=s["end"], opacity=0.07, annotation_text=name, line_width=0,
                      fillcolor={"train": "blue", "validation": "orange", "test": "green"}[name])
    st.plotly_chart(fig, use_container_width=True)
    st.info("Shaded regions show the **temporal split**: the model is trained on the past and evaluated on the future, "
            f"after dropping a {d['burn_in_days']}-day burn-in where user histories are still empty.")

# ======================================================== MODEL PERFORMANCE
with tabs[1]:
    mm = pd.DataFrame(M["models"]).T[["pr_auc", "roc_auc", "recall_at_p80", "precision", "recall", "f2",
                                      "false_positive_rate", "alerts_per_1k"]]
    st.subheader("Test-window metrics (thresholds tuned on validation only)")
    st.dataframe(mm.style.format("{:.4f}").highlight_max(axis=0, subset=["pr_auc", "roc_auc", "recall", "f2"]),
                 use_container_width=True)
    st.caption("PR-AUC is the headline metric: with ~0.3% fraud, ROC-AUC looks great for almost any model, "
               "while PR-AUC reflects how many alerts are actually fraud.")

    l, r = st.columns(2)
    pr = go.Figure()
    roc = go.Figure()
    for name, cv in M["curves"].items():
        pr.add_scatter(x=cv["recall"], y=cv["precision"], name=f"{name} (AP={M['models'][name]['pr_auc']:.3f})")
        roc.add_scatter(x=cv["fpr"], y=cv["tpr"], name=f"{name} (AUC={M['models'][name]['roc_auc']:.3f})")
    pr.update_layout(title="Precision-Recall curve", xaxis_title="Recall", yaxis_title="Precision", height=420)
    roc.update_layout(title="ROC curve", xaxis_title="False positive rate", yaxis_title="True positive rate",
                      height=420, xaxis_type="log")
    l.plotly_chart(pr, use_container_width=True)
    r.plotly_chart(roc, use_container_width=True)

    l, r = st.columns(2)
    imb = pd.DataFrame(M["imbalance_experiment"]).T
    l.subheader("Class-imbalance strategies (XGBoost)")
    l.dataframe(imb[["val_pr_auc", "pr_auc", "precision", "recall", "f2"]].style.format("{:.4f}"),
                use_container_width=True)
    l.caption("Final system uses class weighting for XGBoost and SMOTE (applied to the training window only) for LightGBM.")
    rt = pd.DataFrame(M["recall_by_fraud_type"]).reset_index(names="fraud_type").melt(
        id_vars="fraud_type", var_name="model", value_name="recall")
    r.plotly_chart(px.bar(rt, x="fraud_type", y="recall", color="model", barmode="group",
                          title="Recall by fraud pattern (test)"), use_container_width=True)

    st.subheader("Novel-pattern experiment")
    nv = M["novelty_experiment"]
    st.write(f"All **`{nv['held_out_type']}`** frauds were removed from training/validation; the test window still "
             f"contains {nv['n_test_cases']} of them. Does each system catch a pattern it has never seen?")
    nvt = pd.DataFrame({k: v for k, v in nv.items() if isinstance(v, dict)}).T
    st.dataframe(nvt[["recall_on_unseen_type", "overall_precision", "alerts_per_1k"]].style.format("{:.3f}"), use_container_width=True)
    st.caption("The supervised models cannot recognise a pattern they never saw. The Isolation Forest tripwire (trained only on legit behaviour) sends the most anomalous transactions to REVIEW, recovering part of the unseen fraud at the cost of extra alerts.")

    st.subheader("Threshold explorer (ensemble risk score)")
    te = load_test()
    thr = st.slider("Review threshold", 0.0, 1.0, float(M["thresholds"]["review"]), 0.005)
    y, s = te.is_fraud.values, te.score_ensemble.values
    pred = s >= thr
    tp, fp = int((pred & (y == 1)).sum()), int((pred & (y == 0)).sum())
    fn, tn = int((~pred & (y == 1)).sum()), int((~pred & (y == 0)).sum())
    c = st.columns(5)
    c[0].metric("Precision", f"{tp / max(tp + fp, 1):.3f}")
    c[1].metric("Recall", f"{tp / max(tp + fn, 1):.3f}")
    c[2].metric("Alerts / 1k txns", f"{1000 * (tp + fp) / len(y):.2f}")
    c[3].metric("False positives", f"{fp:,}")
    c[4].metric("Fraud ₹ caught", f"{te.amount[pred & (y == 1)].sum() / max(te.amount[y == 1].sum(), 1):.1%}")
    cm = pd.DataFrame([[tn, fp], [fn, tp]], index=["actual legit", "actual fraud"], columns=["pred legit", "pred fraud"])
    l, r = st.columns([1, 2])
    l.plotly_chart(px.imshow(cm, text_auto=True, color_continuous_scale="Blues", title="Confusion matrix"),
                   use_container_width=True)
    b = M["business_impact"]
    r.markdown(f"""
**Operating policy (chosen on validation):**
- `risk ≥ {M['thresholds']['block']:.3f}` → **BLOCK** (targets ≥90% precision, so genuine customers are rarely blocked)
- `risk ≥ {M['thresholds']['review']:.3f}` → **REVIEW** (F2-optimal: recall weighted 2× precision)
- `anomaly ≥ {M['thresholds']['anomaly']:.3f}` → **REVIEW** (Isolation-Forest tripwire, top 0.2% most unusual behaviour)
- otherwise → **APPROVE**

**Test-window impact:** {b['pct_fraud_amount_flagged']:.1%} of fraudulent rupees flagged
(₹{b['fraud_amount_flagged']:,.0f} of ₹{b['fraud_amount_total']:,.0f}); decisions: {b['decisions']};
legit transactions auto-blocked: {b['legit_customers_blocked']}, sent to review: {b['legit_sent_to_review']}.
""")

# ========================================================== LIVE MONITORING
with tabs[2]:
    st.subheader("Live transaction stream")
    st.caption("New synthetic transactions for the same users are generated after the training period and scored "
               "one by one through the real-time pipeline (feature store → ensemble → SHAP).")
    if "live" not in st.session_state:
        st.session_state.live = []
    c = st.columns([1, 1, 1, 1])
    n = c[0].number_input("Transactions per batch", 10, 500, 100, 10)
    fp_ = c[1].slider("Injected fraud probability (demo)", 0.0, 0.3, 0.05, 0.01)
    batches = c[2].number_input("Batches", 1, 20, 3)
    go_btn = c[3].button("▶ Stream", type="primary", use_container_width=True)
    if c[3].button("Reset", use_container_width=True):
        st.session_state.live = []
    placeholder = st.empty()
    if go_btn:
        prog = st.progress(0.0)
        for i in range(int(batches)):
            st.session_state.live.extend(backend.simulate(int(n), float(fp_)))
            prog.progress((i + 1) / batches, text=f"batch {i + 1}/{batches}")
    live = pd.DataFrame(st.session_state.live)
    if live.empty:
        placeholder.info("Press ▶ Stream to start scoring transactions.")
    else:
        live["timestamp"] = pd.to_datetime(live.timestamp)
        k = st.columns(6)
        vc = live.decision.value_counts()
        k[0].metric("Scored", f"{len(live):,}")
        k[1].metric("Approved", f"{vc.get('APPROVE', 0):,}")
        k[2].metric("Review", f"{vc.get('REVIEW', 0):,}")
        k[3].metric("Blocked", f"{vc.get('BLOCK', 0):,}")
        k[4].metric("p50 latency", f"{live.latency_ms.median():.1f} ms")
        k[5].metric("p95 latency", f"{live.latency_ms.quantile(.95):.1f} ms")
        l, r = st.columns([2, 1])
        l.plotly_chart(px.scatter(live, x="timestamp", y="risk_score", color="decision", size="amount",
                                  color_discrete_map=DECISION_COLORS, hover_data=["user_id", "payee_id", "amount"],
                                  title="Risk score over time", log_y=False), use_container_width=True)
        r.plotly_chart(px.pie(live, names="decision", color="decision", color_discrete_map=DECISION_COLORS,
                              title="Decisions", hole=0.5), use_container_width=True)
        st.markdown("#### 🚨 Alerts (REVIEW / BLOCK)")
        al = live[live.decision != "APPROVE"].sort_values("timestamp", ascending=False)
        al = al.assign(reasons=al.reasons.apply(lambda x: " • ".join(x)))
        st.dataframe(al[["timestamp", "decision", "risk_score", "user_id", "payee_id", "amount", "reasons"]],
                     use_container_width=True, hide_index=True)
        if "is_fraud" in live and live.is_fraud.notna().any():
            y = live.is_fraud.fillna(0).astype(int)
            flagged = live.decision != "APPROVE"
            st.caption(f"Ground truth (available only because this is a simulation): "
                       f"{int((flagged & (y == 1)).sum())}/{int(y.sum())} injected frauds flagged, "
                       f"{int((flagged & (y == 0)).sum())} false alerts.")

# =============================================================== INVESTIGATE
with tabs[3]:
    st.subheader("Analyst investigation view")
    te = load_test()
    flagged = te[te.decision != "APPROVE"].sort_values("score_ensemble", ascending=False)
    st.caption(f"{len(flagged):,} transactions flagged in the test window "
               f"({int(flagged.is_fraud.sum())} true fraud). Pick one to see *why* it was flagged.")
    labels = [f"{r.txn_id} · {r.decision} · risk {r.score_ensemble:.3f} · ₹{r.amount:,.0f} · {r.user_id}→{r.payee_id}"
              for r in flagged.itertuples()]
    if labels:
        pick = st.selectbox("Flagged transaction", range(len(labels)), format_func=lambda i: labels[i])
        row = flagged.iloc[[pick]]
        rr = row.iloc[0]
        l, r = st.columns([1, 2])
        with l:
            st.markdown(f"### {rr.decision}")
            st.metric("Ensemble risk", f"{rr.score_ensemble:.3f}")
            st.write({"XGBoost": round(rr.score_xgboost, 3), "LightGBM": round(rr.score_lightgbm, 3),
                      "Isolation Forest": round(rr.score_isolation_forest, 3)})
            st.write({k: str(rr[k]) for k in ["timestamp", "user_id", "payee_id", "amount", "txn_type", "channel",
                                              "device_id", "city"]})
            st.caption(f"Ground truth: {'FRAUD (' + rr.fraud_type + ')' if rr.is_fraud else 'legit (false positive)'}")
        exp = get_explainer().explain_row(row[FEATURES])
        with r:
            st.markdown("**Top reasons**")
            for c_ in [c for c in exp["contributions"] if c["shap"] > 0 and c["feature"] not in CONTEXT_FEATURES][:5]:
                st.markdown(f"- {c_['reason']}  `(+{c_['shap']:.2f})`")
            st.plotly_chart(shap_bar(exp["contributions"]), use_container_width=True)
        hist = load_raw()
        hist = hist[(hist.user_id == rr.user_id) & (hist.timestamp <= rr.timestamp)].tail(15)
        st.markdown("**User's recent history (up to this transaction)**")
        st.dataframe(hist[["timestamp", "payee_id", "amount", "txn_type", "channel", "device_id", "city", "is_fraud"]],
                     use_container_width=True, hide_index=True)

# ========================================================== SCORE A TXN
with tabs[4]:
    st.subheader("What-if scoring")
    st.caption("Score a hand-crafted transaction for an existing user without changing their history "
               "(`update_state=false`). Try a new device + collect request + large amount at 3 AM.")
    raw = load_raw()
    users = sorted(raw.user_id.unique())
    with st.form("score"):
        c = st.columns(3)
        uid = c[0].selectbox("User", users, index=42)
        uh = raw[raw.user_id == uid]
        c[0].caption(f"usual amount ≈ ₹{uh.amount.median():,.0f}, {len(uh)} past txns, home city {uh.city.mode().iat[0]}")
        payee_mode = c[1].radio("Payee", ["Frequent payee", "Brand-new payee", "Known mule account"])
        amount = c[2].number_input("Amount (₹)", 1.0, 100000.0, 25000.0, 100.0)
        c = st.columns(4)
        txn_type = c[0].selectbox("Type", TXN_TYPES)
        channel = c[1].selectbox("Channel", CHANNELS, index=2)
        dev_mode = c[2].radio("Device", ["Usual device", "New device"])
        city = c[3].selectbox("City", CITIES, index=CITIES.index(uh.city.mode().iat[0]))
        c = st.columns(2)
        date = c[0].date_input("Date", (raw.timestamp.max() + pd.Timedelta(days=1)).date())
        time_ = c[1].time_input("Time", pd.Timestamp("03:10").time())
        submitted = st.form_submit_button("Score transaction", type="primary")
    if submitted:
        payee = {"Frequent payee": uh.payee_id.mode().iat[0], "Brand-new payee": "U77777",
                 "Known mule account": raw[raw.fraud_type.isin(["account_takeover", "collect_scam"])].payee_id.mode().iat[0]}[payee_mode]
        device = uh.device_id.mode().iat[0] if dev_mode == "Usual device" else "D_NEW_999"
        txn = dict(user_id=uid, payee_id=payee, amount=amount, txn_type=txn_type, channel=channel,
                   device_id=device, city=city, timestamp=pd.Timestamp.combine(date, time_))
        res = backend.score(txn, update_state=False)
        l, r = st.columns([1, 2])
        color = DECISION_COLORS[res["decision"]]
        l.markdown(f"<h2 style='color:{color}'>{res['decision']}</h2>", unsafe_allow_html=True)
        l.metric("Risk score", f"{res['risk_score']:.3f}")
        l.write(res["model_scores"])
        l.caption(f"latency {res['latency_ms']} ms · payee `{payee}` · device `{device}`")
        with r:
            if res["reasons"]:
                st.markdown("**Why:**")
                for x in res["reasons"]:
                    st.markdown(f"- {x}")
            else:
                st.success("Looks like this user's normal behaviour.")
            if res.get("shap_top"):
                st.plotly_chart(shap_bar(res["shap_top"], title="Top fraud-pushing features"), use_container_width=True)

# ============================================================ EXPLAINABILITY
with tabs[5]:
    l, r = st.columns(2)
    g = pd.Series(M["shap_global"]).head(20)[::-1]
    l.plotly_chart(px.bar(x=g.values, y=g.index, orientation="h", title="Global importance: mean |SHAP| (test sample)",
                          labels={"x": "mean |SHAP|", "y": ""}, height=600), use_container_width=True)
    g = pd.Series(M["shap_fraud_only"]).head(20)[::-1]
    r.plotly_chart(px.bar(x=g.values, y=g.index, orientation="h", title="What drives scores on actual fraud cases",
                          labels={"x": "mean |SHAP|", "y": ""}, height=600, color_discrete_sequence=["#c62828"]),
                   use_container_width=True)
    st.caption("SHAP (TreeSHAP) gives each feature's contribution to an individual prediction; averaging the absolute "
               "values gives a global ranking that, unlike split-gain importance, is consistent and additive.")
