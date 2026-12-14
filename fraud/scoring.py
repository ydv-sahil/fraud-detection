"""Real-time scoring: feature store -> ensemble -> decision -> SHAP reasons."""
from __future__ import annotations

import pickle
import threading
import time
from collections import deque

import joblib
import numpy as np
import pandas as pd

from .config import ART_DIR, GENERATOR_PATH, MODELS_PATH, STORE_PATH
from .explain import Explainer
from .features import FEATURES, FeatureStore

# Features fed to the Isolation Forest (behavioural deviations; heavy tails log-scaled)
ISO_FEATURES = [
    "log_amount", "amount_to_user_median", "amount_zscore", "hour_deviation", "is_new_payee",
    "is_new_device", "is_new_city", "user_txn_count_1h", "new_payees_24h",
    "payee_distinct_senders_24h", "payee_age_days", "secs_since_last_txn",
    "channel_COLLECT_REQUEST", "is_night",
]
_LOG_COLS = {"amount_to_user_median", "payee_age_days", "secs_since_last_txn",
             "payee_distinct_senders_24h", "user_txn_count_1h", "new_payees_24h"}


def iso_matrix(X: pd.DataFrame) -> np.ndarray:
    M = X[ISO_FEATURES].astype(float).copy()
    for c in _LOG_COLS:
        M[c] = np.log1p(M[c].clip(lower=0))
    return M.to_numpy()


def iso_score(iso_model, X: pd.DataFrame, lo: float, hi: float) -> np.ndarray:
    """Isolation-Forest anomaly score scaled to [0, 1] (1 = most anomalous)."""
    raw = -iso_model.score_samples(iso_matrix(X))
    return np.clip((raw - lo) / (hi - lo + 1e-9), 0.0, 1.0)


def blend(p_xgb, p_lgb, p_iso, w: dict) -> np.ndarray:
    return w["xgb"] * np.asarray(p_xgb) + w["lgbm"] * np.asarray(p_lgb) + w["iso"] * np.asarray(p_iso)


def decide(risk: float, anomaly: float, thr: dict) -> str:
    """BLOCK on very high supervised risk; REVIEW on high risk OR a strong anomaly (tripwire)."""
    if risk >= thr["block"]:
        return "BLOCK"
    if risk >= thr["review"] or anomaly >= thr.get("anomaly", 2.0):
        return "REVIEW"
    return "APPROVE"


class FraudScorer:
    """Loads trained artefacts and scores single transactions in real time."""

    def __init__(self, art_dir=ART_DIR):
        self.art_dir = art_dir
        bundle = joblib.load(art_dir / MODELS_PATH.name)
        self.xgb = bundle["xgb"]
        self.lgbm = bundle["lgbm"]
        self.iso = bundle["iso"]
        self.iso_lo, self.iso_hi = bundle["iso_norm"]
        self.weights = bundle["weights"]
        self.thresholds = bundle["thresholds"]
        self.version = bundle.get("version", "dev")
        with open(art_dir / STORE_PATH.name, "rb") as f:
            self.store: FeatureStore = pickle.load(f)
        self.explainer = Explainer(self.xgb, FEATURES)
        self._lock = threading.Lock()
        self._generator = None
        self.recent: deque = deque(maxlen=5000)   # in-memory monitoring log

    # ------------------------------------------------------------ scoring
    def predict_frame(self, X: pd.DataFrame) -> dict:
        p_xgb = self.xgb.predict_proba(X[FEATURES])[:, 1]
        p_lgb = self.lgbm.predict_proba(X[FEATURES])[:, 1]
        p_iso = iso_score(self.iso, X, self.iso_lo, self.iso_hi)
        return {"p_xgb": p_xgb, "p_lgbm": p_lgb, "p_iso": p_iso,
                "risk": blend(p_xgb, p_lgb, p_iso, self.weights)}

    def score(self, txn: dict, update_state: bool = True, explain: bool = True) -> dict:
        t0 = time.perf_counter()
        txn = dict(txn)
        txn["timestamp"] = pd.Timestamp(txn.get("timestamp") or pd.Timestamp.now())
        with self._lock:
            feats = self.store.compute(txn)
            if update_state:
                self.store.update(txn)
        X = pd.DataFrame([feats])[FEATURES]
        p = self.predict_frame(X)
        risk = float(p["risk"][0])
        anomaly = float(p["p_iso"][0])
        decision = decide(risk, anomaly, self.thresholds)
        reasons = self.explainer.top_reasons(X) if explain and decision != "APPROVE" else []
        reason_text = [r["reason"] for r in reasons]
        if decision != "APPROVE" and anomaly >= self.thresholds.get("anomaly", 2.0):
            reason_text.insert(0, f"Anomaly tripwire: behaviour is highly unusual (anomaly score {anomaly:.2f})")
        out = {
            "txn_id": txn.get("txn_id"),
            "user_id": txn["user_id"], "payee_id": txn["payee_id"], "amount": float(txn["amount"]),
            "timestamp": txn["timestamp"].isoformat(),
            "risk_score": round(risk, 4), "decision": decision,
            "model_scores": {"xgboost": round(float(p["p_xgb"][0]), 4),
                             "lightgbm": round(float(p["p_lgbm"][0]), 4),
                             "isolation_forest": round(float(p["p_iso"][0]), 4)},
            "reasons": reason_text,
            "shap_top": [{k: r[k] for k in ("feature", "value", "shap")} for r in reasons],
            "latency_ms": round((time.perf_counter() - t0) * 1000, 2),
        }
        log = {**{k: txn.get(k) for k in ("txn_type", "channel", "device_id", "city", "is_fraud", "fraud_type")}, **out}
        self.recent.append(log)
        return out

    def explain(self, txn: dict) -> dict:
        """Full SHAP attribution without mutating state (for investigation views)."""
        txn = dict(txn)
        txn["timestamp"] = pd.Timestamp(txn["timestamp"])
        X = pd.DataFrame([self.store.compute(txn)])[FEATURES]
        return self.explainer.explain_row(X)

    # ------------------------------------------------------- live demo
    def simulate(self, n: int = 50, fraud_prob: float = 0.05) -> list[dict]:
        """Generate NEW transactions for known users and score them (dashboard demo)."""
        if self._generator is None:
            with open(self.art_dir / GENERATOR_PATH.name, "rb") as f:
                self._generator = pickle.load(f)
        txns = self._generator.stream(n, fraud_prob=fraud_prob)
        # ground-truth labels are attached only because this is a simulation (used for demo KPIs)
        return [{**self.score(t), "is_fraud": t["is_fraud"], "fraud_type": t["fraud_type"]} for t in txns]

    def stats(self) -> dict:
        logs = list(self.recent)
        if not logs:
            return {"scored": 0}
        dec = pd.Series([x["decision"] for x in logs]).value_counts().to_dict()
        lat = np.array([x["latency_ms"] for x in logs])
        return {"scored": len(logs), "decisions": dec,
                "latency_ms_p50": float(np.percentile(lat, 50)),
                "latency_ms_p95": float(np.percentile(lat, 95))}
