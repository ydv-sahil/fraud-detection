"""FastAPI real-time fraud scoring service.

Run:  uvicorn api.main:app --port 8001
Docs: http://localhost:8001/docs
"""
from __future__ import annotations

import json
from contextlib import asynccontextmanager
from datetime import datetime
from typing import Literal

from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel, Field

from fraud.config import METRICS_PATH, MODELS_PATH
from fraud.scoring import FraudScorer

STATE: dict = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    if not MODELS_PATH.exists():
        raise RuntimeError("No trained model found. Run `python -m fraud.train` first.")
    STATE["scorer"] = FraudScorer()
    yield
    STATE.clear()


app = FastAPI(title="UPI Fraud Detection API", version="1.0",
              description="Real-time scoring of UPI / digital payment transactions with SHAP reasons.",
              lifespan=lifespan)


class Transaction(BaseModel):
    txn_id: str | None = None
    user_id: str = Field(..., examples=["U00042"])
    payee_id: str = Field(..., examples=["U90007"])
    amount: float = Field(..., gt=0, le=100_000, examples=[24999.0])
    txn_type: Literal["P2P", "P2M", "BILL_PAY"] = "P2P"
    channel: Literal["UPI_APP", "QR_SCAN", "COLLECT_REQUEST", "UPI_INTENT"] = "UPI_APP"
    device_id: str = Field(..., examples=["D999999"])
    city: str = Field(..., examples=["Mumbai"])
    timestamp: datetime | None = None


class ScoreResponse(BaseModel):
    txn_id: str | None
    user_id: str
    payee_id: str
    amount: float
    timestamp: str
    risk_score: float
    decision: Literal["APPROVE", "REVIEW", "BLOCK"]
    model_scores: dict[str, float]
    reasons: list[str]
    shap_top: list[dict]
    latency_ms: float


def scorer() -> FraudScorer:
    return STATE["scorer"]


@app.get("/health")
def health():
    s = scorer()
    return {"status": "ok", "model_version": s.version, "explainer": s.explainer.backend,
            "users_in_feature_store": len(s.store.users)}


@app.get("/model/info")
def model_info():
    s = scorer()
    m = json.loads(METRICS_PATH.read_text())
    return {"version": s.version, "weights": s.weights, "thresholds": s.thresholds,
            "test_metrics": {k: {x: round(v[x], 4) for x in ("pr_auc", "roc_auc", "precision", "recall")}
                             for k, v in m["models"].items()}}


@app.post("/score", response_model=ScoreResponse)
def score(txn: Transaction, update_state: bool = True):
    """Score one transaction. `update_state=false` = what-if scoring without changing history."""
    return scorer().score(txn.model_dump(), update_state=update_state)


@app.post("/score/batch", response_model=list[ScoreResponse])
def score_batch(txns: list[Transaction]):
    if len(txns) > 1000:
        raise HTTPException(413, "max 1000 transactions per batch")
    return [scorer().score(t.model_dump()) for t in sorted(txns, key=lambda t: t.timestamp or datetime.now())]


@app.post("/explain")
def explain(txn: Transaction):
    """Full SHAP attribution (all features) for a transaction, without updating state."""
    d = txn.model_dump()
    d["timestamp"] = d["timestamp"] or datetime.now()
    return scorer().explain(d)


@app.post("/simulate")
def simulate(n: int = Query(50, ge=1, le=500), fraud_prob: float = Query(0.05, ge=0, le=0.5)):
    """Generate n new synthetic transactions for known users and score them (demo stream)."""
    return scorer().simulate(n, fraud_prob)


@app.get("/alerts")
def alerts(limit: int = Query(50, ge=1, le=1000)):
    flagged = [x for x in scorer().recent if x["decision"] != "APPROVE"]
    return flagged[-limit:][::-1]


@app.get("/stats")
def stats():
    return scorer().stats()
