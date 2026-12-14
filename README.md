# UPI & Digital Transaction Fraud Detection System

A machine-learning system that flags suspicious UPI / digital payment transactions **in real time**,
explains every alert with **SHAP**, and serves scores through **FastAPI** with a **Streamlit**
monitoring dashboard. Built with **XGBoost, LightGBM, Isolation Forest, SMOTE and SHAP**.

## Pipeline

```
 Synthetic UPI transactions (2,000 users × 100 days, ~287k txns, ~0.37% fraud, 4 fraud patterns)
        ▼
 FeatureStore (online, time-ordered; SAME code for training and live scoring → no train/serve skew)
   velocity: txns in 1h / 24h / 7d, Rs sent in 24h, seconds since last txn
   deviation: amount ÷ user's median, amount z-score, distance from user's usual hour
   novelty: new payee / device / city, new payees in 24h
   payee risk: payee age, payee's distinct senders in 24h (mule signal)
        ▼
 Temporal split: train (past) → validation → test (future), after a 14-day burn-in
        ▼
 XGBoost (class weighting) + LightGBM (SMOTE) + Isolation Forest (trained on legit only)
        ▼
 Weighted ensemble (weights tuned on validation PR-AUC) → risk score
        ▼
 Decision policy: BLOCK (≥90% precision) · REVIEW (F2-optimal) · APPROVE
        ▼
 SHAP (TreeSHAP) reasons per flagged transaction → FastAPI /score → Streamlit dashboard
```

| File | Purpose |
|---|---|
| `fraud/data_generator.py` | Synthetic users, legit behaviour, 4 fraud patterns, live stream generator |
| `fraud/features.py` | Online feature store (leakage-free behavioural features) + reason templates |
| `fraud/train.py` | Split, imbalance experiment, models, ensemble, thresholds, evaluation, SHAP |
| `fraud/explain.py` | SHAP explanations |
| `fraud/scoring.py` | Real-time scorer: features → models → decision → reasons |
| `api/main.py` | FastAPI: `/score`, `/score/batch`, `/explain`, `/simulate`, `/alerts`, `/stats`, `/model/info` |
| `app/dashboard.py` | Streamlit dashboard (6 tabs) |

## Run locally (Windows)

```powershell
python -m venv $env:USERPROFILE\venvs\upi-fraud
& $env:USERPROFILE\venvs\upi-fraud\Scripts\python.exe -m pip install -r requirements.txt
& $env:USERPROFILE\venvs\upi-fraud\Scripts\python.exe -m fraud.train      # ~2-4 min
.\run_local.ps1      # API on :8001 (docs at /docs), dashboard on http://localhost:8502
& $env:USERPROFILE\venvs\upi-fraud\Scripts\python.exe -m pytest -q
```
(The venv lives in a short path because Windows cannot load LightGBM's DLL from very long folder paths.)

## Results (test window = the last ~13 days, 37,114 txns, 124 frauds, never seen in training)

| Model | PR-AUC | ROC-AUC | Precision | Recall |
|---|---|---|---|---|
| XGBoost (class weight) | 0.836 | 0.997 | 0.740 | 0.734 |
| LightGBM (SMOTE) | 0.828 | 0.998 | 0.580 | 0.815 |
| Isolation Forest (unsupervised) | 0.140 | 0.915 | 0.156 | 0.315 |
| **Ensemble (0.8 XGB + 0.2 LGBM)** | **0.843** | **0.998** | 0.700 | 0.734 |
| Final system (ensemble + anomaly tripwire) | 0.843 | 0.998 | 0.458 | 0.742 |

- **Imbalance (1:285):** XGBoost test PR-AUC — no handling 0.830, class weighting 0.836, SMOTE 0.852.
- **Unseen fraud pattern:** with `micro_probe` removed from training, supervised models catch **0%** of it;
  adding the Isolation-Forest tripwire catches **22%**, for +2.2 alerts per 1,000 transactions.
- **Business impact:** 79.8% of fraudulent rupees flagged (₹8.4 lakh of ₹10.5 lakh); 112 auto-blocks
  (22 of them legit), 89 sent to review; ~45 ms p50 scoring latency incl. SHAP.
- **Hardest pattern:** `fake_qr` (looks like an ordinary shop payment) — 0–40% recall; better signals would be merchant-side (QR registration age, complaint history).

## Deploy on Streamlit Community Cloud

The dashboard runs fully in-process when `FRAUD_API_URL` is not set (models and feature store are loaded
inside the app), so it deploys as-is: on share.streamlit.io choose this repository, branch `main`,
main file `app/dashboard.py`. The trained artefacts in `artifacts/` are committed, and `requirements.txt`
pins the exact library versions they were trained with.

Results are written to `artifacts/metrics.json` and shown in the dashboard.
All data is synthetic; no real customer data is used.
