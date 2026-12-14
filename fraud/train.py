"""End-to-end training pipeline.

    python -m fraud.train            # generate data (if missing), build features, train, evaluate
    python -m fraud.train --regen    # force regenerating the synthetic dataset

Steps
  1. Generate synthetic UPI transactions (or load cached parquet).
  2. Replay them through the FeatureStore -> leakage-free behavioural features.
  3. Drop burn-in days, then split by TIME (train -> validation -> test), never randomly:
     a random split leaks future behaviour into training and inflates metrics.
  4. Imbalance experiment on XGBoost: no handling vs class weighting vs SMOTE.
  5. Final models: XGBoost (class weighting), LightGBM (SMOTE), Isolation Forest (legit-only).
  6. Ensemble weights + decision thresholds tuned on the validation window only.
  7. Report PR-AUC / ROC-AUC / precision / recall / F2, recall per fraud type,
     a "novel fraud pattern" experiment, business impact, and global SHAP importance.
"""
from __future__ import annotations

import argparse
import json
import pickle
import time
from datetime import datetime

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
import xgboost as xgb
from imblearn.over_sampling import SMOTE
from sklearn.ensemble import IsolationForest
from sklearn.metrics import (average_precision_score, confusion_matrix,
                             precision_recall_curve, roc_auc_score, roc_curve)

from .config import (ART_DIR, BURN_IN_DAYS, DATA_DIR, FEAT_PATH, GENERATOR_PATH, METRICS_PATH,
                     MODELS_PATH, N_DAYS, N_USERS, RAW_PATH, SEED, STORE_PATH,
                     TARGET_BLOCK_PRECISION, TEST_PRED_PATH, TRAIN_FRAC, VAL_FRAC,
                     ANOMALY_REVIEW_RATE)
from .data_generator import FRAUD_TYPES, UPIGenerator
from .explain import Explainer
from .features import FEATURES, FeatureStore
from .scoring import blend, iso_matrix, iso_score

NOVEL_TYPE = "micro_probe"  # fraud type hidden from training in the novelty experiment


# ----------------------------------------------------------------- metrics
def fbeta_threshold(y, p, beta: float = 2.0) -> float:
    """Threshold that maximises F-beta (beta=2 -> recall weighted 2x precision)."""
    prec, rec, thr = precision_recall_curve(y, p)
    prec, rec = prec[:-1], rec[:-1]
    f = (1 + beta**2) * prec * rec / np.maximum(beta**2 * prec + rec, 1e-12)
    return float(thr[int(np.nanargmax(f))])


def precision_threshold(y, p, target: float) -> float:
    """Lowest threshold whose precision >= target (max recall at that precision)."""
    prec, rec, thr = precision_recall_curve(y, p)
    ok = np.where(prec[:-1] >= target)[0]
    if len(ok) == 0:
        return float(thr[int(np.argmax(prec[:-1]))])
    return float(thr[ok[0]])


def at_threshold(y, p, t: float) -> dict:
    pred = (np.asarray(p) >= t).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    prec = tp / max(tp + fp, 1)
    rec = tp / max(tp + fn, 1)
    return {"threshold": float(t), "precision": prec, "recall": rec,
            "f1": 2 * prec * rec / max(prec + rec, 1e-12),
            "f2": 5 * prec * rec / max(4 * prec + rec, 1e-12),
            "tp": int(tp), "fp": int(fp), "fn": int(fn), "tn": int(tn),
            "false_positive_rate": fp / max(fp + tn, 1),
            "alerts_per_1k": 1000 * (tp + fp) / len(pred)}


def recall_at_precision(y, p, target: float) -> float:
    prec, rec, _ = precision_recall_curve(y, p)
    ok = rec[prec >= target]
    return float(ok.max()) if len(ok) else 0.0


def summary(y, p, thr: float) -> dict:
    return {"pr_auc": float(average_precision_score(y, p)), "roc_auc": float(roc_auc_score(y, p)),
            "recall_at_p80": recall_at_precision(y, p, 0.80), **at_threshold(y, p, thr)}


def curve_points(y, p, n: int = 150) -> dict:
    prec, rec, _ = precision_recall_curve(y, p)
    idx = np.unique(np.linspace(0, len(prec) - 1, n).astype(int))
    fpr, tpr, _ = roc_curve(y, p)
    j = np.unique(np.linspace(0, len(fpr) - 1, n).astype(int))
    return {"precision": prec[idx].round(4).tolist(), "recall": rec[idx].round(4).tolist(),
            "fpr": fpr[j].round(4).tolist(), "tpr": tpr[j].round(4).tolist()}


# ------------------------------------------------------------------ models
def make_xgb(scale_pos_weight: float = 1.0) -> xgb.XGBClassifier:
    return xgb.XGBClassifier(
        n_estimators=600, max_depth=5, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8,
        min_child_weight=2, reg_lambda=1.0, tree_method="hist", eval_metric="aucpr",
        early_stopping_rounds=60, scale_pos_weight=scale_pos_weight, n_jobs=-1, random_state=SEED)


def fit_xgb(Xtr, ytr, Xva, yva, spw=1.0):
    m = make_xgb(spw)
    m.fit(Xtr, ytr, eval_set=[(Xva, yva)], verbose=False)
    return m


def fit_lgbm(Xtr, ytr, Xva, yva):
    m = lgb.LGBMClassifier(n_estimators=600, learning_rate=0.05, num_leaves=31, subsample=0.8,
                           subsample_freq=1, colsample_bytree=0.8, min_child_samples=30,
                           random_state=SEED, verbose=-1)
    m.fit(Xtr, ytr, eval_set=[(Xva, yva)], eval_metric="average_precision",
          callbacks=[lgb.early_stopping(60, verbose=False)])
    return m


def smote(X, y, ratio=0.10):
    Xs, ys = SMOTE(sampling_strategy=ratio, k_neighbors=5, random_state=SEED).fit_resample(X, y)
    return pd.DataFrame(Xs, columns=X.columns), ys


def fit_iso(X_legit: pd.DataFrame):
    sample = X_legit.sample(min(len(X_legit), 80_000), random_state=SEED)
    iso = IsolationForest(n_estimators=300, max_samples=512, contamination="auto",
                          random_state=SEED, n_jobs=-1).fit(iso_matrix(sample))
    raw = -iso.score_samples(iso_matrix(sample))
    return iso, (float(np.percentile(raw, 1)), float(np.percentile(raw, 99.9)))


def tune_weights(y, p_xgb, p_lgb, p_iso) -> dict:
    best, best_w = -1.0, None
    for wi in np.arange(0, 0.41, 0.05):
        for wx in np.arange(0, 1.0 - wi + 1e-9, 0.05):
            w = {"xgb": float(round(wx, 2)), "lgbm": float(round(1 - wi - wx, 2)), "iso": float(round(wi, 2))}
            s = average_precision_score(y, blend(p_xgb, p_lgb, p_iso, w))
            if s > best + 1e-6:
                best, best_w = s, w
    return best_w


# ---------------------------------------------------------------- pipeline
def log(msg):
    print(f"[{datetime.now():%H:%M:%S}] {msg}", flush=True)


def load_or_generate(regen: bool, n_users: int, n_days: int):
    DATA_DIR.mkdir(exist_ok=True)
    ART_DIR.mkdir(exist_ok=True)
    if RAW_PATH.exists() and GENERATOR_PATH.exists() and not regen:
        log("Loading cached transactions")
        return pd.read_parquet(RAW_PATH)
    log(f"Generating synthetic UPI data: {n_users} users x {n_days} days")
    gen = UPIGenerator(n_users=n_users)
    df = gen.generate(n_days=n_days)
    df.to_parquet(RAW_PATH, index=False)
    with open(GENERATOR_PATH, "wb") as f:
        pickle.dump(gen, f)
    if FEAT_PATH.exists():
        FEAT_PATH.unlink()
    return df


def main(regen=False, n_users=N_USERS, n_days=N_DAYS):
    t_start = time.time()
    df = load_or_generate(regen, n_users, n_days)
    log(f"{len(df):,} transactions | fraud rate {df.is_fraud.mean():.3%} | "
        f"{df.is_fraud.sum():,} fraud txns")

    log("Building behavioural features (online feature-store replay)")
    store = FeatureStore()
    feats = store.build(df)
    with open(STORE_PATH, "wb") as f:
        pickle.dump(store, f)
    data = pd.concat([df, feats.drop(columns=["amount"])], axis=1)
    data.to_parquet(FEAT_PATH, index=False)

    # ---- temporal split (after burn-in)
    t0 = data.timestamp.min() + pd.Timedelta(days=BURN_IN_DAYS)
    data = data[data.timestamp >= t0].reset_index(drop=True)
    q_tr, q_va = data.timestamp.quantile([TRAIN_FRAC, TRAIN_FRAC + VAL_FRAC])
    tr, va, te = data[data.timestamp < q_tr], data[(data.timestamp >= q_tr) & (data.timestamp < q_va)], data[data.timestamp >= q_va]
    Xtr, ytr, Xva, yva, Xte, yte = tr[FEATURES], tr.is_fraud.values, va[FEATURES], va.is_fraud.values, te[FEATURES], te.is_fraud.values
    spw = float((ytr == 0).sum() / max((ytr == 1).sum(), 1))
    split_info = {name: {"rows": int(len(d)), "fraud": int(d.is_fraud.sum()),
                         "fraud_rate": float(d.is_fraud.mean()),
                         "start": str(d.timestamp.min()), "end": str(d.timestamp.max())}
                  for name, d in [("train", tr), ("validation", va), ("test", te)]}
    log(f"Split: {json.dumps({k: (v['rows'], v['fraud']) for k, v in split_info.items()})} | imbalance 1:{spw:.0f}")

    # ---- 1) imbalance strategy experiment (XGBoost)
    log("Imbalance experiment: none vs class-weight vs SMOTE")
    Xsm, ysm = smote(Xtr, ytr)
    imb = {}
    variants = {"no_handling": (Xtr, ytr, 1.0), "class_weight": (Xtr, ytr, spw), "smote": (Xsm, ysm, 1.0)}
    imb_models = {}
    for name, (X_, y_, w_) in variants.items():
        m = fit_xgb(X_, y_, Xva, yva, w_)
        pv, pt = m.predict_proba(Xva)[:, 1], m.predict_proba(Xte)[:, 1]
        imb[name] = {"val_pr_auc": float(average_precision_score(yva, pv)),
                     **summary(yte, pt, fbeta_threshold(yva, pv))}
        imb_models[name] = m
        log(f"  {name:13s} test PR-AUC={imb[name]['pr_auc']:.3f} recall={imb[name]['recall']:.3f} precision={imb[name]['precision']:.3f}")

    # ---- 2) final models
    log("Training final models: XGBoost(class-weight), LightGBM(SMOTE), IsolationForest(legit-only)")
    m_xgb = imb_models["class_weight"]
    m_lgb = fit_lgbm(Xsm, ysm, Xva, yva)
    m_iso, iso_norm = fit_iso(Xtr[ytr == 0])

    P = {}
    for split, X_ in [("val", Xva), ("test", Xte)]:
        P[split] = {"xgboost": m_xgb.predict_proba(X_)[:, 1], "lightgbm": m_lgb.predict_proba(X_)[:, 1],
                    "isolation_forest": iso_score(m_iso, X_, *iso_norm)}
    weights = tune_weights(yva, P["val"]["xgboost"], P["val"]["lightgbm"], P["val"]["isolation_forest"])
    for split in P:
        P[split]["ensemble"] = blend(P[split]["xgboost"], P[split]["lightgbm"], P[split]["isolation_forest"], weights)
    log(f"Ensemble weights (tuned on validation PR-AUC): {weights}")

    review_t = fbeta_threshold(yva, P["val"]["ensemble"], beta=2.0)
    block_t = precision_threshold(yva, P["val"]["ensemble"], TARGET_BLOCK_PRECISION)
    if block_t <= review_t:  # F2 point is already very precise: keep a distinct, stricter auto-block band
        block_t = max(precision_threshold(yva, P["val"]["ensemble"], 0.98), review_t + 0.25 * (1 - review_t))
    # Anomaly tripwire: Isolation Forest flags the most unusual ~0.2% of (validation) legit behaviour for REVIEW,
    # independent of the supervised score -> a safety net for fraud patterns the classifiers never saw.
    anomaly_t = float(np.quantile(P["val"]["isolation_forest"][yva == 0], 1 - ANOMALY_REVIEW_RATE))
    thresholds = {"review": review_t, "block": block_t, "anomaly": anomaly_t}
    log(f"Decision thresholds: review >= {review_t:.3f}, block >= {block_t:.3f}, anomaly tripwire >= {anomaly_t:.3f}")

    # ---- 3) evaluation on the untouched test window
    model_metrics, curves, per_type = {}, {}, {}
    for name in ["xgboost", "lightgbm", "isolation_forest", "ensemble"]:
        thr = review_t if name == "ensemble" else fbeta_threshold(yva, P["val"][name])
        model_metrics[name] = summary(yte, P["test"][name], thr)
        curves[name] = curve_points(yte, P["test"][name])
        flagged = P["test"][name] >= thr
        per_type[name] = {ft: float(flagged[(te.fraud_type == ft).values].mean())
                          for ft in FRAUD_TYPES if (te.fraud_type == ft).any()}
        log(f"  {name:16s} PR-AUC={model_metrics[name]['pr_auc']:.3f} ROC-AUC={model_metrics[name]['roc_auc']:.3f} "
            f"P={model_metrics[name]['precision']:.3f} R={model_metrics[name]['recall']:.3f}")
    final_flag = (P["test"]["ensemble"] >= review_t) | (P["test"]["isolation_forest"] >= anomaly_t)
    model_metrics["final_system"] = {
        "pr_auc": model_metrics["ensemble"]["pr_auc"], "roc_auc": model_metrics["ensemble"]["roc_auc"],
        "recall_at_p80": model_metrics["ensemble"]["recall_at_p80"],
        **at_threshold(yte, final_flag.astype(float), 0.5)}
    per_type["final_system"] = {ft: float(final_flag[(te.fraud_type == ft).values].mean())
                                for ft in FRAUD_TYPES if (te.fraud_type == ft).any()}
    log(f"  final (ens+tripwire) P={model_metrics['final_system']['precision']:.3f} "
        f"R={model_metrics['final_system']['recall']:.3f}")

    # ---- 4) novel-pattern experiment: hide one fraud type from training
    log(f"Novelty experiment: train without '{NOVEL_TYPE}' and test on it")
    keep_tr, keep_va = (tr.fraud_type != NOVEL_TYPE).values, (va.fraud_type != NOVEL_TYPE).values
    m_nov = fit_xgb(Xtr[keep_tr], ytr[keep_tr], Xva[keep_va], yva[keep_va], spw)
    m_nov_lgb = fit_lgbm(*smote(Xtr[keep_tr], ytr[keep_tr]), Xva[keep_va], yva[keep_va])
    sup_w = {"xgb": weights["xgb"], "lgbm": weights["lgbm"], "iso": 0.0}
    sv = blend(m_nov.predict_proba(Xva[keep_va])[:, 1], m_nov_lgb.predict_proba(Xva[keep_va])[:, 1], 0, sup_w)
    st = blend(m_nov.predict_proba(Xte)[:, 1], m_nov_lgb.predict_proba(Xte)[:, 1], 0, sup_w)
    thr = fbeta_threshold(yva[keep_va], sv)
    is_novel = (te.fraud_type == NOVEL_TYPE).values
    sup_flag = st >= thr
    trip_flag = sup_flag | (P["test"]["isolation_forest"] >= anomaly_t)
    novelty = {"held_out_type": NOVEL_TYPE, "n_test_cases": int(is_novel.sum()),
               "supervised_only": {"recall_on_unseen_type": float(sup_flag[is_novel].mean()),
                                   "overall_precision": at_threshold(yte, sup_flag.astype(float), 0.5)["precision"],
                                   "alerts_per_1k": float(1000 * sup_flag.mean())},
               "supervised_plus_anomaly_tripwire": {
                   "recall_on_unseen_type": float(trip_flag[is_novel].mean()),
                   "overall_precision": at_threshold(yte, trip_flag.astype(float), 0.5)["precision"],
                   "alerts_per_1k": float(1000 * trip_flag.mean())}}
    log(f"  novelty: {json.dumps({k: v for k, v in novelty.items() if isinstance(v, dict)}, default=str)[:400]}")

    # ---- 5) business impact on the test window
    risk = P["test"]["ensemble"]
    decision = np.where(risk >= block_t, "BLOCK",
                        np.where((risk >= review_t) | (P["test"]["isolation_forest"] >= anomaly_t), "REVIEW", "APPROVE"))
    fraud_amt = te.amount[yte == 1].sum()
    caught_amt = te.amount[(yte == 1) & (decision != "APPROVE")].sum()
    blocked_amt = te.amount[(yte == 1) & (decision == "BLOCK")].sum()
    business = {"fraud_amount_total": float(fraud_amt), "fraud_amount_flagged": float(caught_amt),
                "fraud_amount_auto_blocked": float(blocked_amt),
                "pct_fraud_amount_flagged": float(caught_amt / max(fraud_amt, 1)),
                "decisions": pd.Series(decision).value_counts().to_dict(),
                "legit_customers_blocked": int(((yte == 0) & (decision == "BLOCK")).sum()),
                "legit_sent_to_review": int(((yte == 0) & (decision == "REVIEW")).sum())}
    log(f"  business: {business['pct_fraud_amount_flagged']:.1%} of fraud rupees flagged; decisions={business['decisions']}")

    # ---- 6) global SHAP importance
    log("Computing SHAP explanations")
    explainer = Explainer(m_xgb, FEATURES)
    sample = pd.concat([Xte[yte == 1], Xte[yte == 0].sample(min(4000, int((yte == 0).sum())), random_state=SEED)])
    sv, _ = explainer.shap_values(sample)
    shap_global = dict(sorted(zip(FEATURES, np.abs(sv).mean(axis=0).round(5).tolist()), key=lambda kv: -kv[1]))
    sv_f, _ = explainer.shap_values(Xte[yte == 1])
    shap_fraud = dict(sorted(zip(FEATURES, np.abs(sv_f).mean(axis=0).round(5).tolist()), key=lambda kv: -kv[1]))

    # ---- save artefacts
    version = datetime.now().strftime("%Y%m%d-%H%M")
    joblib.dump({"xgb": m_xgb, "lgbm": m_lgb, "iso": m_iso, "iso_norm": iso_norm, "weights": weights,
                 "thresholds": thresholds, "features": FEATURES, "version": version}, MODELS_PATH)
    out = te[["txn_id", "timestamp", "user_id", "payee_id", "amount", "txn_type", "channel",
              "device_id", "city", "is_fraud", "fraud_type"] + [f for f in FEATURES if f != "amount"]].copy()
    for k, v in P["test"].items():
        out[f"score_{k}"] = v
    out["decision"] = decision
    out.to_parquet(TEST_PRED_PATH, index=False)

    fi_gain = dict(sorted(zip(FEATURES, m_xgb.feature_importances_.round(5).tolist()), key=lambda kv: -kv[1]))
    metrics = {
        "version": version, "trained_at": datetime.now().isoformat(timespec="seconds"),
        "dataset": {"transactions": int(len(df)), "users": int(df.user_id.nunique()),
                    "fraud_txns": int(df.is_fraud.sum()), "fraud_rate": float(df.is_fraud.mean()),
                    "fraud_by_type": df[df.is_fraud == 1].fraud_type.value_counts().to_dict(),
                    "burn_in_days": BURN_IN_DAYS},
        "splits": split_info, "imbalance_ratio": spw, "imbalance_experiment": imb,
        "models": model_metrics, "curves": curves, "recall_by_fraud_type": per_type,
        "ensemble_weights": {k: float(v) for k, v in weights.items()}, "thresholds": thresholds, "novelty_experiment": novelty,
        "business_impact": business, "shap_global": shap_global, "shap_fraud_only": shap_fraud,
        "xgb_gain_importance": fi_gain, "explainer_backend": explainer.backend,
        "best_iterations": {"xgboost": int(getattr(m_xgb, "best_iteration", -1) or -1),
                            "lightgbm": int(getattr(m_lgb, "best_iteration_", -1) or -1)},
        "train_seconds": round(time.time() - t_start, 1),
    }
    METRICS_PATH.write_text(json.dumps(metrics, indent=2, default=str))
    log(f"Done in {metrics['train_seconds']}s -> artefacts in {ART_DIR}")
    return metrics


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--regen", action="store_true", help="regenerate synthetic data")
    ap.add_argument("--users", type=int, default=N_USERS)
    ap.add_argument("--days", type=int, default=N_DAYS)
    a = ap.parse_args()
    main(regen=a.regen, n_users=a.users, n_days=a.days)
