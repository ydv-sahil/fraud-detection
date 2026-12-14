"""SHAP explanations for flagged transactions.

We explain the XGBoost component of the ensemble with TreeSHAP (exact Shapley values for
tree models, computed in milliseconds). Each SHAP value is the contribution of a feature
to the model's log-odds of fraud for *this* transaction; positive = pushes towards fraud.
If the `shap` package is unavailable or incompatible with the installed XGBoost, we fall
back to XGBoost's built-in TreeSHAP (`pred_contribs=True`), which is the same algorithm.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .features import reason_text

# Features that shape the score but are not meaningful *reasons* to show an analyst
CONTEXT_FEATURES = {"user_tenure_days", "user_total_txns", "user_device_count", "day_of_week", "is_weekend",
                    "txn_type_P2P", "txn_type_P2M", "txn_type_BILL_PAY", "channel_UPI_APP", "user_txn_count_7d"}


class Explainer:
    def __init__(self, xgb_model, features: list[str]):
        self.model = xgb_model
        self.features = features
        self.backend = "xgboost-native-treeshap"
        self._shap = None
        try:
            import shap

            exp = shap.TreeExplainer(xgb_model)
            exp.shap_values(pd.DataFrame(np.zeros((1, len(features))), columns=features))
            self._shap = exp
            self.backend = "shap.TreeExplainer"
        except Exception:  # pragma: no cover - depends on library versions
            self._shap = None

    def shap_values(self, X: pd.DataFrame) -> tuple[np.ndarray, float]:
        X = X[self.features]
        if self._shap is not None:
            sv = np.asarray(self._shap.shap_values(X))
            base = float(np.ravel(self._shap.expected_value)[-1])
            if sv.ndim == 3:  # some versions return [class0, class1]
                sv = sv[-1]
            return sv, base
        import xgboost as xgb

        contribs = self.model.get_booster().predict(xgb.DMatrix(X), pred_contribs=True)
        return contribs[:, :-1], float(contribs[0, -1])

    def explain_row(self, x: pd.DataFrame) -> dict:
        """Full attribution for a single transaction (1-row DataFrame)."""
        sv, base = self.shap_values(x)
        sv = sv[0]
        vals = x[self.features].iloc[0]
        order = np.argsort(-np.abs(sv))
        contribs = [
            {"feature": self.features[i], "value": float(vals.iloc[i]), "shap": float(sv[i]),
             "reason": reason_text(self.features[i], float(vals.iloc[i]), float(vals["amount"]))}
            for i in order
        ]
        return {"base_value": base, "contributions": contribs}

    def top_reasons(self, x: pd.DataFrame, k: int = 4) -> list[dict]:
        """Top-k features that pushed THIS transaction towards fraud."""
        exp = self.explain_row(x)
        pos = [c for c in exp["contributions"] if c["shap"] > 0 and c["feature"] not in CONTEXT_FEATURES]
        return pos[:k]
