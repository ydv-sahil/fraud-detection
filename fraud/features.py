"""Behavioural feature engineering via an online *feature store*.

Key design decision: features are computed by ONE class, `FeatureStore`, that walks
transactions in time order and keeps per-user and per-payee state. The exact same code
builds the training set (batch replay) and scores live transactions in the API, so there
is no training/serving skew and no look-ahead leakage: every feature for a transaction
uses only transactions that happened *before* it.
"""
from __future__ import annotations

import math
from collections import deque

import numpy as np
import pandas as pd

HOUR, DAY, WEEK = 3600.0, 86400.0, 7 * 86400.0
COLD_GAP = 30 * DAY  # "seconds since last txn" for a user with no history

CATEGORICAL = {
    "txn_type": ["P2P", "P2M", "BILL_PAY"],
    "channel": ["UPI_APP", "QR_SCAN", "COLLECT_REQUEST", "UPI_INTENT"],
}

FEATURES = [
    # transaction itself
    "amount", "log_amount", "hour", "is_night", "day_of_week", "is_weekend",
    *[f"{k}_{v}" for k, vals in CATEGORICAL.items() for v in vals],
    # velocity
    "user_txn_count_1h", "user_txn_count_24h", "user_txn_count_7d",
    "user_amount_sum_24h", "secs_since_last_txn",
    # deviation from the user's own normal behaviour
    "amount_to_user_median", "amount_zscore", "hour_deviation",
    # new payee / device / location
    "is_new_payee", "user_payee_txn_count", "new_payees_24h",
    "is_new_device", "user_device_count", "is_new_city",
    # user history depth
    "user_tenure_days", "user_total_txns",
    # payee (receiver) risk: mule accounts receive from many victims, are newly seen
    "payee_age_days", "payee_txn_count_24h", "payee_distinct_senders_24h", "payee_total_txns",
]

# Plain-English templates used to turn SHAP attributions into analyst-readable reasons
REASON_TEMPLATES = {
    "amount": "High amount: Rs {v:,.0f}",
    "log_amount": "High amount: Rs {raw_amount:,.0f}",
    "amount_to_user_median": "Amount is {v:.1f}x this user's usual payment",
    "amount_zscore": "Amount is {v:.1f} std-devs above user's normal",
    "is_new_payee": "First-ever payment to this payee",
    "new_payees_24h": "{v:.0f} new payees in the last 24h",
    "is_new_device": "Transaction from a never-seen device",
    "is_new_city": "Transaction from a new city",
    "user_txn_count_1h": "Burst: {v:.0f} txns by this user in the last hour",
    "user_txn_count_24h": "{v:.0f} txns by this user in the last 24h",
    "user_amount_sum_24h": "Rs {v:,.0f} already sent in the last 24h",
    "secs_since_last_txn": "Only {v:.0f}s since the previous transaction",
    "hour_deviation": "Unusual time: {v:.1f}h away from user's typical hour",
    "is_night": "Night-time transaction (00:00-05:59)",
    "hour": "Transaction at hour {v:.0f}",
    "payee_age_days": "Payee first seen only {v:.1f} days ago",
    "payee_distinct_senders_24h": "Payee received money from {v:.0f} different users in 24h",
    "payee_txn_count_24h": "Payee received {v:.0f} payments in 24h",
    "payee_total_txns": "Payee has little history ({v:.0f} txns)",
    "channel_COLLECT_REQUEST": "Payment via a collect request (common scam vector)",
    "channel_UPI_INTENT": "Paid via UPI intent link",
    "channel_QR_SCAN": "Paid by scanning a QR code",
    "user_payee_txn_count": "User has paid this payee {v:.0f} times before",
    "user_device_count": "User has used {v:.0f} devices",
    "user_tenure_days": "User tenure {v:.0f} days",
    "user_total_txns": "User history: {v:.0f} txns",
}


def to_ts(x) -> pd.Timestamp:
    return x if isinstance(x, pd.Timestamp) else pd.Timestamp(x)


class _UserState:
    __slots__ = ("recent", "log_amounts", "payees", "devices", "cities", "first_ts",
                 "last_ts", "sin", "cos", "n", "new_payee_times")

    def __init__(self, ts: float):
        self.recent: deque = deque()                 # (ts, amount) within 7 days
        self.log_amounts: deque = deque(maxlen=100)  # bounded window for median / z-score
        self.payees: dict[str, int] = {}
        self.devices: set[str] = set()
        self.cities: set[str] = set()
        self.first_ts = ts
        self.last_ts = ts
        self.sin = self.cos = 0.0                    # circular mean of active hour
        self.n = 0
        self.new_payee_times: deque = deque()


class _PayeeState:
    __slots__ = ("first_ts", "recent", "total")

    def __init__(self, ts: float):
        self.first_ts = ts
        self.recent: deque = deque()                 # (ts, sender) within 24h
        self.total = 0


class FeatureStore:
    """Keeps behavioural state; `transform` = compute features (from the past) then update."""

    def __init__(self):
        self.users: dict[str, _UserState] = {}
        self.payees: dict[str, _PayeeState] = {}

    # ------------------------------------------------------------- compute
    def compute(self, txn: dict) -> dict:
        dt = to_ts(txn["timestamp"])
        ts = dt.timestamp()
        amount = float(txn["amount"])
        hour = dt.hour + dt.minute / 60.0
        f = {
            "amount": amount, "log_amount": math.log1p(amount), "hour": hour,
            "is_night": int(dt.hour < 6), "day_of_week": dt.day_of_week,
            "is_weekend": int(dt.day_of_week >= 5),
        }
        for k, vals in CATEGORICAL.items():
            for v in vals:
                f[f"{k}_{v}"] = int(txn[k] == v)

        u = self.users.get(txn["user_id"])
        if u is not None and u.n > 0:
            c1 = c24 = c7 = 0
            s24 = 0.0
            for t, a in u.recent:
                gap = ts - t
                if gap <= WEEK:
                    c7 += 1
                    if gap <= DAY:
                        c24 += 1
                        s24 += a
                        if gap <= HOUR:
                            c1 += 1
            la = np.fromiter(u.log_amounts, float)
            med = float(np.median(la))
            f.update(
                user_txn_count_1h=c1, user_txn_count_24h=c24, user_txn_count_7d=c7,
                user_amount_sum_24h=s24, secs_since_last_txn=max(0.0, ts - u.last_ts),
                amount_to_user_median=amount / max(math.expm1(med), 1.0),
                amount_zscore=(math.log1p(amount) - la.mean()) / (la.std() + 0.25),
                is_new_payee=int(txn["payee_id"] not in u.payees),
                user_payee_txn_count=u.payees.get(txn["payee_id"], 0),
                new_payees_24h=sum(1 for t in u.new_payee_times if ts - t <= DAY),
                is_new_device=int(txn["device_id"] not in u.devices),
                user_device_count=len(u.devices),
                is_new_city=int(txn["city"] not in u.cities),
                user_tenure_days=(ts - u.first_ts) / DAY, user_total_txns=u.n,
            )
            mean_hour = (math.degrees(math.atan2(u.sin, u.cos)) % 360) / 15.0
            d = abs(hour - mean_hour)
            f["hour_deviation"] = min(d, 24 - d)
        else:  # cold start: neutral defaults (trees also see user_total_txns == 0)
            f.update(
                user_txn_count_1h=0, user_txn_count_24h=0, user_txn_count_7d=0,
                user_amount_sum_24h=0.0, secs_since_last_txn=COLD_GAP,
                amount_to_user_median=1.0, amount_zscore=0.0, is_new_payee=1,
                user_payee_txn_count=0, new_payees_24h=0, is_new_device=0,
                user_device_count=0, is_new_city=0, user_tenure_days=0.0,
                user_total_txns=0, hour_deviation=0.0,
            )

        p = self.payees.get(txn["payee_id"])
        if p is not None:
            recent = [(t, s) for t, s in p.recent if ts - t <= DAY]
            f.update(
                payee_age_days=(ts - p.first_ts) / DAY, payee_txn_count_24h=len(recent),
                payee_distinct_senders_24h=len({s for _, s in recent}), payee_total_txns=p.total,
            )
        else:
            f.update(payee_age_days=0.0, payee_txn_count_24h=0,
                     payee_distinct_senders_24h=0, payee_total_txns=0)
        return f

    # -------------------------------------------------------------- update
    def update(self, txn: dict) -> None:
        dt = to_ts(txn["timestamp"])
        ts = dt.timestamp()
        uid, pid = txn["user_id"], txn["payee_id"]
        u = self.users.get(uid)
        if u is None:
            u = self.users[uid] = _UserState(ts)
        if pid not in u.payees:
            u.new_payee_times.append(ts)
        while u.new_payee_times and ts - u.new_payee_times[0] > DAY:
            u.new_payee_times.popleft()
        u.payees[pid] = u.payees.get(pid, 0) + 1
        u.devices.add(txn["device_id"])
        u.cities.add(txn["city"])
        u.recent.append((ts, float(txn["amount"])))
        while u.recent and ts - u.recent[0][0] > WEEK:
            u.recent.popleft()
        u.log_amounts.append(math.log1p(float(txn["amount"])))
        ang = math.radians((dt.hour + dt.minute / 60.0) * 15.0)
        u.sin += math.sin(ang)
        u.cos += math.cos(ang)
        u.n += 1
        u.last_ts = max(u.last_ts, ts)

        p = self.payees.get(pid)
        if p is None:
            p = self.payees[pid] = _PayeeState(ts)
        p.recent.append((ts, uid))
        while p.recent and ts - p.recent[0][0] > DAY:
            p.recent.popleft()
        p.total += 1

    def transform(self, txn: dict) -> dict:
        f = self.compute(txn)
        self.update(txn)
        return f

    # --------------------------------------------------------------- batch
    def build(self, df: pd.DataFrame) -> pd.DataFrame:
        """Replay a time-sorted dataframe through the store -> feature matrix."""
        df = df.sort_values("timestamp", kind="stable")
        cols = ["timestamp", "user_id", "payee_id", "amount", "txn_type", "channel", "device_id", "city"]
        feats = [self.transform(dict(zip(cols, row))) for row in df[cols].itertuples(index=False, name=None)]
        return pd.DataFrame(feats, index=df.index)[FEATURES]


def reason_text(feature: str, value: float, raw_amount: float | None = None) -> str:
    tpl = REASON_TEMPLATES.get(feature)
    if tpl is None:
        return f"{feature} = {value:.3g}"
    try:
        return tpl.format(v=value, raw_amount=raw_amount or 0.0)
    except (ValueError, KeyError):
        return f"{feature} = {value}"
