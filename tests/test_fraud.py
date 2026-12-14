import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fraud.config import MODELS_PATH  # noqa: E402
from fraud.data_generator import UPIGenerator  # noqa: E402
from fraud.features import FEATURES, FeatureStore  # noqa: E402


def _txn(ts, payee="M1", amount=100.0, device="D1", city="Delhi", user="U1"):
    return dict(timestamp=pd.Timestamp(ts), user_id=user, payee_id=payee, amount=amount,
                txn_type="P2M", channel="QR_SCAN", device_id=device, city=city)


def test_features_use_only_the_past():
    fs = FeatureStore()
    f1 = fs.transform(_txn("2026-01-01 10:00"))
    assert f1["user_total_txns"] == 0 and f1["user_txn_count_1h"] == 0  # cold start: nothing before it
    f2 = fs.transform(_txn("2026-01-01 10:20"))
    assert f2["is_new_payee"] == 0 and f2["user_txn_count_1h"] == 1 and f2["user_payee_txn_count"] == 1
    f3 = fs.transform(_txn("2026-01-01 12:00", payee="M2", amount=5000, device="D9", city="Mumbai"))
    assert f3["is_new_payee"] == 1 and f3["is_new_device"] == 1 and f3["is_new_city"] == 1
    assert f3["user_txn_count_1h"] == 0 and f3["user_txn_count_24h"] == 2
    assert f3["amount_to_user_median"] == pytest.approx(50.0, rel=0.01)
    assert set(FEATURES) <= set(f3)


def test_compute_does_not_mutate_state():
    fs = FeatureStore()
    fs.transform(_txn("2026-01-01 10:00"))
    a = fs.compute(_txn("2026-01-01 11:00"))
    b = fs.compute(_txn("2026-01-01 11:00"))
    assert a == b and fs.users["U1"].n == 1


def test_payee_mule_signal():
    fs = FeatureStore()
    for i in range(5):
        fs.transform(_txn(f"2026-01-01 1{i}:00", payee="MULE", user=f"U{i}"))
    f = fs.compute(_txn("2026-01-01 16:00", payee="MULE", user="U99"))
    assert f["payee_distinct_senders_24h"] == 5


def test_generator_has_fraud_and_is_sorted():
    g = UPIGenerator(n_users=60, seed=1)
    df = g.generate(n_days=30, episodes_per_user=0.5)
    assert df.is_fraud.sum() > 0 and df.timestamp.is_monotonic_increasing
    assert set(df[df.is_fraud == 1].fraud_type) <= {"account_takeover", "collect_scam", "micro_probe", "fake_qr"}
    live = g.stream(20)
    assert len(live) == 20


needs_model = pytest.mark.skipif(not MODELS_PATH.exists(), reason="run `python -m fraud.train` first")


@needs_model
def test_scorer_ranks_account_takeover_above_normal():
    from fraud.config import RAW_PATH
    from fraud.scoring import FraudScorer

    s = FraudScorer()
    raw = pd.read_parquet(RAW_PATH)
    uid = raw.user_id.value_counts().index[10]
    h = raw[raw.user_id == uid]
    t = raw.timestamp.max() + pd.Timedelta(hours=12)
    normal = dict(user_id=uid, payee_id=h.payee_id.mode().iat[0], amount=float(h.amount.median()),
                  txn_type="P2M", channel="QR_SCAN", device_id=h.device_id.mode().iat[0],
                  city=h.city.mode().iat[0], timestamp=t.replace(hour=13))
    ato = dict(normal, payee_id="U90001", amount=45000.0, txn_type="P2P", channel="UPI_APP",
               device_id="D_NEW", city="Kolkata" if normal["city"] != "Kolkata" else "Delhi",
               timestamp=t.replace(hour=3))
    r_norm = s.score(normal, update_state=False)
    r_ato = s.score(ato, update_state=False)
    assert r_ato["risk_score"] > r_norm["risk_score"]
    assert r_ato["decision"] in {"REVIEW", "BLOCK"} and r_ato["reasons"]


@needs_model
def test_api_endpoints():
    from fastapi.testclient import TestClient

    from api.main import app

    with TestClient(app) as c:
        assert c.get("/health").json()["status"] == "ok"
        r = c.post("/score", json=dict(user_id="U00042", payee_id="U90007", amount=24999, txn_type="P2P",
                                       channel="COLLECT_REQUEST", device_id="DX", city="Mumbai"))
        assert r.status_code == 200 and r.json()["decision"] in {"APPROVE", "REVIEW", "BLOCK"}
        assert len(c.post("/simulate?n=20").json()) == 20
        assert c.get("/stats").json()["scored"] >= 21
