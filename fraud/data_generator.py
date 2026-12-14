"""Synthetic UPI transaction generator.

Real UPI fraud data is not public, so we simulate it with:
  * realistic *user behaviour* (segments, spending levels, active hours, favourite
    merchants/contacts, home city, devices, festival spikes), and
  * four *fraud patterns* that are common in Indian digital payments:
      - account_takeover : SIM-swap / stolen phone -> new device, new city, night-time
                           burst of high-value P2P transfers to mule accounts
      - collect_scam     : victim is tricked into approving a UPI "collect request"
                           from a mule (victim's own device + city -> subtle)
      - micro_probe      : tiny test payments (Rs 1-10) to a fake merchant, then a drain
      - fake_qr          : victim scans a fraudulent merchant QR (subtle, moderate amount)
  * hard negatives: legit phone upgrades, travel, rent/gadget purchases to new payees.

The same generator object is pickled after training so the live-stream simulator can
keep producing *new* transactions for the same users (used by the dashboard / API demo).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .config import N_DAYS, N_USERS, SEED

CITIES = ["Delhi", "Mumbai", "Bengaluru", "Hyderabad", "Chennai", "Kolkata", "Pune",
          "Jaipur", "Lucknow", "Chandigarh", "Gurugram", "Rewari", "Patiala", "Hisar",
          "Ahmedabad", "Indore"]
TXN_TYPES = ["P2P", "P2M", "BILL_PAY"]
CHANNELS = ["UPI_APP", "QR_SCAN", "COLLECT_REQUEST", "UPI_INTENT"]
FRAUD_TYPES = ["account_takeover", "collect_scam", "micro_probe", "fake_qr"]
FRAUD_TYPE_P = [0.35, 0.30, 0.15, 0.20]

SEGMENTS = {
    #              share  median Rs  sigma  txns/day  mean hour  hour sd
    "student":  dict(share=0.25, median_amt=180, sigma=0.9, rate=1.0, hour=19, hour_sd=3.5),
    "salaried": dict(share=0.40, median_amt=650, sigma=1.0, rate=1.3, hour=14, hour_sd=4.0),
    "business": dict(share=0.20, median_amt=1800, sigma=1.1, rate=2.6, hour=13, hour_sd=3.0),
    "senior":   dict(share=0.15, median_amt=450, sigma=0.8, rate=0.5, hour=11, hour_sd=2.5),
}
UPI_TXN_LIMIT = 100_000.0  # NPCI per-transaction cap for most P2P/P2M payments
FESTIVAL_DAYS = range(64, 67)  # a Holi/Diwali-like spending spike (hard negatives)


@dataclass
class UserProfile:
    user_id: str
    segment: str
    median_amt: float
    sigma: float
    rate: float
    hour: float
    hour_sd: float
    home_city: str
    devices: list
    contacts: list
    merchants: list
    billers: list
    device_switch_day: int | None = None
    extra: dict = field(default_factory=dict)


class UPIGenerator:
    def __init__(self, n_users: int = N_USERS, n_merchants: int = 1500, n_mules: int = 1500,
                 n_fake_merchants: int = 400, start: str = "2026-01-01", seed: int = SEED):
        self.rng = np.random.default_rng(seed)
        self.start = pd.Timestamp(start)
        self._device_counter = 0
        self.merchants = [f"M{i:05d}" for i in range(n_merchants)]
        pop = 1.0 / np.arange(1, n_merchants + 1) ** 0.9          # Zipf-like popularity
        self.merchant_p = pop / pop.sum()
        self.mules = [f"U9{i:04d}" for i in range(n_mules)]           # mule person accounts
        self.fake_merchants = [f"M9{i:04d}" for i in range(n_fake_merchants)]
        self.billers = [f"B{i:03d}" for i in range(40)]
        self.user_ids = [f"U{i:05d}" for i in range(n_users)]
        self.users = [self._make_user(uid) for uid in self.user_ids]
        self.user_rates = np.array([u.rate for u in self.users])

    # ------------------------------------------------------------------ users
    def _new_device(self) -> str:
        self._device_counter += 1
        return f"D{self._device_counter:06d}"

    def _make_user(self, uid: str) -> UserProfile:
        r = self.rng
        seg = r.choice(list(SEGMENTS), p=[s["share"] for s in SEGMENTS.values()])
        s = SEGMENTS[seg]
        devices = [self._new_device()]
        if r.random() < 0.10:
            devices.append(self._new_device())   # tablet / second phone
        switch_day = None
        if r.random() < 0.04:                    # legit phone upgrade -> hard negative
            devices.append(self._new_device())
            switch_day = int(r.integers(20, N_DAYS))
        return UserProfile(
            user_id=uid, segment=seg,
            median_amt=s["median_amt"] * r.lognormal(0, 0.4),
            sigma=s["sigma"], rate=s["rate"] * r.gamma(2.0, 0.5),
            hour=(s["hour"] + r.normal(0, 2)) % 24, hour_sd=s["hour_sd"],
            home_city=r.choice(CITIES),
            devices=devices,
            contacts=list(r.choice(self.user_ids, size=int(r.integers(3, 13)), replace=False)),
            merchants=list(r.choice(self.merchants, size=int(r.integers(5, 21)),
                                    replace=False, p=self.merchant_p)),
            billers=list(r.choice(self.billers, size=int(r.integers(1, 4)), replace=False)),
            device_switch_day=switch_day,
        )

    # ------------------------------------------------------------ legit txns
    def _primary_device(self, u: UserProfile, day: int) -> str:
        if u.device_switch_day is not None and day >= u.device_switch_day:
            return u.devices[-1]
        return u.devices[0]

    def legit_txn(self, u: UserProfile, ts: pd.Timestamp) -> dict:
        r = self.rng
        day = (ts - self.start).days
        fest = 1.5 if day in FESTIVAL_DAYS else 1.0
        kind = r.choice(TXN_TYPES, p=[0.30, 0.60, 0.10])
        if kind == "P2M":
            x = r.random()
            if x < 0.80:
                payee = r.choice(u.merchants)
            elif x < 0.92:
                payee = r.choice(self.merchants, p=self.merchant_p)
            elif x < 0.97:   # brand-new small shop / street vendor never seen before
                payee = f"M5{r.integers(10**7):07d}"
            else:            # some fraudulent QR codes are pasted over real shops -> they also get legit traffic
                payee = r.choice(self.fake_merchants)
            channel = "QR_SCAN" if r.random() < 0.6 else "UPI_INTENT"
            amount = r.lognormal(np.log(u.median_amt * 0.8 * fest), u.sigma)
        elif kind == "P2P":
            x = r.random()
            if x < 0.85:
                payee = r.choice(u.contacts)
            elif x < 0.93:
                payee = r.choice(self.user_ids)
            elif x < 0.97:   # friend on another bank/app: a VPA never seen on our platform
                payee = f"U5{r.integers(10**7):07d}"
            else:            # mule accounts are often real, older accounts that are rented out
                payee = r.choice(self.mules)
            channel = "COLLECT_REQUEST" if r.random() < 0.18 else "UPI_APP"
            amount = r.lognormal(np.log(u.median_amt * 1.3), u.sigma)
            if r.random() < 0.7:
                amount = max(10, round(amount, -1))
        else:
            payee = r.choice(u.billers)
            channel = "UPI_APP"
            amount = r.lognormal(np.log(u.median_amt * 2.5), 0.5)
        if r.random() < 0.03:                     # rent / gadget / fees -> big legit payment
            amount *= r.uniform(4, 15)
            if r.random() < 0.6:
                payee = r.choice(self.user_ids) if kind == "P2P" else r.choice(self.merchants)
        device = self._primary_device(u, day)
        if len(u.devices) > 1 and r.random() < 0.03:
            device = r.choice(u.devices)
        city = u.home_city if r.random() < 0.90 else r.choice(CITIES)
        return self._row(ts, u.user_id, payee, amount, kind, channel, device, city, 0, "legit")

    def _row(self, ts, uid, payee, amount, kind, channel, device, city, label, ftype) -> dict:
        return dict(timestamp=ts, user_id=uid, payee_id=payee,
                    amount=float(np.clip(round(amount, 2), 1.0, UPI_TXN_LIMIT)),
                    txn_type=kind, channel=channel, device_id=device, city=city,
                    is_fraud=label, fraud_type=ftype)

    def _sample_time(self, u: UserProfile, day_start: pd.Timestamp) -> pd.Timestamp:
        hour = self.rng.normal(u.hour, u.hour_sd) % 24
        return day_start + pd.Timedelta(hours=float(hour))

    # ---------------------------------------------------------- fraud txns
    def fraud_episode(self, u: UserProfile, t: pd.Timestamp, ftype: str | None = None,
                      keep_time: bool = False) -> list[dict]:
        r = self.rng
        ftype = ftype or r.choice(FRAUD_TYPES, p=FRAUD_TYPE_P)
        day = (t - self.start).days
        own_device = self._primary_device(u, day)
        rows = []
        if ftype == "account_takeover":
            # 60%: SIM-swap / stolen phone (new device, other city, often at night)
            # 40%: remote-access / screen-sharing scam: fraudster drives the victim's OWN phone
            remote = r.random() < 0.4
            dev = own_device if remote else self._new_device()
            city = u.home_city if remote else r.choice([c for c in CITIES if c != u.home_city])
            if not remote and not keep_time and r.random() < 0.6:   # fraudsters prefer night when victim is asleep
                t = t.normalize() + pd.Timedelta(hours=float(r.uniform(0, 5)))
            mules = r.choice(self.mules, size=2, replace=False)
            for _ in range(int(r.integers(1, 5))):
                amt = max(1500.0, u.median_amt * r.uniform(3, 25))
                rows.append(self._row(t, u.user_id, r.choice(mules), amt, "P2P", "UPI_APP", dev, city, 1, ftype))
                t += pd.Timedelta(minutes=float(r.uniform(1, 15)))
        elif ftype == "collect_scam":
            mule = r.choice(self.mules)
            for _ in range(1 if r.random() < 0.7 else 2):
                amt = min(UPI_TXN_LIMIT, u.median_amt * r.uniform(1.5, 12)) if r.random() < 0.6 else r.uniform(1000, 20000)
                rows.append(self._row(t, u.user_id, mule, amt, "P2P", "COLLECT_REQUEST", own_device, u.home_city, 1, ftype))
                t += pd.Timedelta(minutes=float(r.uniform(2, 40)))
        elif ftype == "micro_probe":
            fake = r.choice(self.fake_merchants)
            dev = self._new_device() if r.random() < 0.5 else own_device
            for _ in range(int(r.integers(2, 5))):
                rows.append(self._row(t, u.user_id, fake, r.uniform(1, 10), "P2M", "UPI_INTENT", dev, u.home_city, 1, ftype))
                t += pd.Timedelta(minutes=float(r.uniform(1, 3)))
            for _ in range(int(r.integers(1, 3))):
                rows.append(self._row(t, u.user_id, fake, r.uniform(5000, 50000), "P2M", "UPI_INTENT", dev, u.home_city, 1, ftype))
                t += pd.Timedelta(minutes=float(r.uniform(1, 5)))
        else:  # fake_qr: looks like an ordinary shop payment
            fake = r.choice(self.fake_merchants)
            amt = u.median_amt * r.lognormal(0.6, 0.6)
            rows.append(self._row(t, u.user_id, fake, amt, "P2M", "QR_SCAN", own_device, u.home_city, 1, ftype))
        return rows

    # ------------------------------------------------------------- dataset
    def generate(self, n_days: int = N_DAYS, episodes_per_user: float = 0.20) -> pd.DataFrame:
        r = self.rng
        rows: list[dict] = []
        for u in self.users:
            daily = r.poisson(u.rate, size=n_days)
            for day in range(n_days):
                k = daily[day] + (r.poisson(u.rate * 0.6) if day in FESTIVAL_DAYS else 0)
                day_start = self.start + pd.Timedelta(days=day)
                for _ in range(k):
                    rows.append(self.legit_txn(u, self._sample_time(u, day_start)))
        n_eps = int(len(self.users) * episodes_per_user)
        victims = r.choice(len(self.users), size=n_eps, replace=True)
        for vi in victims:
            u = self.users[vi]
            day = int(r.integers(15, n_days))     # after burn-in
            t = self._sample_time(u, self.start + pd.Timedelta(days=day))
            rows.extend(self.fraud_episode(u, t))
        df = pd.DataFrame(rows).sort_values("timestamp", kind="stable").reset_index(drop=True)
        df.insert(0, "txn_id", [f"T{i:08d}" for i in range(len(df))])
        self.end = df["timestamp"].max()
        return df

    # ------------------------------------------------------- live stream
    def stream(self, n: int, start: pd.Timestamp | None = None, fraud_prob: float = 0.03,
               mean_gap_s: float = 30.0) -> list[dict]:
        """Generate `n` NEW transactions after the training data ends (for live demos)."""
        r = self.rng
        t = pd.Timestamp(start) if start is not None else getattr(self, "end", self.start) + pd.Timedelta(minutes=1)
        p = self.user_rates / self.user_rates.sum()
        out: list[dict] = []
        while len(out) < n:
            t += pd.Timedelta(seconds=float(r.exponential(mean_gap_s)))
            u = self.users[r.choice(len(self.users), p=p)]
            if r.random() < fraud_prob:
                out.extend(self.fraud_episode(u, t, keep_time=True))
            else:
                out.append(self.legit_txn(u, t))
        self.end = max(x["timestamp"] for x in out)
        out = sorted(out, key=lambda x: x["timestamp"])[:n]
        for x in out:
            x["txn_id"] = f"L{r.integers(1e9):09d}"
        return out
