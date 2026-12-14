"""Central paths and constants for the fraud detection project."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
ART_DIR = ROOT / "artifacts"

RAW_PATH = DATA_DIR / "transactions.parquet"
FEAT_PATH = DATA_DIR / "features.parquet"

MODELS_PATH = ART_DIR / "models.joblib"
STORE_PATH = ART_DIR / "feature_store.pkl"
GENERATOR_PATH = ART_DIR / "generator.pkl"
METRICS_PATH = ART_DIR / "metrics.json"
TEST_PRED_PATH = ART_DIR / "test_predictions.parquet"

SEED = 42

# Simulation size (kept laptop-friendly; scale up via CLI flags)
N_USERS = 2000
N_DAYS = 100
BURN_IN_DAYS = 14          # first days are dropped: user histories are still empty
TRAIN_FRAC, VAL_FRAC = 0.70, 0.15   # temporal split; remainder is the test window

# Decision policy
TARGET_BLOCK_PRECISION = 0.90  # auto-block only when we are very sure
ANOMALY_REVIEW_RATE = 0.002   # Isolation-Forest tripwire: review the most anomalous 0.2% of legit-like traffic
