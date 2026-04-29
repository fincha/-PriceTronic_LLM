from __future__ import annotations

import os
from pathlib import Path

PACKAGE_ROOT = Path(__file__).resolve().parent
LLM_ROOT = PACKAGE_ROOT.parent.parent
REPO_ROOT = LLM_ROOT.parent

DATA_DIR = LLM_ROOT / "data"
ARTIFACT_DIR = LLM_ROOT / "artifacts"
ADAPTER_DIR = ARTIFACT_DIR / "adapters"
MERGED_DIR = ARTIFACT_DIR / "merged"

TRAIN_JSONL = DATA_DIR / "train.jsonl"
VALID_JSONL = DATA_DIR / "valid.jsonl"
TEST_JSONL = DATA_DIR / "test.jsonl"

# Reuse the ml extractor's parquet as the row source — it already matches AdPayload.
ML_RAW_PARQUET = REPO_ROOT / "PriceTronic_Data" / "ml" / "data" / "raw" / "ads.parquet"

ML_API_URL = os.environ.get("PRICETRONIC_ML_URL", "http://127.0.0.1:8000")
LLM_API_PORT = int(os.environ.get("PRICETRONIC_LLM_PORT", "8001"))

# MLX base model. Qwen2.5-7B-Instruct-4bit is strong in German and fits in 48GB.
BASE_MODEL = os.environ.get(
    "PRICETRONIC_LLM_BASE_MODEL",
    "mlx-community/Qwen2.5-7B-Instruct-4bit",
)

SYSTEM_PROMPT = (
    "Du erklärst Gebrauchtwagenpreise sachlich auf Deutsch. "
    "Nutze die bereitgestellten SHAP-Beiträge und nenne konkrete EUR-Beträge. "
    "Kein Marketing, keine Spekulation — nur die Fakten aus dem Input."
)

TOP_N_CONTRIBUTIONS = 6

# Prior cap: stop rendering contributions with |shap_eur| below this. Avoids
# templating noise that's dominated by rounding.
MIN_SHAP_EUR = 50.0

# Price band for sampling. Mirror ml config to stay in the model's trust region.
PRICE_MIN = 500.0
PRICE_MAX = 300_000.0

RANDOM_SEED = 42

for d in (DATA_DIR, ARTIFACT_DIR):
    d.mkdir(parents=True, exist_ok=True)
