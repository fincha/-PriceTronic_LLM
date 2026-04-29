"""Build {train,valid,test}.jsonl for LoRA finetune.

Source: ml extractor's `data/raw/ads.parquet` (one row per mobile.de ad).
For each sampled row we:
    1. rehydrate → AdPayload dict
    2. POST ml /explain to get SHAP contributions + predicted price
    3. template those into a German target paragraph
    4. emit chat-format JSONL

Stratified by `vehicle_class` × price decile to avoid overfit to cheap
VW Golfs. Split 90/5/5 with a fixed seed.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path
from typing import Any

import pandas as pd
from tqdm import tqdm

from .config import (
    ML_RAW_PARQUET,
    PRICE_MAX,
    PRICE_MIN,
    RANDOM_SEED,
    SYSTEM_PROMPT,
    TEST_JSONL,
    TOP_N_CONTRIBUTIONS,
    TRAIN_JSONL,
    VALID_JSONL,
)
from .payload import row_to_payload
from .shap_client import ExplainResponse, ShapClient
from .target_templates import render_explanation


def _stratified_sample(df: pd.DataFrame, limit: int, seed: int) -> pd.DataFrame:
    df = df[df["price"].between(PRICE_MIN, PRICE_MAX)].copy()
    df["price_bin"] = pd.qcut(df["price"], q=10, labels=False, duplicates="drop")
    df["vc"] = df["vehicle_class"].fillna("UNKNOWN")
    strata = df.groupby(["vc", "price_bin"], observed=True)
    per = max(1, limit // max(1, strata.ngroups))
    parts = [
        g.sample(n=min(len(g), per), random_state=seed)
        for _, g in strata
    ]
    out = pd.concat(parts, ignore_index=True)
    if len(out) > limit:
        out = out.sample(n=limit, random_state=seed).reset_index(drop=True)
    return out.drop(columns=["price_bin", "vc"])


def _split(n: int, seed: int) -> tuple[list[int], list[int], list[int]]:
    idx = list(range(n))
    random.Random(seed).shuffle(idx)
    a = int(n * 0.90)
    b = int(n * 0.95)
    return idx[:a], idx[a:b], idx[b:]


def _user_message(payload: dict[str, Any], explain: ExplainResponse) -> str:
    """Compact JSON the model conditions on. Keep keys stable — inference
    must send the exact same shape."""
    top = [
        {
            "name": c.name,
            "raw_value": c.raw_value,
            "is_categorical": c.is_categorical,
            "shap_eur": round(c.shap_eur, 2),
        }
        for c in explain.contributions[:TOP_N_CONTRIBUTIONS]
    ]
    car = {
        k: payload[k]
        for k in (
            "vehicle_class", "make_id", "model_id", "fuel", "gearbox",
            "condition", "mileage", "power", "first_registration",
            "seller_country", "seller_type",
        )
        if k in payload
    }
    obj = {
        "task": "price_reason",
        "prediction_eur": round(explain.price_eur, 0),
        "baseline_eur": round(explain.baseline_eur, 0),
        "p10_eur": round(explain.p10_eur, 0),
        "p90_eur": round(explain.p90_eur, 0),
        "car": car,
        "top_contributions": top,
    }
    return json.dumps(obj, ensure_ascii=False)


def _write_jsonl(path: Path, records: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False))
            f.write("\n")


def build(limit: int, seed: int, parquet: Path) -> None:
    if not parquet.exists():
        sys.exit(
            f"[build] missing {parquet}. "
            "Run `cd PriceTronic_Data/ml && uv run pricetronic-extract` first."
        )

    print(f"[build] loading {parquet}")
    df = pd.read_parquet(parquet)
    print(f"[build] {len(df):,} rows in parquet")

    sample = _stratified_sample(df, limit, seed)
    print(f"[build] sampled {len(sample):,} rows (limit={limit})")

    records: list[dict[str, Any]] = []
    skipped = 0
    with ShapClient() as client:
        for _, row in tqdm(sample.iterrows(), total=len(sample), desc="explain"):
            payload = row_to_payload(row.to_dict())
            try:
                resp = client.explain(payload)
            except Exception as e:  # noqa: BLE001 — log + skip, keep going
                skipped += 1
                if skipped <= 5:
                    print(f"[build] skip: {type(e).__name__}: {e}", file=sys.stderr)
                continue

            target = render_explanation(resp)
            user = _user_message(payload, resp)
            records.append({
                "messages": [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": user},
                    {"role": "assistant", "content": target},
                ]
            })

    print(f"[build] built {len(records):,} records ({skipped} skipped)")

    train_idx, valid_idx, test_idx = _split(len(records), seed)
    _write_jsonl(TRAIN_JSONL, [records[i] for i in train_idx])
    _write_jsonl(VALID_JSONL, [records[i] for i in valid_idx])
    _write_jsonl(TEST_JSONL,  [records[i] for i in test_idx])
    print(
        f"[build] wrote {TRAIN_JSONL.name}={len(train_idx)} "
        f"{VALID_JSONL.name}={len(valid_idx)} "
        f"{TEST_JSONL.name}={len(test_idx)}"
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=50_000)
    ap.add_argument("--seed", type=int, default=RANDOM_SEED)
    ap.add_argument("--parquet", type=Path, default=ML_RAW_PARQUET)
    args = ap.parse_args()
    build(args.limit, args.seed, args.parquet)


if __name__ == "__main__":
    main()
