"""End-to-end sanity check:

    ad_id  →  AdPayload via ml /cars/mobile/{id}  (or direct parquet lookup)
           →  /explain (ml)
           →  template (for reference target)
           →  LoRA-adapted base model prompt (via `mlx_lm.generate`)

Prints templated target + model output side by side so you can eyeball drift.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import pandas as pd

from .build_dataset import _user_message
from .config import ADAPTER_DIR, BASE_MODEL, ML_RAW_PARQUET, SYSTEM_PROMPT
from .payload import row_to_payload
from .shap_client import ShapClient
from .target_templates import render_explanation


def _load_row(ad_id: int, parquet: Path) -> dict:
    df = pd.read_parquet(parquet, columns=None)
    hit = df[df["mobile_ad_id"].astype("int64") == int(ad_id)]
    if hit.empty:
        sys.exit(f"[infer] ad_id {ad_id} not found in parquet")
    return hit.iloc[0].to_dict()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ad-id", type=int, required=True)
    ap.add_argument("--model", default=BASE_MODEL)
    ap.add_argument("--adapter-path", default=str(ADAPTER_DIR))
    ap.add_argument("--parquet", type=Path, default=ML_RAW_PARQUET)
    ap.add_argument("--max-tokens", type=int, default=400)
    ap.add_argument("--no-adapter", action="store_true",
                    help="run base model without LoRA weights (use before finetune)")
    args = ap.parse_args()

    row = _load_row(args.ad_id, args.parquet)
    payload = row_to_payload(row)

    with ShapClient() as client:
        resp = client.explain(payload)

    user_msg = _user_message(payload, resp)
    target = render_explanation(resp)

    print("=== TEMPLATE TARGET ===")
    print(target)
    print()

    prompt = json.dumps({
        "system": SYSTEM_PROMPT,
        "user": user_msg,
    }, ensure_ascii=False)

    cmd = [
        sys.executable, "-m", "mlx_lm.generate",
        "--model", args.model,
        "--prompt", prompt,
        "--max-tokens", str(args.max_tokens),
    ]
    if not args.no_adapter and Path(args.adapter_path).exists():
        cmd += ["--adapter-path", args.adapter_path]

    print("=== MODEL OUTPUT ===")
    raise SystemExit(subprocess.call(cmd))


if __name__ == "__main__":
    main()
