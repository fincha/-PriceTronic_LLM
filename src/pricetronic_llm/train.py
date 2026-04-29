"""Thin wrapper around `mlx_lm.lora --train`.

Run: `uv run pricetronic-llm-train [--iters N] [--model MLX_ID]`
"""

from __future__ import annotations

import argparse
import subprocess
import sys

from .config import ADAPTER_DIR, BASE_MODEL, DATA_DIR


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=BASE_MODEL)
    ap.add_argument("--iters", type=int, default=1500)
    ap.add_argument("--batch-size", type=int, default=2)
    ap.add_argument("--lora-layers", type=int, default=16)
    ap.add_argument("--adapter-path", default=str(ADAPTER_DIR))
    ap.add_argument("--data", default=str(DATA_DIR))
    args = ap.parse_args()

    cmd = [
        sys.executable, "-m", "mlx_lm.lora",
        "--model", args.model,
        "--train",
        "--data", args.data,
        "--iters", str(args.iters),
        "--batch-size", str(args.batch_size),
        "--num-layers", str(args.lora_layers),
        "--adapter-path", args.adapter_path,
    ]
    print("[train]", " ".join(cmd))
    raise SystemExit(subprocess.call(cmd))


if __name__ == "__main__":
    main()
