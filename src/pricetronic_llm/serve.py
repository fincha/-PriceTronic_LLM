"""Wrap `mlx_lm.server` so port/adapter defaults live in one place.

    uv run pricetronic-llm-serve [--port 8001] [--adapter-path ...]

Wire format = OpenAI chat-completions HTTP schema. No external API calls;
mlx_lm runs the model locally on Metal.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

from .config import ADAPTER_DIR, BASE_MODEL, LLM_API_PORT, MERGED_DIR


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=None,
                    help=f"override model path (default: {MERGED_DIR} if exists, else {BASE_MODEL})")
    ap.add_argument("--adapter-path", default=None,
                    help=f"LoRA adapter dir (default: {ADAPTER_DIR} if exists and no merged model)")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=LLM_API_PORT)
    args = ap.parse_args()

    if args.model:
        model = args.model
        adapter = args.adapter_path
    elif MERGED_DIR.exists() and any(MERGED_DIR.iterdir()):
        model = str(MERGED_DIR)
        adapter = None
    else:
        model = BASE_MODEL
        adapter = args.adapter_path or (str(ADAPTER_DIR) if Path(ADAPTER_DIR).exists() else None)

    cmd = [
        sys.executable, "-m", "mlx_lm.server",
        "--model", model,
        "--host", args.host,
        "--port", str(args.port),
    ]
    if adapter:
        cmd += ["--adapter-path", adapter]

    print("[serve]", " ".join(cmd))
    raise SystemExit(subprocess.call(cmd))


if __name__ == "__main__":
    main()
