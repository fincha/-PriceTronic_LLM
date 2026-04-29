# PriceTronic_LLM

Local LLM that turns LightGBM SHAP contributions into a German price-reason
paragraph for a used-car listing. Runs fully on-device via
[MLX-LM](https://github.com/ml-explore/mlx-lm) on Apple Silicon.

```
ads.parquet (from pricetronic-extract)
    │
    ▼
build_dataset ──POST /explain──▶ ml FastAPI :8000
    │                              (SHAP contributions in EUR)
    │
    ▼
target_templates → DE sentences
    │
    ▼
data/{train,valid,test}.jsonl  (chat format)
    │
    ▼
mlx_lm.lora  ─────▶  artifacts/adapters  (+ optional mlx_lm.fuse → artifacts/merged)
                                          │
                                          ▼
                              mlx_lm.server :8001
                                          ▲
                                          │
                    PriceTronic_App server/api/cars/.../reason.get.ts
```

## Prerequisites

- `PriceTronic_Data` running (`docker compose up -d` + `./import.sh`).
- ml FastAPI up on `:8000` with trained boosters (`pricetronic-extract` + `pricetronic-train`).
- `ml/data/raw/ads.parquet` present (produced by `pricetronic-extract`).
- macOS with Apple Silicon (M-series).

## Quick start

```bash
cd PriceTronic_LLM
uv sync

# 1. Build JSONL (hits ml /explain live)
uv run pricetronic-llm-build --limit 50000

# 2. LoRA finetune
uv run pricetronic-llm-train --iters 1500

# 3. Sanity-check one car
uv run pricetronic-llm-infer --ad-id <mobile_ad_id>

# 4. Serve (OpenAI-format HTTP wire schema, no external calls)
uv run pricetronic-llm-serve --port 8001
```

## Scope

- Mobile.de listings only. The LightGBM model is not trained on `data_coches_*`;
  the Nuxt proxy rejects non-mobile sources.
- Single-turn: `{car, prediction, SHAP} → explanation paragraph`.
  Not a chatbot.
- Target text is templated from SHAP then smoothed by the LLM. Quality ceiling
  is driven by `src/pricetronic_llm/target_templates.py` — curate it before
  scaling past the initial 50k-row run.
