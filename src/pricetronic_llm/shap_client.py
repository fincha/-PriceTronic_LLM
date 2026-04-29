"""Typed wrapper around POST /explain on the ml FastAPI."""

from __future__ import annotations

from typing import Any, Optional

import httpx
from pydantic import BaseModel

from .config import ML_API_URL


class FeatureContribution(BaseModel):
    name: str
    raw_value: Optional[str] = None
    encoded_value: Optional[float] = None
    is_categorical: bool
    shap_log: float
    shap_eur: float


class ExplainResponse(BaseModel):
    price_eur: float
    p10_eur: float
    p90_eur: float
    baseline_eur: float
    model_version: str
    contributions: list[FeatureContribution]


class ShapClient:
    """Thin sync client; uses a pooled `httpx.Client` so build_dataset can reuse it."""

    def __init__(self, base_url: str = ML_API_URL, timeout: float = 30.0) -> None:
        self._client = httpx.Client(base_url=base_url, timeout=timeout)

    def close(self) -> None:
        self._client.close()

    def __enter__(self) -> "ShapClient":
        return self

    def __exit__(self, *_exc: Any) -> None:
        self.close()

    def explain(self, payload: dict[str, Any]) -> ExplainResponse:
        r = self._client.post("/explain", json=payload)
        r.raise_for_status()
        return ExplainResponse.model_validate(r.json())
