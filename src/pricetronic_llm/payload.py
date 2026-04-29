"""Convert one row of the ml extractor's `ads.parquet` back into an AdPayload dict
(the shape `POST /explain` expects).

`ads.parquet` stores the post-extract form used by the trainer: feature flags
as `feat_<lower>` 0/1 columns and `first_registration_{year,month}` split out.
Here we rehydrate them into the AdPayload contract documented in
`PriceTronic_Data/ml/src/pricetronic_ml/schemas.py`.
"""

from __future__ import annotations

import importlib
import math
from typing import Any

# Borrow the canonical feature-flag catalogue from the ml package so the two
# stay in sync automatically.
_enums = importlib.import_module("pricetronic_ml.enums")
FEATURE_FLAGS: list[tuple[str, str, str, str]] = _enums.FEATURE_FLAGS
feature_flag_column = _enums.feature_flag_column


_ADPAYLOAD_FIELDS: set[str] = {
    "make_id", "model_id", "model_range", "kba_hsn", "kba_tsn", "trim_line_short",
    "vehicle_class", "category", "condition", "usage_type", "fuel", "gearbox",
    "exterior_color", "interior_color", "interior_type", "doors", "climatisation",
    "airbag", "emission_class", "energy_efficiency_class", "wheel_formula",
    "country_version", "consumption_unit", "envkv_petrol_type", "emission_sticker",
    "driving_cab", "driving_mode", "hydraulic_installation", "speed_control",
    "daytime_running_lamps", "sliding_door_type", "headlight_type",
    "bending_lights_type", "breakdown_service", "battery_ownership",
    "trailer_coupling_type", "price_type", "vat_rate", "mileage", "power",
    "cubic_capacity", "seats", "axles", "number_of_previous_owners", "co2",
    "consumption_inner", "consumption_outer", "consumption_combined",
    "consumption_power_combined", "electric_range", "equivalent_all_electric_range",
    "battery_capacity", "wltp_emission_combined_co2", "weighted_fuel",
    "weighted_power", "consumptions_fuel_combined", "consumptions_power_combined",
    "wltp_fuel", "wltp_co2", "wltp_power", "wltp_electric_range", "dim_length",
    "dim_width", "dim_height", "load_length", "load_width", "load_height",
    "licensed_weight", "lifting_capacity", "load_capacity", "operating_hours",
    "europallet_storage_spaces", "installation_height", "lifting_height",
    "number_of_bunks", "cost_consumption", "cost_tax", "feature_count",
    "description_length", "four_wheel_drive", "hybrid_plugin",
    "full_service_history", "non_smoker", "damage_unrepaired", "accident_damaged",
    "roadworthy", "is_taxi", "metallic", "envkv_compliant", "seller_commercial",
    "seller_type", "seller_account_type", "seller_country", "seller_zipcode",
    "seller_lat", "seller_lon",
}


def _clean(v: Any) -> Any:
    if v is None:
        return None
    if isinstance(v, float) and math.isnan(v):
        return None
    return v


def row_to_payload(row: dict[str, Any]) -> dict[str, Any]:
    """Rehydrate a parquet row into the AdPayload wire shape."""
    payload: dict[str, Any] = {}

    for k in _ADPAYLOAD_FIELDS:
        v = _clean(row.get(k))
        if v is not None:
            payload[k] = v

    year = _clean(row.get("first_registration_year"))
    month = _clean(row.get("first_registration_month"))
    if year and month:
        payload["first_registration"] = f"{int(year):04d}-{int(month):02d}"
    elif year:
        payload["first_registration"] = f"{int(year):04d}-01"

    creation_year = _clean(row.get("creation_year"))
    if creation_year:
        payload["creation_date"] = f"{int(creation_year):04d}-06-15"

    selected: list[str] = []
    for name, _col, _group, _label in FEATURE_FLAGS:
        col = feature_flag_column(name)
        flag = _clean(row.get(col))
        if flag:
            selected.append(name)
    if selected:
        payload["features"] = selected

    return payload
