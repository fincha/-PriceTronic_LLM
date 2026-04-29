"""Render SHAP contributions from /explain into a German price-reason paragraph.

Deterministic. No LLM here — this is the training *target* generator. Output
quality caps the eventual finetune quality, so curate the catalogues below.
"""

from __future__ import annotations

import importlib
from typing import Optional

from .config import MIN_SHAP_EUR, TOP_N_CONTRIBUTIONS
from .shap_client import ExplainResponse, FeatureContribution


_enums = importlib.import_module("pricetronic_ml.enums")
FEATURE_FLAGS: list[tuple[str, str, str, str]] = _enums.FEATURE_FLAGS
_FEATURE_LABEL_BY_COL: dict[str, str] = {
    f"feat_{name.lower()}": label for name, _col, _group, label in FEATURE_FLAGS
}


# Human-readable German labels for the most common non-flag features.
_FEATURE_LABELS_DE: dict[str, str] = {
    "mileage": "Laufleistung",
    "power": "Motorleistung",
    "cubic_capacity": "Hubraum",
    "seats": "Sitzplätze",
    "co2": "CO₂-Ausstoß",
    "age_years": "Fahrzeugalter",
    "feature_count": "Ausstattungsumfang",
    "description_length": "Anzeigentext-Länge",
    "number_of_previous_owners": "Anzahl Vorbesitzer",
    "battery_capacity": "Batteriekapazität",
    "vehicle_class": "Fahrzeugklasse",
    "category": "Kategorie",
    "fuel": "Kraftstoff",
    "gearbox": "Getriebe",
    "condition": "Zustand",
    "exterior_color": "Außenfarbe",
    "interior_color": "Innenfarbe",
    "interior_type": "Innenausstattung",
    "doors": "Türen",
    "emission_class": "Schadstoffklasse",
    "emission_sticker": "Umweltplakette",
    "energy_efficiency_class": "Energieeffizienzklasse",
    "seller_type": "Verkäufertyp",
    "seller_account_type": "Händlertyp",
    "seller_country": "Verkäuferland",
    "seller_commercial": "Gewerblicher Verkäufer",
    "four_wheel_drive": "Allradantrieb",
    "hybrid_plugin": "Plug-in-Hybrid",
    "full_service_history": "Scheckheftgepflegt",
    "non_smoker": "Nichtraucherfahrzeug",
    "damage_unrepaired": "Unrepariert beschädigt",
    "accident_damaged": "Unfallschaden",
    "roadworthy": "Fahrbereit",
    "is_taxi": "Taxi-Nutzung",
    "metallic": "Metallic-Lackierung",
    "envkv_compliant": "EnVKV-Konform",
    "usage_type": "Nutzungsart",
    "make_id": "Marke",
    "model_id": "Modell",
    "model_range": "Baureihe",
    "trim_line_short": "Ausstattungslinie",
    "vat_rate": "Mehrwertsteuersatz",
    "price_type": "Preistyp",
}


# Categorical enum values we want to spell out in German. Anything not listed
# falls back to the raw value so the model still sees signal.
_ENUM_LABELS_DE: dict[str, dict[str, str]] = {
    "fuel": {
        "PETROL": "Benzin", "DIESEL": "Diesel", "ELECTRICITY": "Elektro",
        "HYBRID": "Hybrid", "HYBRID_DIESEL": "Diesel-Hybrid",
        "LPG": "Autogas (LPG)", "CNG": "Erdgas (CNG)", "HYDROGEN": "Wasserstoff",
    },
    "gearbox": {
        "MANUAL_GEAR": "Schaltgetriebe",
        "AUTOMATIC_GEAR": "Automatik",
        "SEMIAUTOMATIC_GEAR": "Halbautomatik",
    },
    "condition": {
        "NEW": "neu", "USED": "gebraucht",
    },
    "seller_type": {
        "DEALER": "Händler", "FOR_SALE_BY_OWNER": "Privatverkäufer",
    },
}


def _eur(x: float) -> str:
    return f"{x:,.0f} €".replace(",", ".")


def _km(x: float) -> str:
    return f"{int(x):,} km".replace(",", ".")


def _signed_delta(shap_eur: float) -> str:
    return ("senkt" if shap_eur < 0 else "hebt") + f" den Preis um ca. {_eur(abs(shap_eur))}"


def _feature_label(name: str) -> str:
    if name in _FEATURE_LABELS_DE:
        return _FEATURE_LABELS_DE[name]
    if name in _FEATURE_LABEL_BY_COL:
        return _FEATURE_LABEL_BY_COL[name]
    return name


def _enum_label(feature: str, raw: Optional[str]) -> Optional[str]:
    if raw is None:
        return None
    table = _ENUM_LABELS_DE.get(feature)
    if not table:
        return raw
    return table.get(raw.upper(), raw)


def _render_numeric(c: FeatureContribution) -> str:
    label = _feature_label(c.name)
    v = c.raw_value
    if c.name == "mileage" and v is not None:
        return f"Die {label} von {_km(float(v))} {_signed_delta(c.shap_eur)}."
    if c.name == "age_years" and v is not None:
        return f"Das {label} von {int(float(v))} Jahren {_signed_delta(c.shap_eur)}."
    if c.name == "power" and v is not None:
        return f"Die {label} von {int(float(v))} kW {_signed_delta(c.shap_eur)}."
    if c.name == "cubic_capacity" and v is not None:
        return f"Der {label} von {int(float(v))} cm³ {_signed_delta(c.shap_eur)}."
    if c.name == "co2" and v is not None:
        return f"Der {label} von {int(float(v))} g/km {_signed_delta(c.shap_eur)}."
    if c.name == "battery_capacity" and v is not None:
        return f"Die {label} von {float(v):.1f} kWh {_signed_delta(c.shap_eur)}."
    if c.name == "feature_count" and v is not None:
        return f"Der {label} ({int(float(v))} Extras) {_signed_delta(c.shap_eur)}."
    if c.name == "seats" and v is not None:
        return f"{int(float(v))} {label} {_signed_delta(c.shap_eur)}."
    if v is not None:
        return f"{label} = {v} {_signed_delta(c.shap_eur)}."
    return f"{label} {_signed_delta(c.shap_eur)}."


def _render_categorical(c: FeatureContribution) -> str:
    label = _feature_label(c.name)
    human = _enum_label(c.name, c.raw_value)
    if c.name.startswith("feat_"):
        has_it = bool(c.encoded_value)
        verb = "vorhanden" if has_it else "nicht vorhanden"
        return f"Ausstattung „{label}“ {verb} — {_signed_delta(c.shap_eur)}."
    if c.name in {
        "four_wheel_drive", "hybrid_plugin", "full_service_history", "non_smoker",
        "damage_unrepaired", "accident_damaged", "roadworthy", "is_taxi",
        "metallic", "envkv_compliant", "seller_commercial",
    }:
        has_it = bool(c.encoded_value)
        verb = "ja" if has_it else "nein"
        return f"{label}: {verb} {_signed_delta(c.shap_eur)}."
    if human is not None:
        return f"{label} „{human}“ {_signed_delta(c.shap_eur)}."
    return f"{label} {_signed_delta(c.shap_eur)}."


def _render_contribution(c: FeatureContribution) -> str:
    if c.is_categorical:
        return _render_categorical(c)
    return _render_numeric(c)


def render_explanation(explain: ExplainResponse) -> str:
    """Build the German target paragraph from an ExplainResponse."""
    top = [
        c for c in explain.contributions
        if abs(c.shap_eur) >= MIN_SHAP_EUR
    ][:TOP_N_CONTRIBUTIONS]

    opener = (
        f"Das Modell schätzt den Fahrzeugpreis auf {_eur(explain.price_eur)} "
        f"(Basiswert {_eur(explain.baseline_eur)})."
    )
    bullets = [f"- {_render_contribution(c)}" for c in top]
    if not bullets:
        bullets.append("- Keine einzelnen Merkmale wirken stark auf den Preis.")

    closer = (
        f"Das 80-%-Preisintervall liegt zwischen "
        f"{_eur(explain.p10_eur)} und {_eur(explain.p90_eur)}."
    )

    return "\n".join([opener, *bullets, closer])
