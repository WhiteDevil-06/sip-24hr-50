"""
Phase 6 — Physical Configuration & Model Compatibility Validator.

The deployed SoilCast models are trained strictly on the IISc Berambadi 5-feature,
15-minute resolution sensor arrangement targeting SM_50cm.
Unsupported depths, missing channels, mismatched units, or different sampling intervals
must be rejected with clear explanations rather than passed silently to the neural network.
"""

from typing import Dict, List, Optional


SUPPORTED_CONFIG_ID = "iisc-berambadi-5feat-15min"

ADAPTATION_GUIDANCE = (
    "Different physical sensor installations (alternate depths such as 30 cm, missing channels, "
    "different moisture units such as m3/m3 or kPa tension, or different sampling intervals such "
    "as 30/60 minutes) require dataset re-alignment, refitting normalization scalers on the "
    "new training split, and retraining or fine-tuning the forecasting model."
)

SUPPORTED_SENSORS: List[dict] = [
    {
        "feature": "SM_50cm",
        "role": "Root-zone soil moisture (target + autoregressive input)",
        "depth_cm": 50,
        "unit": "% VWC",
    },
    {
        "feature": "SM_5cm",
        "role": "Near-surface soil moisture (infiltration lead indicator)",
        "depth_cm": 5,
        "unit": "% VWC",
    },
    {
        "feature": "Temp_50cm",
        "role": "Root-zone soil temperature",
        "depth_cm": 50,
        "unit": "degC",
    },
    {
        "feature": "Temp_5cm",
        "role": "Near-surface soil temperature (evaporative driver)",
        "depth_cm": 5,
        "unit": "degC",
    },
    {
        "feature": "Precipitation",
        "role": "Surface rainfall depth per 15-min interval",
        "depth_cm": 0,
        "unit": "mm/15min",
    },
]

SUPPORTED_CONFIG_SPEC: dict = {
    "config_id": SUPPORTED_CONFIG_ID,
    "name": "IISc Berambadi 5-Sensor Profile (50 cm Root Zone, 15-min)",
    "compatible": True,
    "sampling_interval_minutes": 15,
    "window_steps": 96,
    "sensors": SUPPORTED_SENSORS,
    "notes": "Exact configuration used to fit training-only MinMax scalers and train SoilMoistureLSTM / GRU / XGBoost.",
}

REFERENCE_UNSUPPORTED_CONFIGS: List[dict] = [
    {
        "config_id": "shallow-30cm-hourly",
        "name": "Unsupported: Shallow 30 cm Station (Hourly)",
        "compatible": False,
        "sampling_interval_minutes": 60,
        "window_steps": 24,
        "sensors": [
            {"feature": "SM_30cm", "role": "Shallow root moisture", "depth_cm": 30, "unit": "% VWC"},
            {"feature": "Temp_30cm", "role": "Shallow soil temperature", "depth_cm": 30, "unit": "degC"},
            {"feature": "Precipitation", "role": "Hourly rainfall", "depth_cm": 0, "unit": "mm/60min"},
        ],
        "notes": "Incompatible depth (30 cm instead of 50 cm), missing 5 cm & 50 cm sensors, and 60-min cadence.",
    },
    {
        "config_id": "raw-ratio-units-15min",
        "name": "Unsupported: Volumetric Fraction Units (m3/m3)",
        "compatible": False,
        "sampling_interval_minutes": 15,
        "window_steps": 96,
        "sensors": [
            {"feature": "SM_50cm", "role": "Root-zone soil moisture", "depth_cm": 50, "unit": "m3/m3"},
            {"feature": "SM_5cm", "role": "Surface soil moisture", "depth_cm": 5, "unit": "m3/m3"},
            {"feature": "Temp_50cm", "role": "Root-zone soil temperature", "depth_cm": 50, "unit": "degC"},
            {"feature": "Temp_5cm", "role": "Surface soil temperature", "depth_cm": 5, "unit": "degC"},
            {"feature": "Precipitation", "role": "Rainfall", "depth_cm": 0, "unit": "mm/15min"},
        ],
        "notes": "Moisture reported in fractional m3/m3 (0.0-0.55) instead of % VWC (0-55%); would silently corrupt scaling.",
    },
]


def validate_physical_configuration(
    config_id: Optional[str] = None,
    sampling_interval_minutes: Optional[int] = None,
    window_steps: Optional[int] = None,
    sensors: Optional[List[dict]] = None,
) -> dict:
    """
    Validates whether a requested physical sensor configuration matches the
    trained SoilCast model contract.
    """
    issues: List[str] = []
    if config_id is None and (sensors is None or sampling_interval_minutes is None or window_steps is None):
        issues.append("Provide a known profile ID or the complete sensors, cadence and window length.")

    if config_id is not None and config_id != SUPPORTED_CONFIG_ID:
        preset = next((c for c in REFERENCE_UNSUPPORTED_CONFIGS if c["config_id"] == config_id), None)
        if preset is None:
            issues.append(
                f"Unknown or unsupported config_id '{config_id}'. Only '{SUPPORTED_CONFIG_ID}' is supported."
            )
            return {
                "compatible": False,
                "config_id": config_id,
                "issues": issues,
                "explanation": "; ".join(issues),
                "adaptation_guidance": ADAPTATION_GUIDANCE,
            }
        sampling_interval_minutes = preset["sampling_interval_minutes"]
        window_steps = preset["window_steps"]
        sensors = preset["sensors"]

    if sampling_interval_minutes is not None and sampling_interval_minutes != 15:
        issues.append(
            f"Unsupported sampling interval: {sampling_interval_minutes} min (expected 15 min)."
        )

    if window_steps is not None and window_steps != 96:
        issues.append(
            f"Unsupported sequence length: {window_steps} steps (expected 96 steps = 24h at 15-min cadence)."
        )

    if sensors is not None:
        expected_map: Dict[str, dict] = {s["feature"]: s for s in SUPPORTED_SENSORS}
        provided_map: Dict[str, dict] = {s["feature"]: s for s in sensors}

        if len(provided_map) != len(sensors):
            issues.append("Sensor features must be unique.")
        missing = [f for f in expected_map if f not in provided_map]
        extra = [f for f in provided_map if f not in expected_map]
        if missing:
            issues.append(f"Missing required sensor features: {missing}.")
        if extra:
            issues.append(f"Unsupported sensor features: {extra}.")

        for feat, exp in expected_map.items():
            if feat in provided_map:
                prov = provided_map[feat]
                if prov.get("depth_cm") != exp["depth_cm"]:
                    issues.append(
                        f"Depth mismatch for '{feat}': got {prov.get('depth_cm')} cm, expected {exp['depth_cm']} cm."
                    )
                if prov.get("unit") != exp["unit"]:
                    issues.append(
                        f"Unit mismatch for '{feat}': got '{prov.get('unit')}', expected '{exp['unit']}'."
                    )

    compatible = len(issues) == 0
    explanation = (
        "Configuration matches the supported 5-feature, 50 cm / 5 cm, 15-minute SoilCast model contract."
        if compatible
        else "Incompatible physical configuration: " + " ".join(issues)
    )

    return {
        "compatible": compatible,
        "config_id": config_id or SUPPORTED_CONFIG_ID,
        "issues": issues,
        "explanation": explanation,
        "adaptation_guidance": ADAPTATION_GUIDANCE,
    }
