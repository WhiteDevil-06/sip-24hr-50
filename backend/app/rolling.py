"""
Phase 5 — Rolling Window Advancement & Repeated Inference Helper.

Maintains a strict 96-step FIFO observation buffer:
  - Appends K new observations (15-min spacing validated, monotonic timestamps).
  - Drops the oldest K observations so length remains exactly 96.
  - Runs inference using the frozen model without modifying weights (no retraining).
  - Preserves prediction history for step-by-step comparison.
"""

from datetime import datetime, timedelta
from typing import Dict, List, Optional
import numpy as np
import torch

from app.inference import (
    FEATURE_COLS,
    build_irrigation_advisory,
    inverse_scale_target,
    scale_input,
)


def advance_rolling_window(
    current_timestamps: List[str],
    current_features: Dict[str, List[float]],
    new_timestamps: List[str],
    new_features: Dict[str, List[float]],
    window_size: int = 96,
) -> tuple[List[str], Dict[str, List[float]]]:
    """
    Append newly arrived observations to the 96-step rolling window and drop
    the oldest entries so the output window has exact shape (96, 5).
    """
    k = len(new_timestamps)
    if k == 0 or k > window_size:
        raise ValueError(f"new_timestamps length must be between 1 and {window_size}, got {k}")

    # Validate feature lengths match new_timestamps
    for col in FEATURE_COLS:
        if col not in new_features or len(new_features[col]) != k:
            raise ValueError(f"new_features['{col}'] must have length {k}")

    # Validate continuity between last existing timestamp and first new timestamp
    prev_last_dt = datetime.fromisoformat(current_timestamps[-1].replace("Z", "+00:00"))
    first_new_dt = datetime.fromisoformat(new_timestamps[0].replace("Z", "+00:00"))
    if (prev_last_dt.tzinfo is None) != (first_new_dt.tzinfo is None):
        raise ValueError("Use consistent timestamp offsets for rolling observations")
    gap_sec = (first_new_dt - prev_last_dt).total_seconds()
    if gap_sec != 900.0:
        raise ValueError(
            f"New observations must continue immediately at +15 min after current window end "
            f"(gap was {gap_sec:.0f}s)."
        )

    combined_ts = (current_timestamps + new_timestamps)[-window_size:]
    combined_feats = {
        col: (current_features[col] + new_features[col])[-window_size:]
        for col in FEATURE_COLS
    }
    return combined_ts, combined_feats


def generate_simulated_incoming_observations(
    last_timestamp: str,
    last_values: Dict[str, float],
    steps: int = 4,
    mode: str = "drying",
) -> tuple[List[str], Dict[str, List[float]]]:
    """
    Generates realistic simulated incoming 15-minute observations for demonstration.
    Modes: 'drying', 'rain_pulse', 'equilibrium'.
    """
    if steps < 1 or steps > 96:
        raise ValueError("steps must be between 1 and 96")

    base_dt = datetime.fromisoformat(last_timestamp.replace("Z", "+00:00"))
    ts_out: List[str] = []
    feats_out: Dict[str, List[float]] = {c: [] for c in FEATURE_COLS}

    sm50 = float(last_values["SM_50cm"])
    sm5 = float(last_values["SM_5cm"])
    t50 = float(last_values["Temp_50cm"])
    t5 = float(last_values["Temp_5cm"])

    for s in range(1, steps + 1):
        ts_out.append((base_dt + timedelta(minutes=15 * s)).isoformat())
        if mode == "rain_pulse":
            rain = 1.8 if s <= max(2, steps // 2) else 0.2
            sm5 = min(50.0, sm5 + 1.4)
            sm50 = min(48.0, sm50 + 0.12)
            t5 = max(18.0, t5 - 0.3)
        elif mode == "drying":
            rain = 0.0
            sm5 = max(4.0, sm5 - 0.25)
            sm50 = max(6.0, sm50 - 0.08)
            t5 = min(38.0, t5 + 0.15)
        else:  # equilibrium
            rain = 0.0
            sm5 = max(5.0, sm5 - 0.02)
            sm50 = max(6.0, sm50 - 0.01)

        feats_out["SM_50cm"].append(round(sm50, 3))
        feats_out["SM_5cm"].append(round(sm5, 3))
        feats_out["Temp_50cm"].append(round(t50, 3))
        feats_out["Temp_5cm"].append(round(t5, 3))
        feats_out["Precipitation"].append(round(rain, 3))

    return ts_out, feats_out


def execute_frozen_inference(
    model: torch.nn.Module,
    timestamps: List[str],
    features: Dict[str, List[float]],
    scaler_meta: dict,
    model_meta: dict,
    previous_predicted_sm: Optional[float] = None,
) -> dict:
    """
    Runs inference with frozen model weights (torch.no_grad) and returns prediction + advisory + delta.
    """
    scaled = scale_input(features, scaler_meta)
    x = torch.from_numpy(scaled)
    with torch.no_grad():
        raw_pred = model(x).item()

    pred_sm = inverse_scale_target(raw_pred, scaler_meta)
    current_sm = float(features["SM_50cm"][-1])
    last_ts = timestamps[-1]
    last_dt = datetime.fromisoformat(last_ts.replace("Z", "+00:00"))
    forecast_dt = last_dt + timedelta(hours=24)

    advisory = build_irrigation_advisory(current_sm, pred_sm, model_meta)
    delta_prev = (
        round(pred_sm - previous_predicted_sm, 6)
        if previous_predicted_sm is not None
        else None
    )

    return {
        "input_window_end": last_ts,
        "forecast_timestamp": forecast_dt.isoformat(),
        "current_sm_50cm": round(current_sm, 6),
        "predicted_sm_50cm": round(pred_sm, 6),
        "predicted_change_24h": round(pred_sm - current_sm, 6),
        "delta_from_previous_prediction": delta_prev,
        "rain_last_window_mm": round(float(sum(features["Precipitation"])), 3),
        "irrigation_advisory": advisory,
    }
