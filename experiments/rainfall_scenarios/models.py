"""
Phase 4: Future-Rainfall-Conditioned 24-Hour Trajectory Dataset & Model.

Conditioning inputs:
  - x_hist: [batch, 96, 5] historical sensor observations (zero target leakage)
  - future_rain_24h: [batch, 24] hourly rainfall assumption (scaled mm/hour or normalized)
Output:
  - y_traj: [batch, 24] predicted SM_50cm at +1h..+24h conditioned on assumed future rainfall.
"""

from pathlib import Path
from typing import Dict, List, Tuple
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from src.preprocessing import (
    dataset_cache_dir,
    load_scalers,
    observed_windows,
    scaled_histories,
    scaled_labels,
    FORECAST_HORIZON,
    TARGET_VARIABLE,
    WINDOW_SIZE,
    load_raw_dataset,
    split_chronological,
)

HOURLY_OFFSETS = list(range(4, FORECAST_HORIZON + 1, 4))  # 24 hourly steps


class SoilMoistureRainConditionedGRU(nn.Module):
    """
    Encodes 96-step historical window via 2-layer GRU and fuses with 24-hour
    future rainfall covariate vector to produce conditional 24-step SM_50cm trajectory.
    """

    def __init__(
        self,
        input_size: int = 5,
        hidden_size: int = 64,
        num_layers: int = 2,
        dropout: float = 0.2,
        num_steps: int = 24,
    ):
        super().__init__()
        self.gru = nn.GRU(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.fusion_head = nn.Sequential(
            nn.Linear(hidden_size + num_steps, 48),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(48, num_steps),
        )

    def forward(self, x_hist: torch.Tensor, future_rain: torch.Tensor) -> torch.Tensor:
        out, _ = self.gru(x_hist)
        h_last = out[:, -1, :]  # [batch, hidden_size]
        fused = torch.cat([h_last, future_rain], dim=-1)  # [batch, hidden_size + 24]
        return self.fusion_head(fused)  # [batch, 24]


def build_rain_scenario_vector(total_rain_mm: float, rain_max_hourly_mm: float = 40.0) -> np.ndarray:
    """
    Constructs a normalized 24-hour future rainfall vector [24] for a scenario.
    Distributes rainfall realistically across hours +4..+11 (frontal storm window)
    if total_rain_mm > 0, or all zeros if total_rain_mm == 0.
    """
    vec = np.zeros(24, dtype=np.float32)
    if total_rain_mm > 0.0:
        # Concentrates rainfall across hours 4..11 (8-hour storm window)
        weights = np.array([0.05, 0.10, 0.15, 0.25, 0.20, 0.12, 0.08, 0.05], dtype=np.float32)
        vec[3:11] = (total_rain_mm * weights) / rain_max_hourly_mm
    return vec


def build_conditioned_windows(
    df: pd.DataFrame,
    feature_scaler,
    target_scaler,
    rain_max_hourly_mm: float = 40.0,
    window_size: int = WINDOW_SIZE,
    horizon: int = FORECAST_HORIZON,
    *, return_totals: bool = False,
) -> tuple[np.ndarray, ...]:
    """Use observed rainfall only. Preserve physical totals for event selection."""
    if horizon != FORECAST_HORIZON:
        raise ValueError("Rain scenarios require a 24-hour horizon")
    rows, starts = observed_windows(df, window_size, HOURLY_OFFSETS, future_rain=True)
    x = scaled_histories(rows, starts, window_size, feature_scaler)
    indices = starts[:, None] + window_size + np.arange(horizon)
    labels = scaled_labels(rows[TARGET_VARIABLE].to_numpy()[indices[:, 3::4]], target_scaler)
    rain = rows["Precipitation"].to_numpy(dtype=np.float64)[indices]
    hourly = rain.reshape(len(starts), 24, 4).sum(axis=2)
    normalized = np.clip(hourly / rain_max_hourly_mm, 0.0, 2.0).astype(np.float32)
    if return_totals:
        return x, normalized, labels, rain.sum(axis=1)
    return x, normalized, labels


def load_or_build_conditioned_splits(
    cache_dir: Path = Path("experiments/rainfall_scenarios/cache"),
    raw_dir: Path = Path("data/raw"),
    model_dir: Path = Path("models"),
) -> Dict[str, np.ndarray]:
    cache_dir = dataset_cache_dir(cache_dir, raw_dir, model_dir, __file__)
    cache_dir.mkdir(parents=True, exist_ok=True)
    keys = ["X_train", "R_train", "Y_train", "X_val", "R_val", "Y_val", "X_test", "R_test", "Y_test", "rain_test_mm"]
    if all((cache_dir / f"{k}.npy").exists() for k in keys):
        return {k: np.load(cache_dir / f"{k}.npy") for k in keys}

    feature_scaler, target_scaler = load_scalers(model_dir)

    full_df = load_raw_dataset(raw_dir=raw_dir)
    train_df, val_df, test_df = split_chronological(full_df)

    X_tr, R_tr, Y_tr = build_conditioned_windows(train_df, feature_scaler, target_scaler)
    X_va, R_va, Y_va = build_conditioned_windows(val_df, feature_scaler, target_scaler)
    X_te, R_te, Y_te, totals = build_conditioned_windows(
        test_df, feature_scaler, target_scaler, return_totals=True,
    )

    out = {
        "X_train": X_tr, "R_train": R_tr, "Y_train": Y_tr,
        "X_val": X_va, "R_val": R_va, "Y_val": Y_va,
        "X_test": X_te, "R_test": R_te, "Y_test": Y_te, "rain_test_mm": totals,
    }
    for k, arr in out.items():
        np.save(cache_dir / f"{k}.npy", arr)
    return out
