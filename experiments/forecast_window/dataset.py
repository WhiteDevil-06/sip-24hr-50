"""
Phase 3: 24-Hour Trajectory Dataset Builder & Ground-Truth Window Labels.

For each contiguous 96-step input window (t-95..t) and 96-step future window (t+1..t+96):
  - X: [N, 96, 5] scaled inputs (zero future leakage)
  - Y_hourly: [N, 24] scaled SM_50cm at +1h, +2h, ..., +24h (steps 4, 8, ..., 96)
  - Y_min_raw: [N] actual minimum SM_50cm (% VWC) across all 96 future 15-min steps
  - Y_end_raw: [N] actual SM_50cm (% VWC) at t + 24h (step 96)
  - Y_first_cross_hour: [N] first future hour (0.25..24.0) where SM_50cm < 18.0%, or -1.0 if never crossed
"""

from pathlib import Path
from typing import Dict, Tuple
import numpy as np
import pandas as pd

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

HOURLY_OFFSETS = list(range(4, FORECAST_HORIZON + 1, 4))  # [4, 8, ..., 96] -> 24 points
IRRIGATION_THRESHOLD_VWC = 18.0


def build_trajectory_windows(
    df: pd.DataFrame,
    feature_scaler,
    target_scaler,
    window_size: int = WINDOW_SIZE,
    horizon: int = FORECAST_HORIZON,
    threshold_vwc: float = IRRIGATION_THRESHOLD_VWC,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Keep quarter-hour ground truth separate from the sampled hourly predictions."""
    if horizon != FORECAST_HORIZON:
        raise ValueError("Trajectory requires a 24-hour horizon")
    rows, starts = observed_windows(df, window_size, list(range(1, horizon + 1)))
    x = scaled_histories(rows, starts, window_size, feature_scaler)
    indices = starts[:, None] + window_size + np.arange(horizon)
    future = rows[TARGET_VARIABLE].to_numpy()[indices].astype(np.float32)
    labels = scaled_labels(future[:, 3::4], target_scaler)
    below = future < threshold_vwc
    first = np.where(below.any(axis=1), (below.argmax(axis=1) + 1) / 4, -1)
    return x, labels, future.min(axis=1), future[:, -1], first.astype(np.float32)


def load_or_build_trajectory_splits(
    cache_dir: Path = Path("experiments/forecast_window/cache"),
    raw_dir: Path = Path("data/raw"),
    model_dir: Path = Path("models"),
) -> Dict[str, np.ndarray]:
    cache_dir = dataset_cache_dir(cache_dir, raw_dir, model_dir, __file__)
    cache_dir.mkdir(parents=True, exist_ok=True)
    names = [
        "X_train", "Y_train",
        "X_val", "Y_val",
        "X_test", "Y_test", "Y_test_min_raw", "Y_test_end_raw", "Y_test_cross_hr",
    ]
    if all((cache_dir / f"{n}.npy").exists() for n in names):
        return {n: np.load(cache_dir / f"{n}.npy") for n in names}

    feature_scaler, target_scaler = load_scalers(model_dir)

    full_df = load_raw_dataset(raw_dir=raw_dir)
    train_df, val_df, test_df = split_chronological(full_df)

    X_tr, Y_tr, _, _, _ = build_trajectory_windows(train_df, feature_scaler, target_scaler)
    X_va, Y_va, _, _, _ = build_trajectory_windows(val_df, feature_scaler, target_scaler)
    X_te, Y_te, Y_te_min, Y_te_end, Y_te_cross = build_trajectory_windows(test_df, feature_scaler, target_scaler)

    out = {
        "X_train": X_tr,
        "Y_train": Y_tr,
        "X_val": X_va,
        "Y_val": Y_va,
        "X_test": X_te,
        "Y_test": Y_te,
        "Y_test_min_raw": Y_te_min,
        "Y_test_end_raw": Y_te_end,
        "Y_test_cross_hr": Y_te_cross,
    }
    for k, arr in out.items():
        np.save(cache_dir / f"{k}.npy", arr)
    return out
