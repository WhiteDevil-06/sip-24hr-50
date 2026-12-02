"""
Phase 3: 24-Hour Trajectory Dataset Builder & Ground-Truth Window Labels.

For each contiguous 96-step input window (t-95..t) and 96-step future window (t+1..t+96):
  - X: [N, 96, 5] scaled inputs (zero future leakage)
  - Y_hourly: [N, 24] scaled SM_50cm at +1h, +2h, ..., +24h (steps 4, 8, ..., 96)
  - Y_min_raw: [N] actual minimum SM_50cm (% VWC) across all 96 future 15-min steps
  - Y_end_raw: [N] actual SM_50cm (% VWC) at t + 24h (step 96)
  - Y_first_cross_hour: [N] first future hour (0.25..24.0) where SM_50cm < 18.0%, or -1.0 if never crossed
"""

import pickle
from pathlib import Path
from typing import Dict, Tuple
import numpy as np
import pandas as pd

from src.preprocessing import (
    COMMON_FEATURES,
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
    max_gap_minutes: float = 30.0,
    threshold_vwc: float = IRRIGATION_THRESHOLD_VWC,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    df_clean = df.sort_values("timestamp").reset_index(drop=True)
    features_df = df_clean[COMMON_FEATURES].copy().ffill().bfill()
    scaled_features = feature_scaler.transform(features_df).astype(np.float32)

    target_raw = df_clean[TARGET_VARIABLE].copy().ffill().bfill().values.astype(np.float32)
    scaled_targets = target_scaler.transform(target_raw.reshape(-1, 1)).flatten().astype(np.float32)

    timestamps = df_clean["timestamp"].values
    deltas = np.diff(timestamps) / np.timedelta64(1, "m")
    gap_indices = np.where(deltas > max_gap_minutes)[0]

    segment_starts = [0] + (gap_indices + 1).tolist()
    segment_ends = gap_indices.tolist() + [len(df_clean) - 1]

    expected_delta = np.timedelta64(24, "h")
    total_span = window_size + horizon - 1
    hourly_idx_arr = np.array(HOURLY_OFFSETS, dtype=np.int64)

    X_list = []
    Y_hourly_list = []
    Y_min_list = []
    Y_end_list = []
    Y_cross_hr_list = []

    for seg_start, seg_end in zip(segment_starts, segment_ends):
        if (seg_end - seg_start + 1) < window_size + horizon:
            continue

        for i in range(seg_start, seg_end - total_span + 1):
            t_end_idx = i + window_size - 1
            t_target_idx = t_end_idx + horizon

            if (timestamps[t_target_idx] - timestamps[t_end_idx]) != expected_delta:
                continue

            X_list.append(scaled_features[i : i + window_size])
            Y_hourly_list.append(scaled_targets[t_end_idx + hourly_idx_arr])

            future_15m = target_raw[t_end_idx + 1 : t_target_idx + 1]
            Y_min_list.append(float(future_15m.min()))
            Y_end_list.append(float(future_15m[-1]))

            below_idx = np.where(future_15m < threshold_vwc)[0]
            if len(below_idx) > 0:
                Y_cross_hr_list.append(float((below_idx[0] + 1) * 0.25))
            else:
                Y_cross_hr_list.append(-1.0)

    if not X_list:
        return (
            np.empty((0, window_size, len(COMMON_FEATURES)), dtype=np.float32),
            np.empty((0, len(HOURLY_OFFSETS)), dtype=np.float32),
            np.empty((0,), dtype=np.float32),
            np.empty((0,), dtype=np.float32),
            np.empty((0,), dtype=np.float32),
        )

    return (
        np.array(X_list, dtype=np.float32),
        np.array(Y_hourly_list, dtype=np.float32),
        np.array(Y_min_list, dtype=np.float32),
        np.array(Y_end_list, dtype=np.float32),
        np.array(Y_cross_hr_list, dtype=np.float32),
    )


def load_or_build_trajectory_splits(
    cache_dir: Path = Path("experiments/forecast_window/cache"),
    raw_dir: Path = Path("data/raw"),
    model_dir: Path = Path("models"),
) -> Dict[str, np.ndarray]:
    cache_dir.mkdir(parents=True, exist_ok=True)
    names = [
        "X_train", "Y_train",
        "X_val", "Y_val",
        "X_test", "Y_test", "Y_test_min_raw", "Y_test_end_raw", "Y_test_cross_hr",
    ]
    if all((cache_dir / f"{n}.npy").exists() for n in names):
        return {n: np.load(cache_dir / f"{n}.npy") for n in names}

    with open(model_dir / "feature_scaler.pkl", "rb") as f:
        feature_scaler = pickle.load(f)
    with open(model_dir / "target_scaler.pkl", "rb") as f:
        target_scaler = pickle.load(f)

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
