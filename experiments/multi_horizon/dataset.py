"""
Phase 2: Multi-Horizon Dataset Builder.
Constructs aligned [N, 96, 5] inputs and [N, 7] multi-horizon targets for:
  1h (t+4), 4h (t+16), 8h (t+32), 12h (t+48), 15h (t+60), 24h (t+96), 48h (t+192).
Uses strictly training-only scalers from models/feature_scaler.pkl & models/target_scaler.pkl.
"""

import pickle
from pathlib import Path
from typing import Dict, List, Tuple
import numpy as np
import pandas as pd

from src.preprocessing import (
    COMMON_FEATURES,
    TARGET_VARIABLE,
    WINDOW_SIZE,
    load_raw_dataset,
    split_chronological,
)

HORIZONS: List[Tuple[str, int]] = [
    ("1h", 4),
    ("4h", 16),
    ("8h", 32),
    ("12h", 48),
    ("15h", 60),
    ("24h", 96),
    ("48h", 192),
]

MAX_HORIZON_STEPS = 192


def build_multi_horizon_windows(
    df: pd.DataFrame,
    feature_scaler,
    target_scaler,
    window_size: int = WINDOW_SIZE,
    horizons: List[Tuple[str, int]] = HORIZONS,
    max_gap_minutes: float = 30.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Creates contiguous sliding windows where ALL horizon targets (up to 48h = 192 steps)
    exist at their exact physical timestamps without bridging sensor outages.
    """
    df_clean = df.sort_values("timestamp").reset_index(drop=True)
    features_df = df_clean[COMMON_FEATURES].copy().ffill().bfill()
    scaled_features = feature_scaler.transform(features_df).astype(np.float32)

    target_vals = df_clean[TARGET_VARIABLE].copy().ffill().bfill().values
    scaled_targets = target_scaler.transform(target_vals.reshape(-1, 1)).flatten().astype(np.float32)

    timestamps = df_clean["timestamp"].values
    deltas = np.diff(timestamps) / np.timedelta64(1, "m")
    gap_indices = np.where(deltas > max_gap_minutes)[0]

    segment_starts = [0] + (gap_indices + 1).tolist()
    segment_ends = gap_indices.tolist() + [len(df_clean) - 1]

    horizon_steps = [h for _, h in horizons]
    expected_deltas = [np.timedelta64(h * 15, "m") for h in horizon_steps]
    max_h = max(horizon_steps)
    total_span = window_size + max_h - 1

    X_list = []
    Y_list = []

    for seg_start, seg_end in zip(segment_starts, segment_ends):
        seg_len = seg_end - seg_start + 1
        if seg_len < window_size + max_h:
            continue

        for i in range(seg_start, seg_end - total_span + 1):
            t_end_idx = i + window_size - 1
            t_end = timestamps[t_end_idx]

            # Fast check on max horizon first, then verify all 7 exact timestamps
            if (timestamps[t_end_idx + max_h] - t_end) != expected_deltas[-1]:
                continue

            valid_all = True
            for h_step, exp_d in zip(horizon_steps[:-1], expected_deltas[:-1]):
                if (timestamps[t_end_idx + h_step] - t_end) != exp_d:
                    valid_all = False
                    break
            if not valid_all:
                continue

            X_list.append(scaled_features[i : i + window_size])
            Y_list.append([scaled_targets[t_end_idx + h_step] for h_step in horizon_steps])

    if not X_list:
        return (
            np.empty((0, window_size, len(COMMON_FEATURES)), dtype=np.float32),
            np.empty((0, len(horizons)), dtype=np.float32),
        )

    return np.array(X_list, dtype=np.float32), np.array(Y_list, dtype=np.float32)


def load_or_build_multi_horizon_splits(
    cache_dir: Path = Path("experiments/multi_horizon/cache"),
    raw_dir: Path = Path("data/raw"),
    model_dir: Path = Path("models"),
) -> Dict[str, np.ndarray]:
    """
    Loads cached multi-horizon arrays if present, otherwise builds from data/raw/
    using the frozen training-only scalers in models/.
    """
    cache_dir.mkdir(parents=True, exist_ok=True)
    keys = ["X_train", "Y_train", "X_val", "Y_val", "X_test", "Y_test"]
    if all((cache_dir / f"{k}.npy").exists() for k in keys):
        return {k: np.load(cache_dir / f"{k}.npy") for k in keys}

    with open(model_dir / "feature_scaler.pkl", "rb") as f:
        feature_scaler = pickle.load(f)
    with open(model_dir / "target_scaler.pkl", "rb") as f:
        target_scaler = pickle.load(f)

    full_df = load_raw_dataset(raw_dir=raw_dir)
    train_df, val_df, test_df = split_chronological(full_df)

    X_train, Y_train = build_multi_horizon_windows(train_df, feature_scaler, target_scaler)
    X_val, Y_val = build_multi_horizon_windows(val_df, feature_scaler, target_scaler)
    X_test, Y_test = build_multi_horizon_windows(test_df, feature_scaler, target_scaler)

    data = {
        "X_train": X_train,
        "Y_train": Y_train,
        "X_val": X_val,
        "Y_val": Y_val,
        "X_test": X_test,
        "Y_test": Y_test,
    }
    for k, arr in data.items():
        np.save(cache_dir / f"{k}.npy", arr)

    return data
