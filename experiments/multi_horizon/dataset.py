"""
Phase 2: Multi-Horizon Dataset Builder.
Constructs aligned [N, 96, 5] inputs and [N, 7] multi-horizon targets for:
  1h (t+4), 4h (t+16), 8h (t+32), 12h (t+48), 15h (t+60), 24h (t+96), 48h (t+192).
Uses strictly training-only scalers from models/scaler_metadata.json.
"""

from pathlib import Path
from typing import Dict, List, Tuple
import numpy as np
import pandas as pd

from src.preprocessing import (
    dataset_cache_dir,
    load_scalers,
    observed_windows,
    scaled_histories,
    scaled_labels,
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
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Creates contiguous sliding windows where ALL horizon targets (up to 48h = 192 steps)
    exist at their exact physical timestamps without bridging sensor outages.
    """
    steps = [h for _, h in horizons]
    rows, starts = observed_windows(df, window_size, steps)
    x = scaled_histories(rows, starts, window_size, feature_scaler)
    indices = starts[:, None] + window_size - 1 + np.array(steps)
    labels = rows[TARGET_VARIABLE].to_numpy()[indices]
    return x, scaled_labels(labels, target_scaler)


def load_or_build_multi_horizon_splits(
    cache_dir: Path = Path("experiments/multi_horizon/cache"),
    raw_dir: Path = Path("data/raw"),
    model_dir: Path = Path("models"),
) -> Dict[str, np.ndarray]:
    """
    Loads cached multi-horizon arrays if present, otherwise builds from data/raw/
    using the frozen training-only scalers in models/.
    """
    cache_dir = dataset_cache_dir(cache_dir, raw_dir, model_dir, __file__)
    cache_dir.mkdir(parents=True, exist_ok=True)
    keys = ["X_train", "Y_train", "X_val", "Y_val", "X_test", "Y_test"]
    if all((cache_dir / f"{k}.npy").exists() for k in keys):
        return {k: np.load(cache_dir / f"{k}.npy") for k in keys}

    feature_scaler, target_scaler = load_scalers(model_dir)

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
