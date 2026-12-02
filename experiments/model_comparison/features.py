"""
Phase 1: Leakage-Free Lag & Hydrological Feature Engineering for XGBoost.

Converts 3D sequence tensor X of shape [N, 96, 5] into a 2D tabular feature matrix [N, D]
using ONLY historical observations within the 96-step window (t-95 ... t).
Feature order in X:
  0: SM_50cm
  1: SM_5cm
  2: Temp_50cm
  3: Temp_5cm
  4: Precipitation
"""

from typing import List, Tuple
import numpy as np


# Lags in steps back from t (index 95): 0=now, 1=15m, 4=1h, 8=2h, 16=4h, 32=8h, 48=12h, 72=18h, 95=23h45m
LAG_OFFSETS = [0, 1, 4, 8, 16, 32, 48, 72, 95]
CORE_LAG_COLS = [
    (0, "SM_50cm"),
    (1, "SM_5cm"),
    (2, "Temp_50cm"),
    (3, "Temp_5cm"),
]


def get_feature_names() -> List[str]:
    """Returns ordered list of tabular feature names for interpretability."""
    names: List[str] = []

    # 1. Multi-scale lags for moisture and temperature
    for _, col_name in CORE_LAG_COLS:
        for lag in LAG_OFFSETS:
            names.append(f"{col_name}_lag_{lag}")

    # 2. Rolling stats & trends for SM_50cm
    for win_name in ["24h", "12h", "6h"]:
        names.extend([
            f"SM_50cm_mean_{win_name}",
            f"SM_50cm_std_{win_name}",
            f"SM_50cm_min_{win_name}",
            f"SM_50cm_max_{win_name}",
        ])
    names.extend(["SM_50cm_delta_1h", "SM_50cm_delta_6h", "SM_50cm_delta_12h", "SM_50cm_delta_24h"])

    # 3. Rolling stats & trends for SM_5cm
    for win_name in ["24h", "6h"]:
        names.extend([
            f"SM_5cm_mean_{win_name}",
            f"SM_5cm_std_{win_name}",
            f"SM_5cm_min_{win_name}",
            f"SM_5cm_max_{win_name}",
        ])
    names.extend(["SM_5cm_delta_1h", "SM_5cm_delta_6h", "SM_5cm_delta_24h"])

    # 4. Temperature stats & vertical thermal gradient
    names.extend([
        "Temp_50cm_mean_24h", "Temp_50cm_min_24h", "Temp_50cm_max_24h",
        "Temp_5cm_mean_24h", "Temp_5cm_min_24h", "Temp_5cm_max_24h",
        "Temp_grad_now", "Temp_grad_mean_24h",
    ])

    # 5. Vertical moisture gradient (surface - root)
    names.extend(["SM_grad_now", "SM_grad_mean_6h", "SM_grad_mean_24h"])

    # 6. Precipitation accumulation & recency
    names.extend([
        "Precip_now",
        "Precip_sum_1h",
        "Precip_sum_6h",
        "Precip_sum_12h",
        "Precip_sum_24h",
        "Precip_max_24h",
        "Precip_steps_since_rain",
    ])
    return names


def build_xgboost_features(X: np.ndarray) -> np.ndarray:
    """
    Transform [N, 96, 5] tensor into [N, D] float32 tabular features.
    Strictly uses indices [0..95] within each window — zero future leakage.
    """
    if X.ndim != 3 or X.shape[1] != 96 or X.shape[2] != 5:
        raise ValueError(f"Expected X shape [N, 96, 5], got {X.shape}")

    cols: List[np.ndarray] = []

    # 1. Multi-scale lags
    for col_idx, _ in CORE_LAG_COLS:
        for lag in LAG_OFFSETS:
            cols.append(X[:, 95 - lag, col_idx])

    # 2. SM_50cm rolling stats & deltas
    sm50 = X[:, :, 0]
    for sl in [slice(0, 96), slice(48, 96), slice(72, 96)]:
        w = sm50[:, sl]
        cols.extend([w.mean(axis=1), w.std(axis=1), w.min(axis=1), w.max(axis=1)])
    cols.extend([
        sm50[:, 95] - sm50[:, 91],  # 1h delta
        sm50[:, 95] - sm50[:, 71],  # 6h delta
        sm50[:, 95] - sm50[:, 47],  # 12h delta
        sm50[:, 95] - sm50[:, 0],   # 24h delta
    ])

    # 3. SM_5cm rolling stats & deltas
    sm5 = X[:, :, 1]
    for sl in [slice(0, 96), slice(72, 96)]:
        w = sm5[:, sl]
        cols.extend([w.mean(axis=1), w.std(axis=1), w.min(axis=1), w.max(axis=1)])
    cols.extend([
        sm5[:, 95] - sm5[:, 91],
        sm5[:, 95] - sm5[:, 71],
        sm5[:, 95] - sm5[:, 0],
    ])

    # 4. Temperature stats & thermal gradient
    t50 = X[:, :, 2]
    t5 = X[:, :, 3]
    cols.extend([
        t50.mean(axis=1), t50.min(axis=1), t50.max(axis=1),
        t5.mean(axis=1), t5.min(axis=1), t5.max(axis=1),
        t5[:, 95] - t50[:, 95],
        (t5 - t50).mean(axis=1),
    ])

    # 5. Vertical moisture gradient
    sm_grad = sm5 - sm50
    cols.extend([
        sm_grad[:, 95],
        sm_grad[:, 72:96].mean(axis=1),
        sm_grad.mean(axis=1),
    ])

    # 6. Precipitation features
    precip = X[:, :, 4]
    cols.extend([
        precip[:, 95],
        precip[:, 92:96].sum(axis=1),
        precip[:, 72:96].sum(axis=1),
        precip[:, 48:96].sum(axis=1),
        precip.sum(axis=1),
        precip.max(axis=1),
    ])

    # Steps since last non-zero rain (normalized 0..1; 1.0 if no rain in 24h)
    rain_mask = precip > 1e-6
    has_rain = rain_mask.any(axis=1)
    # Index of last True along axis=1
    rev_idx = np.argmax(rain_mask[:, ::-1], axis=1)
    steps_since = np.where(has_rain, rev_idx / 95.0, 1.0).astype(np.float32)
    cols.append(steps_since)

    return np.column_stack(cols).astype(np.float32)
