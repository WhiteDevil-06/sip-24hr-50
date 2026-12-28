"""
Phase 2: Preprocessing Pipeline & Sliding Window Generator
Soil Moisture Prediction for Smart Irrigation
Target: SM_50cm at t + 96 steps (24 hours ahead)
Window Size: past 96 steps (24 hours of history)
Resolution: 15-minute intervals (Delta t = 15 min)

Rules Enforced:
1. Strict chronological partition (Train: 2016-2022 excl. 2021; Val: 2023; Test: 2024-2025).
2. Scalers fit EXCLUSIVELY on training data to prevent lookahead data leakage.
3. Scalers serialized to pickle and JSON format for downstream serving (Rahul / Phase 6).
4. No artificial interpolation across major sensor downtime gaps.
"""

from pathlib import Path
import hashlib
import json
import logging
import pickle
from typing import Dict, List, Tuple, Optional
import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler


# Core feature definitions
COMMON_FEATURES = [
    "SM_50cm",        # Target variable (autoregressive input)
    "SM_5cm",         # Surface moisture (infiltration lead indicator)
    "Temp_50cm",      # Deep root zone temperature
    "Temp_5cm",       # Surface temperature (evaporative driver)
    "Precipitation",  # Rainfall depth per 15 min
]

TARGET_VARIABLE = "SM_50cm"
WINDOW_SIZE = 96      # 24 hours of historical inputs (96 * 15 min)
FORECAST_HORIZON = 96 # 24 hours into future (t + 96)


def load_raw_dataset(
    raw_dir: Path = Path("data/raw"),
    years: Optional[List[int]] = None,
    exclude_years: Optional[List[int]] = None,
) -> pd.DataFrame:
    """
    Loads and standardizes annual CSV files from data/raw/.
    Handles string 'NaN', parses timestamps, validates chronological ordering,
    and removes duplicate timestamps.
    """
    if years is None:
        years = list(range(2016, 2026))
    if exclude_years is None:
        exclude_years = [2021] # Exclude 2021 hardware transition year per Phase 1 audit

    active_years = [y for y in years if y not in exclude_years]
    frames = []

    for yr in sorted(active_years):
        file_path = raw_dir / f"{yr}_V1.csv"
        if not file_path.is_file():
            raise FileNotFoundError(f"Required dataset year missing: {file_path}")

        df = pd.read_csv(file_path, na_values=["NaN", "NA", "", "E36", "E6"])
        df["timestamp"] = pd.to_datetime(df["timestamp"])
        df = df.sort_values("timestamp").reset_index(drop=True)
        
        # Deduplicate timestamps if any
        df = df.drop_duplicates(subset=["timestamp"], keep="first")
        frames.append(df)

    if not frames:
        raise FileNotFoundError(f"No valid dataset CSV files found in {raw_dir}")

    full_df = pd.concat(frames, ignore_index=True)
    full_df = full_df.sort_values("timestamp").reset_index(drop=True)
    return full_df


def split_chronological(
    df: pd.DataFrame,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Partitions dataset chronologically according to the approved Phase 1 gate:
      - Training Set:   Jan 1, 2016 - Dec 31, 2022 (excluding 2021 transition year)
      - Validation Set: Jan 1, 2023 - Dec 31, 2023
      - Test Set:       Jan 1, 2024 - Jun 30, 2025
    """
    train_mask = (df["timestamp"] < "2023-01-01") & (df["timestamp"].dt.year != 2021)
    val_mask = (df["timestamp"] >= "2023-01-01") & (df["timestamp"] < "2024-01-01")
    test_mask = (df["timestamp"] >= "2024-01-01") & (df["timestamp"] < "2025-07-01")

    train_df = df[train_mask].copy().reset_index(drop=True)
    val_df = df[val_mask].copy().reset_index(drop=True)
    test_df = df[test_mask].copy().reset_index(drop=True)

    return train_df, val_df, test_df


def dataset_cache_dir(cache: Path, raw: Path, models: Path, builder: str) -> Path:
    """Invalidate derived arrays when observations, scaler or window logic changes."""
    key = hashlib.sha256()
    for path in [Path(builder), Path(__file__), models / "scaler_metadata.json",
                 *(raw / f"{year}_V1.csv" for year in range(2016, 2026) if year != 2021)]:
        key.update(hashlib.sha256(path.read_bytes()).digest())
    return cache / key.hexdigest()[:20]


def load_scalers(directory: Path = Path("models")) -> tuple[MinMaxScaler, MinMaxScaler]:
    """Restore the fitted MinMax transforms from numeric JSON without executing pickle."""
    meta = json.loads((directory / "scaler_metadata.json").read_text(encoding="utf-8"))

    def restore(low, high, scale, offset):
        scaler = MinMaxScaler()
        scaler.data_min_ = np.asarray(low, dtype=float)
        scaler.data_max_ = np.asarray(high, dtype=float)
        scaler.data_range_ = scaler.data_max_ - scaler.data_min_
        scaler.scale_ = np.asarray(scale, dtype=float)
        scaler.min_ = np.asarray(offset, dtype=float)
        scaler.n_features_in_ = len(low)
        if (not np.isfinite(scaler.scale_).all() or (scaler.scale_ <= 0).any()
                or not np.isfinite(scaler.min_).all()):
            raise ValueError("Invalid scaler metadata")
        return scaler

    return (
        restore(meta["features_min"], meta["features_max"],
                meta["features_scale"], meta["features_min_offset"]),
        restore([meta["target_min"]], [meta["target_max"]],
                [meta["target_scale"]], [meta["target_min_offset"]]),
    )


def observed_windows(
    df: pd.DataFrame, window: int, offsets: list[int], features: list[str] = COMMON_FEATURES,
    target: str = TARGET_VARIABLE, *, future_rain: bool = False,
) -> tuple[pd.DataFrame, np.ndarray]:
    """Return sorted rows and eligible starts. Never fill rainfall, inputs or labels.

    Each span must have exact quarter-hour cadence. Require observations only
    where consumed, so ordinary forecasts do not depend on future weather.
    """
    if window < 1 or not offsets or min(offsets) < 1:
        raise ValueError("Window and forecast offsets must be positive")
    rows = df.sort_values("timestamp").reset_index(drop=True)
    span = window + max(offsets)
    starts = np.arange(max(0, len(rows) - span + 1))
    end = starts + window - 1

    # Prefix sums test entire ranges without materializing every candidate tensor.
    def counts(invalid):
        return np.r_[0, np.cumsum(invalid)]

    gap = counts(np.diff(rows.timestamp.values) != np.timedelta64(15, "m"))
    valid = gap[starts + span - 1] == gap[starts]
    missing = counts(~np.isfinite(rows[features].to_numpy()).all(axis=1))
    valid &= missing[end + 1] == missing[starts]
    observed = np.isfinite(rows[target].to_numpy())
    for offset in offsets:
        valid &= observed[end + offset]
    if future_rain:
        rain = counts(~np.isfinite(rows["Precipitation"].to_numpy()))
        valid &= rain[starts + span] == rain[end + 1]
    logging.getLogger(__name__).info(
        "Kept %d of %d windows with exact cadence and complete observations",
        valid.sum(), len(starts),
    )
    return rows, starts[valid]


def scaled_histories(rows, starts, window, scaler, features=COMMON_FEATURES):
    """Gather only eligible histories as [batch, time, features]."""
    raw = rows[features].to_numpy(dtype=float, copy=True)
    if scaler is not None and len(raw):
        finite = np.isfinite(raw).all(axis=1)
        if finite.any():
            values = rows.loc[finite, features] if hasattr(scaler, "feature_names_in_") else raw[finite]
            raw[finite] = scaler.transform(values)
    if len(raw) < window:
        return np.empty((0, window, len(features)), dtype=np.float32)
    view = np.lib.stride_tricks.sliding_window_view(raw.astype(np.float32), window, axis=0)
    return view.transpose(0, 2, 1)[starts]


def scaled_labels(raw: np.ndarray, scaler: MinMaxScaler) -> np.ndarray:
    """Scale observed labels in one pass, preserving their original shape."""
    if not raw.size:
        return raw.astype(np.float32)
    values = raw.reshape(-1, 1)
    if hasattr(scaler, "feature_names_in_"):
        values = pd.DataFrame(values, columns=scaler.feature_names_in_)
    return scaler.transform(values).reshape(raw.shape).astype(np.float32)


class PreprocessingPipeline:
    """
    Manages normalization scalers, serialization, and gap-aware sliding window extraction.
    """

    def __init__(
        self,
        feature_cols: Optional[List[str]] = None,
        target_col: str = TARGET_VARIABLE,
        window_size: int = WINDOW_SIZE,
        horizon: int = FORECAST_HORIZON,
    ):
        self.feature_cols = feature_cols or COMMON_FEATURES
        self.target_col = target_col
        self.window_size = window_size
        self.horizon = horizon

        self.feature_scaler: Optional[MinMaxScaler] = None
        self.target_scaler: Optional[MinMaxScaler] = None
        self.fitted: bool = False

    def fit_scalers(self, train_df: pd.DataFrame) -> "PreprocessingPipeline":
        """
        Fits MinMax scalers strictly on training data.
        Guarantees zero data leakage from validation or test partitions.
        """
        # Ensure target is present in feature_cols
        if self.target_col not in self.feature_cols:
            raise ValueError(f"Target column '{self.target_col}' must be included in features.")

        # MinMaxScaler ignores missing entries independently for each feature.
        values = train_df[self.feature_cols].to_numpy(dtype=float)
        if not np.isfinite(values).any(axis=0).all():
            raise ValueError("Every training feature needs a finite observation")
        self.feature_scaler = MinMaxScaler().fit(values)
        self.target_scaler = MinMaxScaler().fit(train_df[[self.target_col]].to_numpy())

        self.fitted = True
        return self

    def save_artifacts(self, output_dir: Path = Path("models")) -> None:
        """
        Serializes fitted scalers as:
        1. Pickle objects (for Python ML pipelines).
        2. Clean JSON metadata (for Rahul's FastAPI service / Phase 6).
        """
        if not self.fitted:
            raise RuntimeError("Cannot save un-fitted preprocessing scalers.")

        output_dir.mkdir(parents=True, exist_ok=True)

        # 1. Save pickle
        with open(output_dir / "feature_scaler.pkl", "wb") as f:
            pickle.dump(self.feature_scaler, f)
        with open(output_dir / "target_scaler.pkl", "wb") as f:
            pickle.dump(self.target_scaler, f)

        # 2. Save JSON metadata (scale factors and min values for pure math calculation)
        metadata = {
            "feature_cols": self.feature_cols,
            "target_col": self.target_col,
            "window_size": self.window_size,
            "horizon": self.horizon,
            "features_min": self.feature_scaler.data_min_.tolist(),
            "features_max": self.feature_scaler.data_max_.tolist(),
            "features_scale": self.feature_scaler.scale_.tolist(),
            "features_min_offset": self.feature_scaler.min_.tolist(),
            "target_min": float(self.target_scaler.data_min_[0]),
            "target_max": float(self.target_scaler.data_max_[0]),
            "target_scale": float(self.target_scaler.scale_[0]),
            "target_min_offset": float(self.target_scaler.min_[0]),
        }

        with open(output_dir / "scaler_metadata.json", "w", encoding="utf-8") as f:
            json.dump(metadata, f, indent=2)

    def load_artifacts(self, input_dir: Path = Path("models")) -> "PreprocessingPipeline":
        """
        Reloads serialized scalers from disk.
        """
        self.feature_scaler, self.target_scaler = load_scalers(input_dir)
        meta = json.loads((input_dir / "scaler_metadata.json").read_text(encoding="utf-8"))
        self.feature_cols = meta["feature_cols"]
        self.target_col = meta["target_col"]
        self.window_size = meta["window_size"]
        self.horizon = meta["horizon"]
        self.fitted = True
        return self

    def create_sliding_windows(
        self,
        df: pd.DataFrame,
        apply_scaling: bool = True,
    ) -> Tuple[np.ndarray, np.ndarray, pd.DataFrame]:
        """
        Constructs 3D input tensors and 1D target vectors for LSTM.
        Guarantees that no sequence crosses a multi-hour gap or missing period.

        Returns:
            X: np.ndarray of shape [N, window_size, len(feature_cols)]
            y: np.ndarray of shape [N] (scaled or unscaled target at t + horizon)
            metadata_df: DataFrame containing exact input_start, input_end, and target timestamps.
        """
        if not self.fitted and apply_scaling:
            raise RuntimeError("Must fit scalers before creating scaled windows.")

        # Sort chronologically
        rows, starts = observed_windows(
            df, self.window_size, [self.horizon], self.feature_cols, self.target_col,
        )
        ends = starts + self.window_size - 1
        targets = ends + self.horizon
        raw = rows[self.target_col].to_numpy()[targets]
        x = scaled_histories(rows, starts, self.window_size,
                             self.feature_scaler if apply_scaling else None, self.feature_cols)
        y = scaled_labels(raw, self.target_scaler) if apply_scaling else raw.astype(np.float32)
        times = rows.timestamp.to_numpy()
        metadata = pd.DataFrame({
            "input_start": times[starts], "input_end": times[ends],
            "target_time": times[targets], "target_raw": raw,
        })
        return x, y, metadata
