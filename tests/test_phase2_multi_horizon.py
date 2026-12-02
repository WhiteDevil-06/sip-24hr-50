"""
Unit tests for Phase 2 Multi-Horizon Forecasting models and dataset alignment.
"""

import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import MinMaxScaler

from src.preprocessing import COMMON_FEATURES
from experiments.multi_horizon.dataset import HORIZONS, build_multi_horizon_windows
from experiments.multi_horizon.models import (
    SoilMoistureMultiHorizonGRU,
    SoilMoistureMultiHorizonLSTM,
)


def test_multi_horizon_models_output_shape():
    x = torch.randn(4, 96, 5)
    for cls in [SoilMoistureMultiHorizonLSTM, SoilMoistureMultiHorizonGRU]:
        m = cls(input_size=5, hidden_size=32, num_layers=2, dropout=0.1, num_horizons=7)
        m.eval()
        with torch.no_grad():
            out = m(x)
        assert out.shape == (4, 7)
        assert torch.isfinite(out).all()


def test_multi_horizon_window_timestamp_alignment():
    # 96 input steps + 192 max horizon steps + 2 extra rows = 290 rows at 15m
    n_rows = 290
    ts = pd.date_range("2024-01-01 00:00:00", periods=n_rows, freq="15min")
    df = pd.DataFrame({
        "timestamp": ts,
        "SM_50cm": np.linspace(15.0, 25.0, n_rows),
        "SM_5cm": np.linspace(10.0, 30.0, n_rows),
        "Temp_50cm": np.full(n_rows, 25.0),
        "Temp_5cm": np.full(n_rows, 28.0),
        "Precipitation": np.zeros(n_rows),
    })

    fs = MinMaxScaler().fit(df[COMMON_FEATURES])
    ts_scaler = MinMaxScaler().fit(df[["SM_50cm"]])

    X, Y = build_multi_horizon_windows(df, fs, ts_scaler)
    # Valid windows: 290 - (96 + 192) + 1 = 3
    assert X.shape == (3, 96, 5)
    assert Y.shape == (3, len(HORIZONS))

    # Verify Y[0, j] equals scaled SM_50cm at index (95 + horizon_steps[j])
    y_unscaled = ts_scaler.inverse_transform(Y[0].reshape(-1, 1)).flatten()
    for j, (_, steps) in enumerate(HORIZONS):
        expected = df["SM_50cm"].iloc[95 + steps]
        assert np.isclose(y_unscaled[j], expected, atol=1e-4)
