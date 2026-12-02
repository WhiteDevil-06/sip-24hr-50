"""
Unit tests for Phase 3 Forecast-Window Trajectory models and crossing analyzer.
"""

import numpy as np
import torch

from experiments.forecast_window.models import (
    SoilMoistureTrajectoryGRU,
    SoilMoistureTrajectoryLSTM,
    analyze_trajectory_window,
)


def test_trajectory_models_output_shape():
    x = torch.randn(3, 96, 5)
    for cls in [SoilMoistureTrajectoryGRU, SoilMoistureTrajectoryLSTM]:
        m = cls(input_size=5, hidden_size=32, num_layers=2, dropout=0.1, num_steps=24)
        m.eval()
        with torch.no_grad():
            out = m(x)
        assert out.shape == (3, 24)
        assert torch.isfinite(out).all()


def test_analyze_trajectory_window_detects_crossing_and_hour():
    # Trajectory dips below 18.0% at hour 7 (17.4%) and recovers to 18.5% at hour 24
    traj = [20.0] * 6 + [17.4, 17.1, 17.8] + [18.5] * 15
    info = analyze_trajectory_window(traj, threshold_vwc=18.0)
    assert info["threshold_crossed"] is True
    assert info["estimated_crossing_hour"] == 7.0
    assert info["hours_below_threshold"] == 3
    assert np.isclose(info["min_predicted_sm"], 17.1, atol=1e-4)
    assert np.isclose(info["end_predicted_sm"], 18.5, atol=1e-4)


def test_analyze_trajectory_window_no_crossing():
    traj = [19.5] * 24
    info = analyze_trajectory_window(traj, threshold_vwc=18.0)
    assert info["threshold_crossed"] is False
    assert info["estimated_crossing_hour"] is None
    assert info["hours_below_threshold"] == 0
