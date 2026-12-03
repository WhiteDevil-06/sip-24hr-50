"""
Unit tests for Phase 4 Future-Rainfall-Conditioned Model and Scenario Vectors.
"""

import numpy as np
import torch

from experiments.rainfall_scenarios.models import (
    SoilMoistureRainConditionedGRU,
    build_rain_scenario_vector,
)


def test_rain_conditioned_gru_forward_pass():
    model = SoilMoistureRainConditionedGRU(input_size=5, hidden_size=32, num_layers=2, dropout=0.1, num_steps=24)
    model.eval()
    x = torch.randn(4, 96, 5)
    r = torch.zeros(4, 24)
    with torch.no_grad():
        out = model(x, r)
    assert out.shape == (4, 24)
    assert torch.isfinite(out).all()


def test_build_rain_scenario_vector_totals():
    v0 = build_rain_scenario_vector(0.0)
    v5 = build_rain_scenario_vector(5.0, rain_max_hourly_mm=40.0)
    v25 = build_rain_scenario_vector(25.0, rain_max_hourly_mm=40.0)
    assert v0.shape == (24,)
    assert np.isclose(v0.sum(), 0.0)
    assert np.isclose(v5.sum() * 40.0, 5.0, atol=1e-4)
    assert np.isclose(v25.sum() * 40.0, 25.0, atol=1e-4)
