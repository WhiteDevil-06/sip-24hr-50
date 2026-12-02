"""
Phase 3: 24-Step Hourly Trajectory Models (GRU & LSTM) + Window Crossing Analyzer.
Outputs 24 hourly predictions [+1h, +2h, ..., +24h] for forecast-window irrigation decisions.
"""

from typing import Dict, List, Optional
import numpy as np
import torch
import torch.nn as nn


class SoilMoistureTrajectoryGRU(nn.Module):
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
        self.regressor = nn.Sequential(
            nn.Linear(hidden_size, 32),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(32, num_steps),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.gru(x)
        return self.regressor(out[:, -1, :])  # [batch, 24]


class SoilMoistureTrajectoryLSTM(nn.Module):
    def __init__(
        self,
        input_size: int = 5,
        hidden_size: int = 64,
        num_layers: int = 2,
        dropout: float = 0.2,
        num_steps: int = 24,
    ):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.regressor = nn.Sequential(
            nn.Linear(hidden_size, 32),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(32, num_steps),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.lstm(x)
        return self.regressor(out[:, -1, :])  # [batch, 24]


def analyze_trajectory_window(
    hourly_pred_vwc: List[float],
    threshold_vwc: float = 18.0,
) -> Dict[str, Optional[float]]:
    """
    Analyzes a single 24-hour trajectory (+1h..+24h) for forecast-window irrigation decision.
    """
    arr = np.asarray(hourly_pred_vwc, dtype=np.float32)
    min_sm = float(arr.min())
    below = np.where(arr < threshold_vwc)[0]
    crossed = len(below) > 0
    first_cross_hour = float(below[0] + 1) if crossed else None
    hours_below = int(len(below))

    return {
        "min_predicted_sm": round(min_sm, 4),
        "end_predicted_sm": round(float(arr[-1]), 4),
        "threshold_crossed": bool(crossed),
        "estimated_crossing_hour": first_cross_hour,
        "hours_below_threshold": hours_below,
    }
