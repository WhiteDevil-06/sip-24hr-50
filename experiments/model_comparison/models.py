"""
Phase 1: Candidate Neural Architectures for Model Comparison.
Provides SoilMoistureGRU symmetric to src.model.SoilMoistureLSTM for a fair comparison.
"""

import torch
import torch.nn as nn


class SoilMoistureGRU(nn.Module):
    """
    2-Layer Multivariate GRU neural network for 24-hour ahead soil moisture forecasting.
    Matches SoilMoistureLSTM's projection head and regularization structure.
    """

    def __init__(
        self,
        input_size: int = 5,
        hidden_size: int = 64,
        num_layers: int = 2,
        dropout: float = 0.2,
    ):
        super().__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.num_layers = num_layers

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
            nn.Linear(32, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.
        Args:
            x: Tensor of shape [batch_size, seq_len=96, input_size]
        Returns:
            Tensor of shape [batch_size]
        """
        gru_out, _ = self.gru(x)
        last_step_repr = gru_out[:, -1, :]
        prediction = self.regressor(last_step_repr)
        return prediction.squeeze(-1)
