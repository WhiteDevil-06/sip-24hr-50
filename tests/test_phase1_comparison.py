"""
Unit tests for Phase 1 Model Comparison modules (GRU, XGBoost features, Decision Metrics).
"""

import numpy as np
import torch

from experiments.model_comparison.models import SoilMoistureGRU
from experiments.model_comparison.features import build_xgboost_features, get_feature_names
from experiments.model_comparison.decision_eval import compute_decision_metrics


def test_gru_forward_pass_shape_and_finite():
    model = SoilMoistureGRU(input_size=5, hidden_size=64, num_layers=2, dropout=0.2)
    model.eval()
    x = torch.randn(4, 96, 5)
    with torch.no_grad():
        out = model(x)
    assert out.shape == (4,)
    assert torch.isfinite(out).all()


def test_xgboost_feature_builder_shape_and_no_leakage():
    rng = np.random.default_rng(0)
    X = rng.uniform(0.0, 1.0, size=(8, 96, 5)).astype(np.float32)
    feats = build_xgboost_features(X)
    names = get_feature_names()
    assert feats.shape == (8, len(names))
    assert np.isfinite(feats).all()

    # Modifying an earlier sample does not affect another sample
    X2 = X.copy()
    X2[0, :, :] = 0.0
    feats2 = build_xgboost_features(X2)
    assert np.allclose(feats[1:], feats2[1:])


def test_decision_metrics_exact_counts():
    # Threshold is 18.0
    y_true = np.array([15.0, 17.5, 19.0, 22.0, 16.0])
    y_pred = np.array([16.0, 18.5, 17.0, 21.0, 17.0])
    curr = np.array([18.5, 17.0, 19.5, 22.5, 18.2])

    m = compute_decision_metrics(y_true, y_pred, curr, threshold=18.0)
    # true_irr: [T, T, F, F, T]
    # pred_irr: [T, F, T, F, T]
    # TP=2 (idx 0, 4), FN=1 (idx 1), FP=1 (idx 2), TN=1 (idx 3)
    assert m["tp"] == 2
    assert m["fn_missed_irrigation"] == 1
    assert m["fp_false_alerts"] == 1
    assert m["tn"] == 1
    # onset_mask (curr>=18 & true<18): idx 0, idx 4 -> both caught
    assert m["onset_crossings_total"] == 2
    assert m["onset_crossings_caught"] == 2
    assert m["onset_crossing_recall"] == 1.0
