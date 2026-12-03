"""
Phase 1: Irrigation Decision & Regime Evaluation Metrics.

Evaluates forecasting models not only by RMSE/MAE/R^2, but also by their operational
utility for irrigation decision-making at the unified 18.0% VWC threshold.
"""

from typing import Dict
import numpy as np
from src.metrics import compute_metrics


IRRIGATION_THRESHOLD_VWC = 18.0


def compute_decision_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    current_sm: np.ndarray,
    threshold: float = IRRIGATION_THRESHOLD_VWC,
) -> Dict[str, float]:
    """
    Computes binary irrigation decision metrics (SM_50cm < threshold => irrigation required)
    and threshold-crossing onset detection metrics in physical units (% VWC).
    """
    true_irr = y_true < threshold
    pred_irr = y_pred < threshold

    tp = int(np.sum(true_irr & pred_irr))
    fp = int(np.sum((~true_irr) & pred_irr))
    tn = int(np.sum((~true_irr) & (~pred_irr)))
    fn = int(np.sum(true_irr & (~pred_irr)))

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    accuracy = (tp + tn) / len(y_true) if len(y_true) > 0 else 0.0

    # Threshold-crossing onset: currently >= threshold, but actually drops < threshold in 24h
    onset_mask = (current_sm >= threshold) & (y_true < threshold)
    onset_total = int(np.sum(onset_mask))
    onset_caught = int(np.sum(onset_mask & pred_irr))
    onset_recall = onset_caught / onset_total if onset_total > 0 else 0.0

    # False alarm during safe wet/optimal period when currently >= threshold & stays >= threshold
    safe_mask = (current_sm >= threshold) & (y_true >= threshold)
    safe_total = int(np.sum(safe_mask))
    safe_false_alerts = int(np.sum(safe_mask & pred_irr))

    return {
        "threshold_vwc": threshold,
        "tp": tp,
        "fp_false_alerts": fp,
        "tn": tn,
        "fn_missed_irrigation": fn,
        "precision": round(float(precision), 4),
        "recall": round(float(recall), 4),
        "f1_score": round(float(f1), 4),
        "decision_accuracy": round(float(accuracy), 4),
        "onset_crossings_total": onset_total,
        "onset_crossings_caught": onset_caught,
        "onset_crossing_recall": round(float(onset_recall), 4),
        "safe_false_alerts": safe_false_alerts,
        "safe_total": safe_total,
    }


def compute_regime_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    current_sm: np.ndarray,
    rain_24h_raw: np.ndarray,
) -> Dict[str, Dict[str, float]]:
    """
    Breaks down MAE, RMSE, R^2 across hydrological regimes:
      - rainfall_events: 24h cumulative rain > 0 mm
      - rapid_transitions: |y_true - current_sm| > 1.0% VWC
      - steady_dry: rain == 0 and |y_true - current_sm| <= 1.0% VWC
    """
    regimes = {
        "rainfall_events": rain_24h_raw > 0.0,
        "rapid_transitions": np.abs(y_true - current_sm) > 1.0,
        "steady_dry": (rain_24h_raw <= 0.0) & (np.abs(y_true - current_sm) <= 1.0),
    }

    out: Dict[str, Dict[str, float]] = {}
    for name, mask in regimes.items():
        n = int(np.sum(mask))
        if n == 0:
            continue
        m = compute_metrics(y_true[mask], y_pred[mask])
        m["n_samples"] = n
        out[name] = m
    return out
