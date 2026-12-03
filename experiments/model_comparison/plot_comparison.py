"""
Phase 1: Generate Comparison Visualizations from results.json.
"""

import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def main():
    out_dir = Path("experiments/model_comparison")
    plots_dir = out_dir / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)

    with open(out_dir / "results.json", "r", encoding="utf-8") as f:
        results = json.load(f)

    keys = ["persistence", "lstm", "gru", "xgboost"]
    labels = [results["models"][k]["display_name"] for k in keys]
    colors = ["#d97736", "#24817a", "#3d97e8", "#7c3aed"]

    # 1. Overall MAE & RMSE
    maes = [results["models"][k]["test_metrics"]["mae"] for k in keys]
    rmses = [results["models"][k]["test_metrics"]["rmse"] for k in keys]
    r2s = [results["models"][k]["test_metrics"]["r2"] for k in keys]

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    x = np.arange(len(labels))
    w = 0.35
    axes[0].bar(x - w / 2, maes, w, label="MAE (% VWC)", color="#24817a", alpha=0.85)
    axes[0].bar(x + w / 2, rmses, w, label="RMSE (% VWC)", color="#1e3a5f", alpha=0.85)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(labels, rotation=15, ha="right")
    axes[0].set_ylabel("Error (% VWC)")
    axes[0].set_title("24h Forecast Error Comparison (Test Set, N=52,014)")
    axes[0].legend()
    axes[0].grid(axis="y", linestyle="--", alpha=0.4)

    bars = axes[1].bar(labels, r2s, color=colors, alpha=0.85)
    axes[1].set_ylim(min(r2s) - 0.03, min(1.0, max(r2s) + 0.03))
    axes[1].set_ylabel("R² Score")
    axes[1].set_title("Explained Variance (R²) Comparison")
    axes[1].tick_params(axis="x", rotation=15)
    axes[1].grid(axis="y", linestyle="--", alpha=0.4)
    for b, val in zip(bars, r2s):
        axes[1].text(b.get_x() + b.get_width() / 2, val + 0.002, f"{val:.4f}", ha="center", va="bottom", fontsize=9)

    plt.tight_layout()
    plt.savefig(plots_dir / "model_comparison_metrics.png", dpi=150)
    plt.close()

    # 2. Regime RMSE Breakdown
    regimes = ["rainfall_events", "rapid_transitions", "steady_dry"]
    regime_labels = ["Rainfall Events", "Rapid Transitions (|Δy|>1%)", "Steady Dry"]
    fig, ax = plt.subplots(figsize=(10, 5))
    x = np.arange(len(regimes))
    width = 0.2
    for idx, (k, lbl, col) in enumerate(zip(keys, labels, colors)):
        vals = [results["models"][k]["regime_metrics"][r]["rmse"] for r in regimes]
        ax.bar(x + (idx - 1.5) * width, vals, width, label=lbl, color=col, alpha=0.88)
    ax.set_xticks(x)
    ax.set_xticklabels(regime_labels)
    ax.set_ylabel("RMSE (% VWC)")
    ax.set_title("Hydrological Regime RMSE Breakdown (24h Horizon)")
    ax.legend()
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    plt.tight_layout()
    plt.savefig(plots_dir / "regime_rmse_comparison.png", dpi=150)
    plt.close()

    # 3. Irrigation Decision Performance
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    prec = [results["models"][k]["decision_metrics"]["precision"] for k in keys]
    rec = [results["models"][k]["decision_metrics"]["recall"] for k in keys]
    f1 = [results["models"][k]["decision_metrics"]["f1_score"] for k in keys]
    x = np.arange(len(labels))
    w = 0.25
    axes[0].bar(x - w, prec, w, label="Precision", color="#3d97e8")
    axes[0].bar(x, rec, w, label="Recall", color="#24817a")
    axes[0].bar(x + w, f1, w, label="F1-Score", color="#7c3aed")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(labels, rotation=15, ha="right")
    axes[0].set_ylim(0, 1.05)
    axes[0].set_title("Irrigation Decision Metrics (Threshold < 18.0% VWC)")
    axes[0].legend()
    axes[0].grid(axis="y", linestyle="--", alpha=0.4)

    fp = [results["models"][k]["decision_metrics"]["fp_false_alerts"] for k in keys]
    fn = [results["models"][k]["decision_metrics"]["fn_missed_irrigation"] for k in keys]
    axes[1].bar(x - 0.18, fp, 0.36, label="False Alerts (FP)", color="#d97736")
    axes[1].bar(x + 0.18, fn, 0.36, label="Missed Irrigation (FN)", color="#dc2626")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(labels, rotation=15, ha="right")
    axes[1].set_ylabel("Window Count (out of 52,014)")
    axes[1].set_title("Operational Error Counts: False Alerts vs Missed Events")
    axes[1].legend()
    axes[1].grid(axis="y", linestyle="--", alpha=0.4)

    plt.tight_layout()
    plt.savefig(plots_dir / "irrigation_decision_comparison.png", dpi=150)
    plt.close()

    # 4. Top 15 XGBoost Features
    top_feats = results["models"]["xgboost"]["top_15_features"][::-1]
    fig, ax = plt.subplots(figsize=(9, 5.5))
    ax.barh([f["feature"] for f in top_feats], [f["importance"] for f in top_feats], color="#7c3aed", alpha=0.85)
    ax.set_xlabel("Gain / Importance")
    ax.set_title("Top 15 Tabular Features in Multivariate XGBoost")
    ax.grid(axis="x", linestyle="--", alpha=0.4)
    plt.tight_layout()
    plt.savefig(plots_dir / "xgb_feature_importance.png", dpi=150)
    plt.close()

    print(f"Generated 4 comparison plots in {plots_dir}")


if __name__ == "__main__":
    main()
