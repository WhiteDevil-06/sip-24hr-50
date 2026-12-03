"""
Phase 3: Generate Forecast-Window vs Fixed-Time Decision Plots.
"""

import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def main():
    out_dir = Path("experiments/forecast_window")
    plots_dir = out_dir / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)

    with open(out_dir / "results.json", "r", encoding="utf-8") as f:
        res = json.load(f)

    keys = ["task_a_persistence", "task_a_lstm_scalar", "task_b_traj_gru", "task_b_traj_lstm"]
    short_names = ["Task A:\nPersistence", "Task A:\n24h LSTM", "Task B:\nTraj GRU", "Task B:\nTraj LSTM"]

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    x = np.arange(len(keys))
    w = 0.25

    prec = [res["approaches"][k]["window_decision_metrics"]["precision"] for k in keys]
    rec = [res["approaches"][k]["window_decision_metrics"]["recall"] for k in keys]
    f1 = [res["approaches"][k]["window_decision_metrics"]["f1_score"] for k in keys]

    axes[0].bar(x - w, prec, w, label="Precision", color="#3d97e8")
    axes[0].bar(x, rec, w, label="Recall", color="#24817a")
    axes[0].bar(x + w, f1, w, label="F1-Score", color="#7c3aed")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(short_names)
    axes[0].set_ylim(0, 1.08)
    axes[0].set_title("24h Window Crossing Detection (Precision / Recall / F1)")
    axes[0].legend()
    axes[0].grid(axis="y", linestyle="--", alpha=0.4)

    hours = np.arange(1, 25)
    axes[1].plot(hours, res["approaches"]["task_b_traj_gru"]["hourly_rmse"], label="Trajectory GRU", color="#3d97e8", marker="o", markersize=4)
    axes[1].plot(hours, res["approaches"]["task_b_traj_lstm"]["hourly_rmse"], label="Trajectory LSTM", color="#24817a", marker="s", markersize=4)
    axes[1].set_title("24-Step Hourly Trajectory RMSE (+1h to +24h)")
    axes[1].set_xlabel("Forecast Hour")
    axes[1].set_ylabel("RMSE (% VWC)")
    axes[1].grid(True, linestyle="--", alpha=0.4)
    axes[1].legend()

    plt.tight_layout()
    plt.savefig(plots_dir / "task_a_vs_task_b.png", dpi=150)
    plt.close()
    print(f"Generated Phase 3 plot in {plots_dir}")


if __name__ == "__main__":
    main()
