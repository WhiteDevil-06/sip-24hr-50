"""
Phase 2: Generate Multi-Horizon Evaluation Plots.
"""

import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main():
    out_dir = Path("experiments/multi_horizon")
    plots_dir = out_dir / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)

    with open(out_dir / "results.json", "r", encoding="utf-8") as f:
        results = json.load(f)

    h_labels = [h["label"] for h in results["horizons"]]
    h_hours = [h["minutes"] / 60.0 for h in results["horizons"]]

    models = [
        ("persistence", "#d97736", "--", "o"),
        ("lstm", "#24817a", "-", "s"),
        ("gru", "#3d97e8", "-", "^"),
        ("xgboost", "#7c3aed", "-.", "D"),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6))

    for key, col, ls, mk in models:
        m = results["models"][key]
        rmses = [m["horizons"][h]["rmse"] for h in h_labels]
        r2s = [m["horizons"][h]["r2"] for h in h_labels]
        onset = [m["horizons"][h]["onset_crossing_recall"] for h in h_labels]

        axes[0].plot(h_hours, rmses, label=m["display_name"], color=col, linestyle=ls, marker=mk, linewidth=2)
        axes[1].plot(h_hours, r2s, label=m["display_name"], color=col, linestyle=ls, marker=mk, linewidth=2)
        axes[2].plot(h_hours, onset, label=m["display_name"], color=col, linestyle=ls, marker=mk, linewidth=2)

    axes[0].set_title("RMSE vs. Forecast Horizon")
    axes[0].set_xlabel("Forecast Horizon (Hours)")
    axes[0].set_ylabel("RMSE (% VWC)")
    axes[0].set_xticks(h_hours)
    axes[0].set_xticklabels(h_labels)
    axes[0].grid(True, linestyle="--", alpha=0.4)
    axes[0].legend()

    axes[1].set_title("R² Score vs. Forecast Horizon")
    axes[1].set_xlabel("Forecast Horizon (Hours)")
    axes[1].set_ylabel("R² Score")
    axes[1].set_xticks(h_hours)
    axes[1].set_xticklabels(h_labels)
    axes[1].grid(True, linestyle="--", alpha=0.4)
    axes[1].legend()

    axes[2].set_title("Onset Crossing Recall (<18% VWC) vs. Horizon")
    axes[2].set_xlabel("Forecast Horizon (Hours)")
    axes[2].set_ylabel("Onset Crossing Recall")
    axes[2].set_xticks(h_hours)
    axes[2].set_xticklabels(h_labels)
    axes[2].set_ylim(-0.05, 1.05)
    axes[2].grid(True, linestyle="--", alpha=0.4)
    axes[2].legend()

    plt.tight_layout()
    plt.savefig(plots_dir / "multi_horizon_curves.png", dpi=150)
    plt.close()
    print(f"Generated multi-horizon plot in {plots_dir}")


if __name__ == "__main__":
    main()
