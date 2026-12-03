"""
Phase 4: Plot Conditional Future Rainfall Scenarios (0 mm vs 5 mm vs 25 mm).
"""

import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main():
    out_dir = Path("experiments/rainfall_scenarios")
    plots_dir = out_dir / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)

    with open(out_dir / "results.json", "r", encoding="utf-8") as f:
        res = json.load(f)

    hours = list(range(1, 25))
    fig, ax = plt.subplots(figsize=(10, 5))

    styles = [
        ("no_rain", "#d97736", "--", "o"),
        ("light_rain", "#3d97e8", "-", "s"),
        ("heavy_rain", "#24817a", "-", "^"),
    ]
    for key, col, ls, mk in styles:
        sc = res["scenarios"][key]
        ax.plot(hours, sc["trajectory_hourly"], label=sc["label"], color=col, linestyle=ls, marker=mk, markersize=4, linewidth=2)

    ax.axhline(18.0, color="#dc2626", linestyle=":", linewidth=1.8, label="Irrigation Threshold (18.0% VWC)")
    ax.set_title(f"Conditional Future Rainfall Scenarios ({res['sample_id']})")
    ax.set_xlabel("Forecast Horizon (Hours Ahead)")
    ax.set_ylabel("Predicted SM_50cm (% VWC)")
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend()

    plt.tight_layout()
    plt.savefig(plots_dir / "rainfall_scenarios_comparison.png", dpi=150)
    plt.close()
    print(f"Generated Phase 4 plot in {plots_dir}")


if __name__ == "__main__":
    main()
