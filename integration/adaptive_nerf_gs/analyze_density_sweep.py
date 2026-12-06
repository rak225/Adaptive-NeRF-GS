import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent / "results"

runs = {
    "1M capacity": {
        "folder": "v2_bicycle_adaptive_noreset_30k_4gpu",
        "capacity_m": 1.0,
    },
    "1.5M capacity": {
        "folder": "v2_bicycle_adaptive_noreset_cap1500000_30k_4gpu",
        "capacity_m": 1.5,
    },
    "3M capacity": {
        "folder": "v2_bicycle_adaptive_noreset_cap3000000_30k_4gpu",
        "capacity_m": 3.0,
    },
    "5M capacity": {
        "folder": "v2_bicycle_adaptive_noreset_cap5000000_30k_4gpu",
        "capacity_m": 5.0,
    },
}

colors = ["#305B83", "#BD482E", "#34865B", "#8064A2"]
markers = ["o", "s", "^", "D"]
styles = ["-", "--", "-.", ":"]

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 12,
    "axes.titlesize": 14,
    "axes.labelsize": 12,
    "legend.fontsize": 11,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi": 150,
})

models = ["gs", "nerf"]
metrics = ["psnr", "ssim", "lpips"]
steps = [5000, 10000, 15000, 20000, 25000, 30000]

metric_labels = {
    "psnr": "PSNR (dB) ↑",
    "ssim": "SSIM ↑",
    "lpips": "LPIPS ↓",
}


def parse_training_time_seconds(run_dir: Path):
    """
    Prefer end-to-end wall time from training.log.
    Fallback: final elapsed_s from train.csv.
    """
    log_path = run_dir / "training.log"
    csv_path = run_dir / "train.csv"

    # Try training.log first
    if log_path.exists():
        txt = log_path.read_text(errors="ignore")

        # Match lines like: real    19m12.771s
        m = re.search(r"^real\s+(\d+)m([\d.]+)s", txt, flags=re.MULTILINE)
        if m:
            minutes = int(m.group(1))
            seconds = float(m.group(2))
            return 60 * minutes + seconds

        # Optional fallback if ever formatted as h/m/s
        m = re.search(r"^real\s+(\d+)h(\d+)m([\d.]+)s", txt, flags=re.MULTILINE)
        if m:
            hours = int(m.group(1))
            minutes = int(m.group(2))
            seconds = float(m.group(3))
            return 3600 * hours + 60 * minutes + seconds

    # Fallback to train.csv final elapsed_s
    if csv_path.exists():
        df = pd.read_csv(csv_path)
        if "elapsed_s" in df.columns and len(df) > 0:
            return float(df["elapsed_s"].iloc[-1])

    return np.nan


# -------------------------
# Load per-view evaluation metrics
# -------------------------
data = {}

for label, info in runs.items():
    folder = info["folder"]

    for model in models:
        for step in steps:
            path = ROOT / folder / f"eval_{step}" / model / "metrics.json"

            if not path.exists():
                print(f"Missing: {path}")
                continue

            with open(path, "r") as f:
                result = json.load(f)

            data[label, model, step] = {
                row["view"]: row for row in result["views"]
            }

# -------------------------
# Find common held-out views
# -------------------------
common_views = {}

for model in models:
    view_sets = [
        set(rows.keys())
        for (label, branch, step), rows in data.items()
        if branch == model
    ]

    common_views[model] = (
        set.intersection(*view_sets) if view_sets else set()
    )

    print(f"{model.upper()} common views: {sorted(common_views[model])}")

# -------------------------
# 6-subplot quality figure
# -------------------------
fig, axes = plt.subplots(2, 3, figsize=(16, 8))

for i, model in enumerate(models):
    for j, metric in enumerate(metrics):
        ax = axes[i, j]

        for k, label in enumerate(runs):
            values = []

            for step in steps:
                rows = data.get((label, model, step), {})

                scores = [
                    rows[v][metric]
                    for v in common_views[model]
                    if v in rows and rows[v].get(metric) is not None
                ]

                if scores and len(scores) == len(common_views[model]):
                    values.append(np.mean(scores))
                else:
                    values.append(np.nan)

            ax.plot(
                np.array(steps) / 1000,
                values,
                label=label,
                color=colors[k],
                marker=markers[k],
                linestyle=styles[k],
                linewidth=2,
                markersize=5,
            )

        ax.set_title(f"{model.upper()} · {metric.upper()}")
        ax.set_ylabel(metric_labels[metric])
        ax.set_xlabel("Iteration (×1,000)")
        ax.set_xticks(np.array(steps) / 1000)
        ax.grid(alpha=0.18)

handles, labels = axes[0, 0].get_legend_handles_labels()

fig.legend(
    handles,
    labels,
    loc="upper center",
    bbox_to_anchor=(0.5, 0.94),
    ncol=4,
    frameon=False,
)

fig.suptitle(
    "Bicycle | Effect of Gaussian Density on Reconstruction Quality",
    fontsize=18,
    y=0.99,
)

fig.tight_layout(rect=[0, 0, 1, 0.89])

quality_output = Path(__file__).resolve().parent / "bicycle_density_comparison.png"
fig.savefig(quality_output, dpi=300, bbox_inches="tight")
print(f"\nSaved: {quality_output}")

# -------------------------
# Training time vs capacity
# -------------------------
capacity_vals = []
time_vals = []

for label, info in runs.items():
    run_dir = ROOT / info["folder"]
    t = parse_training_time_seconds(run_dir)

    capacity_vals.append(info["capacity_m"])
    time_vals.append(t)

fig2, ax2 = plt.subplots(figsize=(7, 5))

ax2.plot(
    capacity_vals,
    np.array(time_vals) / 60.0,
    marker="o",
    linewidth=2,
    markersize=6,
)

for x, y, label in zip(capacity_vals, time_vals, runs.keys()):
    if not np.isnan(y):
        ax2.annotate(
            label,
            (x, y / 60.0),
            textcoords="offset points",
            xytext=(0, 8),
            ha="center",
        )

ax2.set_title("Bicycle | Training Time vs Gaussian Capacity")
ax2.set_xlabel("Configured Gaussian Capacity (millions)")
ax2.set_ylabel("Training Time (minutes)")
ax2.set_xticks(capacity_vals)
ax2.grid(alpha=0.18)

time_output = Path(__file__).resolve().parent / "bicycle_density_training_time.png"
fig2.tight_layout()
fig2.savefig(time_output, dpi=300, bbox_inches="tight")
print(f"Saved: {time_output}")

plt.show()