import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BASE = Path(__file__).resolve().parents[1]
RESULTS = BASE / "baseline" / "04_Sparse_View_Results"
FIGURES = RESULTS / "figures"
FIGURES.mkdir(exist_ok=True)

with open(RESULTS / "summary.csv") as f:
    rows = list(csv.DictReader(f))

scenes = ["garden", "bicycle", "kitchen", "room"]

colors = {
    "garden": "#2E7D32",
    "bicycle": "#1565C0",
    "kitchen": "#C62828",
    "room": "#6A1B9A"
}

markers = {
    "garden": "o",
    "bicycle": "s",
    "kitchen": "^",
    "room": "D"
}

metrics = [
    ("psnr_db", "PSNR (dB)", "psnr", 1),
    ("ssim", "SSIM", "ssim", 1),
    ("lpips", "LPIPS", "lpips", 1),
    ("training_seconds", "Training time (min)",
     "training_time", 1 / 60),
    ("model_size_mib", "Model size (MiB)",
     "model_size", 1)
]

for key, ylabel, filename, scale in metrics:
    fig, ax = plt.subplots(figsize=(7, 4.5))

    for scene in scenes:
        data = sorted(
            [r for r in rows if r["scene"] == scene],
            key=lambda r: int(r["training_percentage"])
        )

        x = [int(r["training_percentage"]) for r in data]
        y = [float(r[key]) * scale for r in data]

        ax.plot(
            x, y,
            label=scene.capitalize(),
            color=colors[scene],
            marker=markers[scene],
            linewidth=2,
            markersize=6
        )

    ax.set_xlabel("Available training views (%)")
    ax.set_ylabel(ylabel)
    ax.set_xticks([10, 25, 50, 100])
    ax.grid(True, alpha=0.25)
    ax.legend()
    ax.set_title(f"{ylabel} vs. Training-View Availability")

    fig.tight_layout()
    fig.savefig(FIGURES / f"{filename}.png", dpi=300)
    fig.savefig(FIGURES / f"{filename}.pdf")
    plt.close(fig)

print(f"Saved figures to {FIGURES}")
