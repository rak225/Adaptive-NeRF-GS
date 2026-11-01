
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image


base = Path("Adaptive-NeRF-GS-Midterm/02_Rendered_Images")
metrics_file = Path("results/garden_1000_metrics_full.csv")
output = Path("figures/garden_comparison.png")

with metrics_file.open(newline="") as f:
    results = list(csv.DictReader(f))

fig, axes = plt.subplots(
    len(results), 2,
    figsize=(12, 4 * len(results)),
    squeeze=False
)

for i, row in enumerate(results):
    filename = row["image"]

    with Image.open(base / "ground_truth" / filename) as img:
        ground_truth = img.convert("RGB").copy()

    with Image.open(base / "renders" / filename) as img:
        rendered = img.convert("RGB").copy()

    axes[i, 0].imshow(ground_truth)
    axes[i, 0].set_title(f"Ground Truth — {filename}")

    axes[i, 1].imshow(rendered)
    axes[i, 1].set_title(
        f"Rendered — {filename}\n"
        f"PSNR: {float(row['psnr']):.2f} dB | "
        f"SSIM: {float(row['ssim']):.3f} | "
        f"LPIPS: {float(row['lpips']):.3f}"
    )

    for ax in axes[i]:
        ax.axis("off")

fig.suptitle(
    "Garden Scene: Baseline Reconstruction at 1,000 Iterations",
    fontsize=17,
    fontweight="bold"
)

plt.tight_layout(rect=[0, 0, 1, 0.98])
output.parent.mkdir(parents=True, exist_ok=True)
plt.savefig(output, dpi=160, bbox_inches="tight")
plt.close(fig)

print(f"Saved comparison figure to {output}")
