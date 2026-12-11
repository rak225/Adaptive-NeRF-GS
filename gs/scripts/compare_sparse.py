import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.image as mpimg

ROOT = Path(os.environ["SCRATCH"]) / "adaptive-nerf-gs"
OUTPUTS = ROOT / "outputs"

DEST = (
    Path(__file__).resolve().parents[1]
    / "baseline"
    / "04_Sparse_View_Results"
    / "figures"
)

for scene in ["garden", "bicycle", "kitchen", "room"]:
    full = (
        OUTPUTS / f"{scene}_30000_final"
        / "test" / "ours_30000"
    )

    filename = "00000.png"

    paths = [full / "gt" / filename,
             full / "renders" / filename]

    for percent in [50, 25, 10]:
        paths.append(
            OUTPUTS / f"{scene}_30000_sparse{percent}"
            / "test" / "ours_30000"
            / "renders" / filename
        )

    titles = [
        "Ground Truth",
        "100% Views",
        "50% Views",
        "25% Views",
        "10% Views"
    ]

    fig, axes = plt.subplots(1, 5, figsize=(20, 4))

    for ax, path, title in zip(axes, paths, titles):
        ax.imshow(mpimg.imread(path))
        ax.set_title(title, fontsize=13)
        ax.axis("off")

    fig.suptitle(
        f"{scene.capitalize()} — Sparse-View Reconstruction",
        fontsize=17
    )

    fig.tight_layout()
    fig.savefig(
        DEST / f"{scene}_comparison.png",
        dpi=180,
        bbox_inches="tight"
    )
    plt.close(fig)

    print(f"Saved {scene} comparison")
