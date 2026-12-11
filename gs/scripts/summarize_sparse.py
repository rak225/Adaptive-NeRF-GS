import csv
import json
from pathlib import Path

BASE = Path(__file__).resolve().parents[1] / "baseline"
FULL = BASE / "03_Final_Results"
SPARSE = BASE / "04_Sparse_View_Results"

scenes = ["garden", "bicycle", "kitchen", "room"]

with open(FULL / "summary.csv") as f:
    full_results = {
        row["scene"]: row for row in csv.DictReader(f)
    }

def elapsed_seconds(path):
    for line in path.read_text().splitlines():
        if "Elapsed (wall clock)" in line:
            parts = line.rsplit(": ", 1)[-1].strip().split(":")
            seconds = 0
            for part in parts:
                seconds = seconds * 60 + float(part)
            return round(seconds, 2)
    raise ValueError(f"Elapsed time not found: {path}")

rows = []

for scene in scenes:
    full = full_results[scene]

    rows.append({
        "scene": scene,
        "training_percentage": 100,
        "training_views": full["training_views"],
        "test_views": full["test_views"],
        "iterations": 30000,
        "gpu_count": 1,
        "psnr_db": full["psnr_db"],
        "ssim": full["ssim"],
        "lpips": full["lpips"],
        "training_seconds": full["training_seconds"],
        "render_export_seconds": full["render_export_seconds"],
        "model_size_bytes": full["model_size_bytes"],
        "model_size_mib": full["model_size_mib"]
    })

    for percent in [50, 25, 10]:
        folder = SPARSE / scene / f"sparse{percent}"

        metrics = json.loads(
            (folder / "results.json").read_text()
        )["ours_30000"]

        subset = json.loads(
            (folder / "subset.json").read_text()
        )

        size = int(
            (folder / "model_size_bytes.txt").read_text().strip()
        )

        rows.append({
            "scene": scene,
            "training_percentage": percent,
            "training_views": subset["selected_training_count"],
            "test_views": subset["test_count"],
            "iterations": 30000,
            "gpu_count": 1,
            "psnr_db": metrics["PSNR"],
            "ssim": metrics["SSIM"],
            "lpips": metrics["LPIPS"],
            "training_seconds": elapsed_seconds(
                folder / "training_time.txt"
            ),
            "render_export_seconds": elapsed_seconds(
                folder / "render_time.txt"
            ),
            "model_size_bytes": size,
            "model_size_mib": round(size / 1024**2, 4)
        })

output = SPARSE / "summary.csv"

with open(output, "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)

print(f"Saved {len(rows)} configurations to {output}")

for row in rows:
    print(
        f"{row['scene']:8s} "
        f"{row['training_percentage']:3d}% "
        f"PSNR={float(row['psnr_db']):.4f} "
        f"SSIM={float(row['ssim']):.4f} "
        f"LPIPS={float(row['lpips']):.4f} "
        f"Train={float(row['training_seconds'])/60:.2f} min"
    )
