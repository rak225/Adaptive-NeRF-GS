import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "baseline" / "03_Final_Results"

scenes = {
    "garden": 185,
    "bicycle": 194,
    "kitchen": 279,
    "room": 311
}

job_times = {
    "garden": ("00:56:47", "01:00:01"),
    "bicycle": ("00:51:37", "03:00:14"),
    "kitchen": ("00:37:44", "03:00:07"),
    "room": ("00:35:01", "00:35:14")
}

def seconds(value):
    total = 0
    for part in value.split(":"):
        total = total * 60 + float(part)
    return total

def read_time(path):
    for line in path.read_text().splitlines():
        if "Elapsed (wall clock) time" in line:
            return seconds(line.split("):", 1)[1].strip())
    raise ValueError(f"Missing elapsed time: {path}")

rows = []

for scene, total_views in scenes.items():
    folder = RESULTS / scene

    quality = json.loads(
        (folder / "results.json").read_text()
    )["ours_30000"]

    fps = json.loads(
        (folder / "fps_results.json").read_text()
    )

    with (folder / "gpu_usage.csv").open() as f:
        reader = csv.reader(f)
        next(reader)
        peak_memory = max(
            int(row[2].strip().split()[0])
            for row in reader if row
        )

    model_bytes = int(
        (folder / "model_size_bytes.txt").read_text().strip()
    )

    active, allocated = job_times[scene]

    rows.append({
        "scene": scene,
        "training_view_fraction": 1.0,
        "training_views": total_views - fps["test_views"],
        "test_views": fps["test_views"],
        "iterations": fps["iteration"],
        "gpu_count": 1,
        "gpu": fps["gpu"],
        "image_width": fps["image_width"],
        "image_height": fps["image_height"],
        "psnr_db": quality["PSNR"],
        "ssim": quality["SSIM"],
        "lpips": quality["LPIPS"],
        "training_seconds": read_time(
            folder / "training_time.txt"
        ),
        "render_export_seconds": read_time(
            folder / "render_time.txt"
        ),
        "peak_pipeline_gpu_memory_mib": peak_memory,
        "experiment_gpu_hours": seconds(active) / 3600,
        "allocated_gpu_hours": seconds(allocated) / 3600,
        "rendering_fps": fps["fps"],
        "milliseconds_per_frame": fps["milliseconds_per_frame"],
        "gaussian_count": fps["gaussian_count"],
        "model_size_bytes": model_bytes,
        "model_size_mib": model_bytes / (1024 ** 2)
    })

output = RESULTS / "summary.csv"

with output.open("w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=rows[0].keys(), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)

print(f"Saved {output}")
