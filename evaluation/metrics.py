
import argparse
import csv
from pathlib import Path

import numpy as np
import torch
import lpips
from PIL import Image
from skimage.metrics import peak_signal_noise_ratio, structural_similarity


def load_image(path):
    with Image.open(path) as img:
        return np.asarray(img.convert("RGB"), dtype=np.float32) / 255.0


def evaluate(render_dir, gt_dir, output_file, use_lpips=False):
    render_dir = Path(render_dir)
    gt_dir = Path(gt_dir)

    rendered_files = sorted(render_dir.glob("*.png"))
    if not rendered_files:
        raise ValueError("No rendered PNG images found.")

    device = "cuda" if torch.cuda.is_available() else "cpu"

    lpips_model = None
    if use_lpips:
        lpips_model = lpips.LPIPS(net="alex").to(device).eval()

    results = []

    for render_path in rendered_files:
        gt_path = gt_dir / render_path.name

        if not gt_path.exists():
            raise FileNotFoundError(f"Missing ground truth: {gt_path}")

        render = load_image(render_path)
        ground_truth = load_image(gt_path)

        if render.shape != ground_truth.shape:
            raise ValueError(f"Image dimensions differ: {render_path.name}")

        psnr = peak_signal_noise_ratio(
            ground_truth, render, data_range=1.0
        )

        ssim = structural_similarity(
            ground_truth,
            render,
            data_range=1.0,
            channel_axis=2
        )

        row = {
            "image": render_path.name,
            "psnr": float(psnr),
            "ssim": float(ssim),
        }

        if use_lpips:
            def to_tensor(image):
                return (
                    torch.from_numpy(image.copy())
                    .permute(2, 0, 1)
                    .unsqueeze(0)
                    .to(device) * 2 - 1
                )

            with torch.inference_mode():
                score = lpips_model(
                    to_tensor(render), to_tensor(ground_truth)
                )
            row["lpips"] = float(score.item())

        results.append(row)
        print(row)

    output_file = Path(output_file)
    output_file.parent.mkdir(parents=True, exist_ok=True)

    fields = ["image", "psnr", "ssim"]
    if use_lpips:
        fields.append("lpips")

    with output_file.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(results)

    print("\nAverage metrics:")
    for metric in fields[1:]:
        print(f"{metric.upper()}: {np.mean([r[metric] for r in results]):.4f}")

    print(f"\nSaved results to {output_file}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--renders", required=True)
    parser.add_argument("--ground-truth", required=True)
    parser.add_argument("--output", default="results/evaluation.csv")
    parser.add_argument("--lpips", action="store_true")
    args = parser.parse_args()

    evaluate(
        args.renders,
        args.ground_truth,
        args.output,
        use_lpips=args.lpips
    )
