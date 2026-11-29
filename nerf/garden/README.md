# Garden — NeRF Experiments

## Overview

NeRF training, evaluation, depth visualization, and GPU scalability
experiments for the garden scene.

## Final Evaluation

| Metric | Value |
|---|---:|
| PSNR | 21.3984 |
| SSIM | 0.5522 |
| LPIPS | 0.3415 |
| Test views | 24 |

## GPU Scalability

| GPUs | Mean iteration time (ms) |
|---|---:|
| 1 | 110.637 |
| 2 | 74.897 |
| 4 | 113.538 |

See `gpu_scalability/garden_gpu_scaling.png` for the graph.

## Directory Contents

- `metrics/` — Evaluation results
- `depth_visualizations/depth/` — Predicted depth images
- `depth_visualizations/rgb/` — NeRF RGB renders
- `depth_visualizations/gt-rgb/` — Ground-truth RGB images
- `gpu_scalability/` — Multi-GPU scaling experiments

Five matching test views are provided for visual comparison.

Training scripts and YAML configurations are stored in this directory.
