# Bicycle — NeRF Experiments

## Overview

NeRF training, evaluation, depth visualization, and GPU scalability
experiments for the bicycle scene.

## Final Evaluation

| Metric | Value |
|---|---:|
| PSNR | 18.1448 |
| SSIM | 0.3031 |
| LPIPS | 0.5526 |
| Test views | 25 |

## GPU Scalability

| GPUs | Mean iteration time (ms) |
|---|---:|
| 1 | 120.039 |
| 2 | 73.321 |
| 4 | 106.702 |

See `gpu_scalability/bicycle_gpu_scaling.png` for the graph.

## Directory Contents

- `metrics/` — Evaluation results
- `depth_visualizations/depth/` — Predicted depth images
- `depth_visualizations/rgb/` — NeRF RGB renders
- `depth_visualizations/gt-rgb/` — Ground-truth RGB images
- `gpu_scalability/` — Multi-GPU scaling experiments

Five matching test views are provided for visual comparison.

Training scripts and YAML configurations are stored in this directory.
