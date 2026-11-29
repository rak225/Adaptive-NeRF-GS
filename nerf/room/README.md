# Room — NeRF Experiments

## Overview

NeRF training, evaluation, depth visualization, and GPU scalability
experiments for the room scene.

## Final Evaluation

| Metric | Value |
|---|---:|
| PSNR | 21.9376 |
| SSIM | 0.6958 |
| LPIPS | 0.2493 |
| Test views | 39 |

## GPU Scalability

| GPUs | Mean iteration time (ms) |
|---|---:|
| 1 | 120.389 |
| 2 | 90.953 |
| 4 | 118.551 |

See `gpu_scalability/room_gpu_scaling.png` for the graph.

## Directory Contents

- `metrics/` — Evaluation results
- `depth_visualizations/depth/` — Predicted depth images
- `depth_visualizations/rgb/` — NeRF RGB renders
- `depth_visualizations/gt-rgb/` — Ground-truth RGB images
- `gpu_scalability/` — Multi-GPU scaling experiments

Five matching test views are provided for visual comparison.

Training scripts and YAML configurations are stored in this directory.
