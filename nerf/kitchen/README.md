# Kitchen — NeRF Experiments

## Overview

NeRF training, evaluation, depth visualization, and GPU scalability
experiments for the kitchen scene.

## Final Evaluation

| Metric | Value |
|---|---:|
| PSNR | 21.3545 |
| SSIM | 0.4715 |
| LPIPS | 0.1532 |
| Test views | 35 |

## GPU Scalability

| GPUs | Mean iteration time (ms) |
|---|---:|
| 1 | 134.175 |
| 2 | 82.968 |
| 4 | 105.820 |

See `gpu_scalability/kitchen_gpu_scaling.png` for the graph.

## Directory Contents

- `metrics/` — Evaluation results
- `depth_visualizations/depth/` — Predicted depth images
- `depth_visualizations/rgb/` — NeRF RGB renders
- `depth_visualizations/gt-rgb/` — Ground-truth RGB images
- `gpu_scalability/` — Multi-GPU scaling experiments

Five matching test views are provided for visual comparison.

Training scripts and YAML configurations are stored in this directory.
