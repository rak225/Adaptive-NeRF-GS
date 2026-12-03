# Adaptive NeRF-GS

**Distributed Deep Learning Final Project**

This project investigates NeRF-based reconstruction, 3D Gaussian Splatting,
and their integration for improving 3D scene representation.

## Team Contributions

| Member | Responsibility |
|---|---|
| Ruchi Kapse | NeRF training, evaluation, depth visualization, GPU scalability |
| Srinidhi Ganeshan | 3D Gaussian Splatting baseline and experiments |
| Nihal Shah | NeRF-GS integration |

## Dataset Setup

The experiments use the Mip-NeRF 360 dataset, which includes
multi-view RGB images and precomputed COLMAP camera parameters
and sparse 3D reconstructions.

### Download and Extract

From the root of the repository, run:

```bash
mkdir -p datasets
wget -O datasets/360_v2.zip https://storage.googleapis.com/gresearch/refraw360/360_v2.zip
unzip datasets/360_v2.zip -d datasets/

## Repository Structure

- `nerf/` — NeRF experiments across four scenes
- `gs/` — Gaussian Splatting baseline results
- `integration/` — NeRF-GS integration utilities and patches

## NeRF Evaluation Results

All reported final scene evaluations use the trained NeRF models.

| Scene | PSNR ↑ | SSIM ↑ | LPIPS ↓ | Test Views |
|---|---:|---:|---:|---:|
| Garden | 21.3984 | 0.5522 | 0.3415 | 24 |
| Bicycle | 18.1448 | 0.3031 | 0.5526 | 25 |
| Kitchen | 21.3545 | 0.4715 | 0.1532 | 35 |
| Room | 21.9376 | 0.6958 | 0.2493 | 39 |

## GPU Strong Scaling

Mean iteration time in milliseconds for 1, 2, and 4 GPUs.

| Scene | 1 GPU | 2 GPUs | 4 GPUs |
|---|---:|---:|---:|
| Garden | 110.637 | 74.897 | 113.538 |
| Bicycle | 120.039 | 73.321 | 106.702 |
| Kitchen | 134.175 | 82.968 | 105.820 |
| Room | 120.389 | 90.953 | 118.551 |

The two-GPU configuration achieved the lowest measured mean iteration
time across all four scenes. Four-GPU configurations did not improve
performance relative to two GPUs in these experiments.

## NeRF Experiments

Each scene directory contains:

- Training scripts and configuration files
- `metrics/` — Evaluation metrics and comparison figures
- `depth_visualizations/` — Predicted depth, rendered RGB, and ground-truth RGB
- `gpu_scalability/` — Scaling configurations, results, and plots

See the individual scene READMEs for more details.

## Gaussian Splatting

The `gs/baseline/` directory preserves baseline evaluation results
and rendered images from the earlier project stage.

## Integration

The `integration/` directory contains depth conversion utilities
and Gaussian Splatting integration patches.

## Reference

Fang et al., *NeRF Is a Valuable Assistant for 3D Gaussian Splatting*,
ICCV 2025.
