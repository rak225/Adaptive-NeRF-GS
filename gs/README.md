# Gaussian Splatting

**Primary contributor:** Srinidhi Ganeshan

## Overview

This directory contains the original 3D Gaussian Splatting
(3DGS) baseline experiments for the Adaptive NeRF-GS project.

The objective is to establish an independent Gaussian Splatting
baseline for evaluating reconstruction quality, computational
efficiency, and rendering performance against NeRF-based and
NeRF-assisted approaches.

## Implementation

- Original implementation: [GraphDECO 3D Gaussian Splatting](https://github.com/graphdeco-inria/gaussian-splatting)
- Repository commit: `54c035f`
- Computing platform: NERSC Perlmutter
- GPU: NVIDIA A100-SXM4-80GB
- Python: 3.10.22
- PyTorch: 2.6.0
- CUDA: 12.4 (PyTorch build)

Each scene was trained independently on a single GPU.
Independent scene experiments can execute concurrently
across multiple Perlmutter GPUs.

## Dataset and Experimental Configuration

The experiments use four scenes from the Mip-NeRF 360 dataset,
including two outdoor scenes and two indoor scenes.

| Scene | Environment | Total Views | Training Views | Test Views | Resolution |
|---|---|---:|---:|---:|---|
| Garden | Outdoor | 185 | 161 | 24 | 1297 x 840 |
| Bicycle | Outdoor | 194 | 169 | 25 | 1237 x 822 |
| Kitchen | Indoor | 279 | 244 | 35 | 779 x 520 |
| Room | Indoor | 311 | 272 | 39 | 779 x 519 |

All four baseline models use the following configuration:

- Training iterations: 30,000
- Image directory: `images_4`
- Resolution: quarter-resolution dataset images
- Spherical harmonics degree: 3
- Training-view fraction: 100% of the training split
- Evaluation split: every eighth sorted camera filename
- Camera image storage: CPU memory
- Model training and rasterization: GPU
- Initialization: precomputed COLMAP reconstruction
- External depth supervision: none
- NeRF assistance: none

## Reconstruction Quality

Evaluation was performed on 123 held-out test views
across the four scenes.

| Scene | PSNR (dB) ↑ | SSIM ↑ | LPIPS ↓ |
|---|---:|---:|---:|
| Garden | 27.4892 | 0.8682 | 0.1061 |
| Bicycle | 25.2569 | 0.7657 | 0.2087 |
| Kitchen | 32.0737 | 0.9481 | 0.0668 |
| Room | 32.3866 | 0.9445 | 0.1115 |
| Mean | 29.3016 | 0.8816 | 0.1233 |

The mean represents an equally weighted average across scenes.

Room achieved the highest PSNR, while Kitchen achieved the
highest SSIM and lowest LPIPS. The outdoor scenes exhibited
greater difficulty reconstructing fine vegetation and
background textures.

## Computational Performance

| Scene | Training Wall Time | Peak Pipeline GPU Memory (GiB) | Experiment GPU-Hours | Allocated GPU-Hours |
|---|---:|---:|---:|---:|
| Garden | 34m 03s | 8.94 | 0.946 | 1.000 |
| Bicycle | 32m 41s | 10.72 | 0.860 | 3.004 |
| Kitchen | 19m 15s | 3.97 | 0.629 | 3.002 |
| Room | 16m 55s | 3.20 | 0.584 | 0.587 |
| Total | 1h 42m 55s | - | 3.019 | 7.593 |

Training wall time includes model initialization, training,
intermediate evaluation, and model saving.

GPU memory was sampled using nvidia-smi at one-second
intervals throughout the training, rendering, and evaluation
pipeline.

Experiment GPU-hours are calculated from the elapsed time
of completed Slurm experiment steps multiplied by GPU count.
Allocated GPU-hours include unused allocation time.

These GPU-hour totals cover the four final training and
evaluation jobs, excluding earlier development experiments
and the separate FPS benchmarking allocation.

## Rendering Performance

| Scene | FPS ↑ | Time per Frame (ms) ↓ | Gaussian Count | PLY Size (MiB) |
|---|---:|---:|---:|---:|
| Garden | 98.61 | 10.14 | 4,164,289 | 984.90 |
| Bicycle | 73.37 | 13.63 | 4,909,322 | 1161.11 |
| Kitchen | 195.77 | 5.11 | 1,522,423 | 360.07 |
| Room | 251.83 | 3.97 | 1,152,726 | 272.63 |

Rendering throughput was measured using the trained
30,000-iteration models on a single NVIDIA A100 GPU.

Each held-out test set was rendered five times following
warm-up, with CUDA synchronization for accurate timing.
Model loading and image export were excluded.

All four scenes exceeded 60 FPS under this benchmark.
The indoor scenes required fewer Gaussians and achieved
higher rendering throughput. Image resolution also differs
between scenes and contributes to these performance differences.

## Visual Comparisons

Each comparison contains three held-out test views selected
from the beginning, middle, and end of the ordered test set.

Ground-truth images are shown on the left and reconstructed
images are shown on the right.

- [Garden](visual_comparisons/garden_comparison.png)
- [Bicycle](visual_comparisons/bicycle_comparison.png)
- [Kitchen](visual_comparisons/kitchen_comparison.png)
- [Room](visual_comparisons/room_comparison.png)

## Repository Structure

- `baseline/01_Baseline_Results/` - Preliminary baseline metrics
- `baseline/02_Rendered_Images/` - Preliminary rendered images
- `baseline/03_Final_Results/` - Final results for all four scenes
- `baseline/03_Final_Results/summary.csv` - Consolidated metrics
- `scripts/` - Training, benchmarking, visualization, and analysis scripts
- `visual_comparisons/` - Final ground-truth and reconstruction comparisons

Each final scene directory includes configuration arguments,
aggregate and per-view reconstruction metrics, FPS measurements,
GPU utilization logs, execution times, and model sizes.

## Reproduction

The experiments were executed using the following workspace:

```text
$SCRATCH/adaptive-nerf-gs/
    gaussian-splatting/
    datasets/
    envs/gs310/
    scripts/
    outputs/
    logs/
```

Clone the original Gaussian Splatting implementation with
its submodules, check out commit `54c035f`, and configure
the Python environment with the required CUDA extensions.

Download the Mip-NeRF 360 dataset using the instructions
in the main project README.

Copy the training, benchmarking, and visualization scripts
into the workspace's scripts directory.

From the workspace root, submit the training jobs:

```bash
sbatch scripts/train_3dgs.slurm garden 30000
sbatch scripts/train_3dgs.slurm bicycle 30000
sbatch scripts/train_3dgs.slurm kitchen 30000
sbatch scripts/train_3dgs.slurm room 30000
```

The Slurm account, environment path, and resource settings
may require adjustment for other users.

The training script performs training, held-out rendering,
quality evaluation, GPU monitoring, and model-size measurement.

The benchmark script measures rendering throughput using
the saved trained models and requires a GPU allocation.

The visualization script generates side-by-side comparisons
from existing rendered images without requiring a GPU.

To regenerate the consolidated CSV from the committed results,
run the following from the team repository root:

```bash
python gs/scripts/summarize_results.py
```

## Limitations

These experiments establish the full-training-view original
3DGS baseline. Distributed training within a single 3DGS
model and reduced-training-view configurations are outside
the scope of these baseline runs.

Cross-method comparisons should account for differences
in training schedules, image resolution, initialization,
and evaluation procedures.

Large trained PLY files, datasets, and Python environments
are excluded from GitHub due to their storage requirements.

## Reference

Kerbl et al., *3D Gaussian Splatting for Real-Time
Radiance Field Rendering*, ACM Transactions on Graphics, 2023.

## Sparse-View Experiments

Completed 12 additional standalone 3DGS experiments using
50%, 25%, and 10% of available training views across all
four Mip-NeRF 360 scenes.

Combined with the original full-view baselines, this provides
16 configurations trained for 30,000 iterations each.

- [Sparse-view methodology and results](baseline/04_Sparse_View_Results/README.md)
- [Consolidated results CSV](baseline/04_Sparse_View_Results/summary.csv)
- [Comparison figures](baseline/04_Sparse_View_Results/figures)
- [Dataset loader modification](scripts/sparse_view.patch)
- [Sparse-view training script](scripts/train_sparse.slurm)

Total standalone 3DGS project usage through completion of
the sparse-view experiments: approximately 22.12 allocated
GPU-hours.
