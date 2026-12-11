# 3DGS Sparse-View Experiments

## Objective

Evaluate the effect of reduced training-view availability on
the reconstruction quality and computational cost of original
3D Gaussian Splatting.

## Experimental Configuration

- Implementation: GraphDECO 3DGS, commit 54c035f
- Dataset: Mip-NeRF 360
- Scenes: Garden, Bicycle, Kitchen, Room
- Training iterations: 30,000 per configuration
- Hardware: NVIDIA A100-SXM4-80GB
- GPUs per model: 1
- Image resolution: images_4
- Training fractions: 100%, 50%, 25%, 10%
- Subset selection seed: 42
- Original held-out test split preserved
- Original COLMAP initialization and scene normalization preserved

The training subsets are nested and reproducible. Independent
experiments were executed concurrently across multiple GPUs.

## Dataset Splits

| Scene | 100% | 50% | 25% | 10% | Test Views |
|---|---:|---:|---:|---:|---:|
| Garden | 161 | 81 | 40 | 16 | 24 |
| Bicycle | 169 | 85 | 42 | 17 | 25 |
| Kitchen | 244 | 122 | 61 | 24 | 35 |
| Room | 272 | 136 | 68 | 27 | 39 |

## Results

All 16 configurations are consolidated in summary.csv,
including the four previously completed full-view baselines.

### PSNR (dB)

| Scene | 100% | 50% | 25% | 10% |
|---|---:|---:|---:|---:|
| Garden | 27.49 | 26.33 | 24.07 | 20.74 |
| Bicycle | 25.26 | 23.77 | 20.89 | 18.16 |
| Kitchen | 32.07 | 30.41 | 27.82 | 23.28 |
| Room | 32.39 | 31.08 | 27.86 | 24.22 |
| Mean | 29.30 | 27.90 | 25.16 | 21.60 |

Reconstruction quality consistently improves with training-view
availability across all four scenes and all three quality metrics.

## Figures

![PSNR](figures/psnr.png)

![SSIM](figures/ssim.png)

![LPIPS](figures/lpips.png)

![Training Time](figures/training_time.png)

![Model Size](figures/model_size.png)

## Reproduction

Apply gs/scripts/sparse_view.patch to the original GraphDECO
repository at commit 54c035f.

The sparse training script accepts a scene name, training
percentage, and iteration count.

Example:

    bash scripts/train_sparse.slurm garden 50 30000

Run this command within an appropriate GPU allocation.

The subset.json files record the exact selected training and
testing image names for each experiment.

## GPU Accounting

Sparse-view development and experiments consumed approximately
13.29 allocated GPU-hours.

Total standalone 3DGS project usage, including midterm
development, full-view experiments, rendering benchmarks,
and sparse-view experiments, was approximately 22.12
allocated GPU-hours.

These totals include initialization, failed experiments,
evaluation, and unused allocation time. An unverified
December 2 allocation was excluded.

## Limitations

- Sparse-view experiments retain the full-dataset COLMAP
  initialization and camera calibration. They therefore measure
  reduced RGB training supervision rather than a complete
  sparse-view reconstruction pipeline.
- One deterministic subset was evaluated per fraction and scene.
- Full-view runs included intermediate evaluations and
  checkpoints, while sparse-view runs saved and evaluated
  the final checkpoint only.
- Concurrent execution may introduce timing variability.
- Raw GPU monitoring logs are retained, but per-experiment
  utilization statistics require reliable GPU attribution.
- Concurrent independent experiments do not constitute
  distributed multi-GPU training of a single 3DGS model.
