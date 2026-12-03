# Distributed adaptive NeRF–GS prototype

This is an isolated research implementation inspired by Fang et al. (ICCV 2025), not their exact shared-feature-field architecture. It trains a custom hash-grid radiance field and a gsplat Gaussian scene from scratch; it does not load Nerfacto checkpoints or replace teammates' code. GS uses RGB (degree zero), L1 reconstruction and simplified gradient-based clone/prune, not the full original 3DGS recipe. Compare its own controls before comparing external baseline numbers.

## Setup
Use the existing CUDA-compatible Nerfstudio environment on Perlmutter; no sudo. Requires torch, nerfstudio, tinycudann, gsplat (API tested against documentation for 1.5.x), scipy, opencv-python, scikit-image, Pillow, numpy; optional torchmetrics[image] and torchvision AlexNet weights for LPIPS. Verify imports on an allocated GPU node. Do not blindly upgrade the existing environment. If tinycudann is unavailable, use `--encoding fourier` for all runs in a separate experiment. Dataset needs `images/`, downscaled images and `sparse/0/` as required by Nerfstudio's COLMAP parser. Only perspective cameras supported; nonzero fourth distortion coefficient fails explicitly. Images are undistorted consistently for both branches. Data split is interval 8, downscale 4 by default. Paths are your own accessible paths, not the teammate's private scratch path. Copy this directory into `integration/adaptive_nerf_gs/` in the repository.

```
cd integration/adaptive_nerf_gs
python -m unittest test_core
export DATA=/path/to/bicycle
export OUT=$SCRATCH/adaptive_ngs/smoke
export GPUS=2
sbatch --gpus-per-node=2 -A YOUR_NERSC_ACCOUNT slurm/train.sbatch --steps 20 --warmup 2 --exchange 5 --grow-every 10 --grow-count 32 --initial 2000 --capacity 5000 --rays 256 --proposal 16 --samples 16 --eval-every 20 --save-every 20 --log-every 5 --downscale 4
```
Smoke test still renders all held-out views at the final step. Use a fresh output directory for each run. Do not run on login nodes. Script requests one Slurm task with all allocated GPUs, then torchrun creates one process per GPU. Set account and walltime according to your allocation.

## Experiment matrix
Run each command from this directory after setting DATA. All modes use same initial point selection, train/test split, seed and growth cap. `uniform` is one-way NeRF-assisted GS (GS residual prioritizes candidate insertion but does not alter NeRF sampling). `adaptive` adds GS-driven ray sampling. `gs` uses only GS, `nerf` uses only NeRF. 1 GPU runs both sequentially; 2 GPUs split branches; 4 GPUs assign 3 data-parallel NeRF workers and one GS worker. The global NeRF ray count is fixed; gradients are weighted and all-reduced in the NeRF subgroup, candidate proposals are gathered across workers. No multi-node claim. For each run:

```
export GPUS=1; export OUT=$SCRATCH/adaptive_ngs/gs_1
sbatch -A YOUR_NERSC_ACCOUNT --gpus-per-node=1 slurm/train.sbatch --mode gs
export GPUS=1; export OUT=$SCRATCH/adaptive_ngs/uniform_1
sbatch -A YOUR_NERSC_ACCOUNT --gpus-per-node=1 slurm/train.sbatch --mode uniform
for g in 1 2 4; do
  export GPUS=$g; export OUT=$SCRATCH/adaptive_ngs/adaptive_$g
  sbatch -A YOUR_NERSC_ACCOUNT --gpus-per-node=$g slurm/train.sbatch --mode adaptive
done
```
Repeat with seeds 42,43,44 and scene-specific output paths. Compare fixed iterations and fixed wall time; report GPU-seconds as GPUs × training seconds. Timing includes data preparation inside each step, transfers and synchronization; excludes evaluation and checkpoint writing. Per-step barrier is intentional and may reduce scaling. `train.csv` logs growth on logged steps (set logging interval to divide growth interval); metrics JSON contains held-out per-view and mean metrics; invalid undistorted pixels are excluded from PSNR and replaced by ground truth for SSIM/LPIPS, so do not compare directly with unmasked metrics. LPIPS may be null if weights are unavailable. Checkpoints include models, optimizers, per-rank RNG, feedback caches and pending candidates. Resume with same world size, mode and other hyperparameters, e.g. `--resume /path/checkpoint_2500` and a larger `--steps`; use a fresh output path or append to the original only if no later rows exist.

## Algorithm
Warm up both independently. Every 20 steps GS sends training-image residual and alpha/depth maps; NeRF caches residual+coverage priority by camera and samples a 70/30 prioritized/uniform mixture when a cache exists. Uniform exploration prevents starvation. The current implementation uses depth from NeRF termination distributions for candidate locations, not a separate depth loss. NeRF uses inverse-depth stratified proposal samples and importance resampling from the same trainable field. Confidence is local termination mass around the peak, plus minimum total opacity. Candidate xyz, RGB and score are exchanged; every 500 steps a KD-tree removes points close to existing Gaussians and voxel filtering suppresses duplicate proposals. Up to 512 total new slots per growth event, including native clones; actual counts may differ, so measure them. Low-opacity primitives are pruned by GS, not by NeRF density in this version. Fixed capacity avoids changing optimizer parameter shapes; reused slots have Adam moments reset. The design is alternating detached guidance, not joint gradients through a shared field. The paper's exact GS-ray selection, shared features and density-guided pruning remain extensions. Near/far bounds and voxel size are tunable in normalized camera space; validate on each scene. No demonstrated improvement until GPU experiments complete.

## Validation
CPU tests exercise ray geometry, sampling, contraction and differentiable rendering. A real CUDA smoke test must validate gsplat, tcnn, camera alignment, NCCL and dataset compatibility. Inspect images and ensure `nerf_added` becomes nonzero in longer runs. Do not treat a short smoke test as quality evidence.
