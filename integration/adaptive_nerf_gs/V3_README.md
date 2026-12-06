# NeRF–GS V3 — single-GPU reproduction candidate

Reference: Fang et al., *NeRF Is a Valuable Assistant for 3D Gaussian Splatting*, ICCV 2025, https://arxiv.org/html/2507.23374v1, especially Sections 4.1–4.3 and 5.1. This is an independent implementation, not the authors' code or a verified reproduction of their reported results.

## What is implemented

- Independent NeRF pretraining, then median-depth initialization with 80% edge-biased and 20% uniform rays.
- One trainable hash grid (16 levels × 2 channels) shared by both branches. The GS decoder predicts opacity, scale, quaternion and degree-3 SH coefficients from position and shared features plus trainable per-Gaussian residuals. A single Adam optimizer owns the shared parameters during joint training.
- GS-ray selection using opacity-weighted projected centers; GS and NeRF RGB reconstruction, SSIM, Gaussian volume penalty, ray-weight entropy, RGB consistency, local opacity consistency and feature/position residual penalties. Joint weights: 0.1, 0.05, 0.001, 0.0001, 0.0001 respectively; entropy 0.0001, SSIM 0.2, volume 0.001.
- Gradient-based Gaussian growth and independent NeRF growth (up to 200 candidates per growth event, subject to capacity), without V2's reserved budget. Dynamic per-Gaussian residual arrays preserve retained Adam state.
- Held-out evaluations, training CSV and checkpoints in distinct V3 output directories.

## Important deviations / choices requiring validation

The published paper does not fully specify every numerical or engineering choice. Do not call this an exact or validated reproduction.

- Existing V2 PyTorch hash implementation, scene normalization and hierarchical NeRF sampling are retained. The MLP architectures, resolution range, hash table size, learning rates and distance thresholds are engineering choices, not recovered official settings. Native PyTorch hash encoding is slower than fused CUDA implementations.
- Pretraining epoch is defined as ceil(total valid training pixels / batch rays) randomly sampled batches, with camera probabilities proportional to valid pixel counts; this is a with-replacement approximation, not an established author epoch definition. Ten such epochs can be very expensive. The smoke test overrides pretraining steps; do not use that run as a benchmark.
- Edge detection uses finite differences and upper-quartile edge weighting; median is conditional on accumulated ray opacity. Initialization currently does not reject low-opacity rays. Inspect initialization geometry before relying on it.
- GS-rays use frustum projection and opacity-weighted sampling rather than exact visibility/occlusion tests. Rays go through pixel centers; local opacity is matched to the nearest sampled point to each chosen Gaussian. The exact author selection and opacity matching details are not independently verified.
- Decoder uses learned SH outputs and no conventional per-attribute free parameters. Growth clones residual features and perturbs centers; it is not exact original 3DGS split/scale update logic because scale and opacity are decoded. Pruning uses opacity and world-scale limits, not full screen-space pruning. Periodic opacity resets are intentionally not implemented: clamping shared-decoder opacity would need a separate design. This remains a material difference from original 3DGS-style training. Growth schedule and capacity are chosen for tractability. Entropy and residual regularizers use normalized ray-weight entropy and mean squared residuals respectively.
- Single GPU only. Distributed shared-grid gradient synchronization and the adaptive extension are intentionally deferred until this baseline works. No resume support; saved checkpoints are for inspection/export, not a claim of resumable training. No baked PLY export yet.
- Evaluation uses V2's masks, camera split and LPIPS implementation; cross-method evaluation parity must be checked.

## Setup

Put `train_v3.py` next to the existing `train_v2.py` under `integration/adaptive_nerf_gs/`. Use the existing ngs-prebuilt environment on a compute node. No installation is required by the script beyond existing V2 dependencies.

## Validation

CPU synthetic tests performed: shared hash grid receives GS decoder gradients; residuals receive gradients; NeRF rendering produces finite outputs and supports backward; dynamic growth preserves optimizer compatibility and supports another optimization step. Python syntax checked. No CUDA, gsplat rasterization, real scene or multi-GPU test has been run in the authoring environment.

### Smoke test (not a quality experiment)

From a login node request one GPU, then run the following on the allocated compute node:

```bash
source ~/activate_ngs.sh  # or source the relocated script in integration/adaptive_nerf_gs
cd ~/Adaptive-NeRF-GS/integration/adaptive_nerf_gs
PY="$SCRATCH/ngs_environment/ngs-prebuilt/bin/python"
RUN="$SCRATCH/adaptive_ngs/v3_bicycle_smoke_$(date +%Y%m%d_%H%M%S)"
mkdir -p "$RUN"
set -o pipefail
"$PY" -u train_v3.py \
  --data "$HOME/Adaptive-NeRF-GS/datasets/bicycle" --out "$RUN" \
  --pretrain-steps 10 --pretrain-rays 256 --initial 2048 --capacity 8192 \
  --steps 20 --rays 256 --proposal 16 --samples 16 --decode-chunk 2048 \
  --eval-chunk 512 --eval-views 1 --grow-start 5 --grow-stop 15 \
  --grow-every 5 --grow-count 128 --nerf-add 16 \
  --eval-every 20 --save-every 20 --log-every 5 \
  2>&1 | tee "$RUN/training.log"
```

Expect a pretraining message, finite joint losses, growth at steps 5, 10 and 15 (actual additions can be zero), two evaluation JSON files and `EXPERIMENT COMPLETE`. Inspect metrics and log; smoke quality is not meaningful. Only then run a larger pilot, measuring pretraining throughput and GS decoder memory. Do not launch the full 10-epoch / 1M-point / 30k-step defaults without estimating resource requirements.

CSV `elapsed_s` excludes pretraining, initialization, evaluation and checkpoint writing; it includes joint training steps. `nerf_l1` replaces V2's `nerf_mse`; do not treat them as the same loss. Growth counters record events at logged steps, so make logging interval divide growth interval when summing additions.
