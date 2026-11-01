# NeRF-Guided 3D Gaussian Splatting Integration

## Overview
This directory contains source modifications used to integrate
NeRF-predicted inverse-depth maps into the official 3D Gaussian
Splatting training pipeline.

## Modified files

- scene/cameras.py
  - Loads inverse-depth maps.
  - Masks invalid (zero-valued) depth pixels.
  - Preserves the existing depth reliability checks.

- scene/dataset_readers.py
  - Handles cameras without corresponding depth maps,
    including held-out evaluation cameras.

- cuda_patches/rasterizer_impl.h
  - Adds the missing cstdint include required for
    CUDA rasterizer compilation.

## NeRF depth conversion

See ../integration/convert_nerf_depth.py.

The script converts Nerfstudio depth predictions into
3DGS-compatible inverse-depth PNG files and generates
depth calibration parameters.

## Initial Garden experiments

All experiments used 1,000 training iterations.

| Configuration | Test PSNR |
| Standard 3DGS | 22.5431 dB |
| Default depth weights (1.0 -> 0.01) | 22.3673 dB |
| Reduced depth weights (0.1 -> 0.001) | 22.5917 dB |

The reduced-depth-weight experiment produced the highest
observed test PSNR. The improvement is small and requires
validation with controlled random seeds and repeated runs.

## Next steps

1. Repeat experiments with controlled seeds.
2. Evaluate SSIM and LPIPS.
3. Compare rendered images.
4. Explore depth calibration and regularization weights.
5. Document GPU utilization and training costs.

## Important

These are modifications to the official 3DGS source code,
not a standalone replacement for the original repository.
Apply the included patches to the corresponding files
in a compatible 3DGS checkout.
