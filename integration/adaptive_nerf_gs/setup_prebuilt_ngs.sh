#!/bin/bash
set -eo pipefail

echo "===== CHECKING GPU ====="
nvidia-smi

# Prevent contamination from previous Python environments
if [[ -n "${VIRTUAL_ENV:-}" ]]; then
    deactivate
fi

unset PYTHONPATH
unset PYTHONHOME
export PYTHONNOUSERSITE=1

echo "===== LOADING CONDA ====="

module unload pytorch 2>/dev/null || true
module load conda

source "$(conda info --base)/etc/profile.d/conda.sh"

ENV="$SCRATCH/ngs_environment/ngs-prebuilt"

echo "===== CREATING ENVIRONMENT ====="

if [[ ! -x "$ENV/bin/python" ]]; then
    conda create --solver classic -y -p "$ENV" \
        --override-channels -c conda-forge \
        python=3.10 pip
fi

conda activate "$ENV"

python --version

# Never compile Python packages from source
export PIP_ONLY_BINARY=:all:

echo "===== INSTALLING PYTORCH ====="

python -m pip install \
    torch==2.4.0 \
    torchvision==0.19.0 \
    --index-url https://download.pytorch.org/whl/cu124

echo "===== INSTALLING PRECOMPILED GSPLAT ====="

python -m pip install \
    "gsplat==1.4.0+pt24cu124" \
    --extra-index-url https://docs.gsplat.studio/whl/pt24cu124/

echo "===== PINNING DEPENDENCIES ====="

cat > "$HOME/ngs-constraints.txt" <<'EOF'
torch==2.4.0
torchvision==0.19.0
gsplat==1.4.0+pt24cu124
numpy==1.26.4
nerfstudio==1.1.5
opencv-python-headless==4.10.0.84
EOF

echo "===== INSTALLING REMAINING LIBRARIES ====="

python -m pip install \
    -c "$HOME/ngs-constraints.txt" \
    nerfstudio==1.1.5 \
    numpy==1.26.4 \
    opencv-python-headless==4.10.0.84 \
    scipy \
    scikit-image \
    lpips

echo "===== CHECKING DEPENDENCIES ====="

python -m pip check

echo "===== TESTING CUDA AND GSPLAT ====="

python - <<'PY'
import torch
import torchvision
import gsplat
import nerfstudio
import numpy
import scipy
import cv2
import skimage

# Require an existing compiled binary.
# Do not allow gsplat to fall back to JIT compilation.
from gsplat import csrc
from gsplat import rasterization

assert torch.cuda.is_available()
assert torch.version.cuda == "12.4"

print("PyTorch:", torch.__version__)
print("CUDA:", torch.version.cuda)
print("GPU count:", torch.cuda.device_count())
print("GPU:", torch.cuda.get_device_name(0))
print("gsplat:", gsplat.__version__)
print("Compiled binary:", csrc.__file__)

device = "cuda:0"

means = torch.tensor(
    [[0., 0., 3.]],
    device=device,
    requires_grad=True
)

quats = torch.tensor([[1., 0., 0., 0.]], device=device)
scales = torch.tensor([[0.1, 0.1, 0.1]], device=device)
opacities = torch.tensor([0.9], device=device)
colors = torch.tensor([[1., 0., 0.]], device=device)

viewmats = torch.eye(4, device=device)[None]

Ks = torch.tensor(
    [[[100., 0., 32.],
      [0., 100., 32.],
      [0., 0., 1.]]],
    device=device
)

rgb, alpha, info = rasterization(
    means, quats, scales, opacities,
    colors, viewmats, Ks,
    width=64, height=64
)

rgb.sum().backward()
torch.cuda.synchronize()

assert means.grad is not None
assert torch.isfinite(means.grad).all()

print("GSPLAT FORWARD AND BACKWARD: PASSED")
PY

echo "===== SETUP SUCCESSFUL ====="

cat > "$HOME/activate_ngs.sh" <<'EOF'
module unload pytorch 2>/dev/null || true
module load conda

unset PYTHONPATH
unset PYTHONHOME
export PYTHONNOUSERSITE=1

source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate "$SCRATCH/ngs_environment/ngs-prebuilt"

export DATA="$HOME/Adaptive-NeRF-GS/datasets/bicycle"
export OUT="$SCRATCH/adaptive_ngs"

mkdir -p "$OUT"

cd "$HOME/Adaptive-NeRF-GS/integration/adaptive_nerf_gs"

echo "Adaptive NeRF-GS ready"
EOF

