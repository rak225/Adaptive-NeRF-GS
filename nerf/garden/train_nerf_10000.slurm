#!/bin/bash
#SBATCH --job-name=nerf_10000
#SBATCH --account=m4431_g
#SBATCH --partition=shared_gpu_ss11
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gpus=1
#SBATCH --time=04:00:00
#SBATCH --output=nerf_10000_%j.out
#SBATCH --error=nerf_10000_%j.err

set -euo pipefail

cd /pscratch/sd/r/rkapse/adaptive-nerf-gs

module load conda
conda activate adaptive-nerf

python - <<'PY'
from pathlib import Path
import yaml
from nerfstudio.scripts.train import main

config_path = Path("nerf/garden/nerfacto_10000_config.yml")

with config_path.open() as f:
    config = yaml.load(f, Loader=yaml.UnsafeLoader)

print("Resuming from:", config.load_checkpoint, flush=True)
print("Training target:", config.max_num_iterations, flush=True)

main(config)
PY
